#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define USE_ROCM 1
#define WARP_SIZE 32
#ifndef FT_FUSED_WARPS_PER_CTA
#define FT_FUSED_WARPS_PER_CTA 32
#endif
using half = __half;
using half2 = __half2;
using cudaStream_t = hipStream_t;
namespace c10 { struct BFloat16 { __host__ __device__ BFloat16(float) {} }; }
#define SGLANG_SHFL_MASK_T unsigned long long
#define SGLANG_SHFL_XOR_SYNC(mask, value, lane_mask) \
  __shfl_xor_sync((SGLANG_SHFL_MASK_T)(mask), (value), (lane_mask))
#define SGLANG_SHFL_XOR_SYNC_WIDTH(mask, value, lane_mask, width) \
  __shfl_xor_sync((SGLANG_SHFL_MASK_T)(mask), (value), (lane_mask), (width))

#include "../../python/freetoken/kernel/csrc/gguf/ggml-common.h"
#include "../../python/freetoken/kernel/csrc/gguf/vecdotq.cuh"
#include "../../python/freetoken/kernel/csrc/gguf/moe_vec.cuh"

#define HIP_CHECK(call) do { \
  const hipError_t status = (call); \
  if (status != hipSuccess) { \
    std::fprintf(stderr, "%s:%d: %s failed: %s\n", __FILE__, __LINE__, \
                 #call, hipGetErrorString(status)); \
    std::exit(1); \
  } \
} while (0)

__global__ void quantize_q8_1(const half* input, block_q8_1* output,
                              int columns, int padded_columns) {
  const int column = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y;
  if (column >= padded_columns) return;
  const int block = row * (padded_columns / QK8_1) + column / QK8_1;
  const int lane = column % QK8_1;
  const float value = column < columns
      ? __half2float(input[row * columns + column]) : 0.0f;
  float amax = fabsf(value);
  float sum = value;
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    amax = fmaxf(amax, SGLANG_SHFL_XOR_SYNC_WIDTH(~0ull, amax, mask, QK8_1));
    sum += SGLANG_SHFL_XOR_SYNC_WIDTH(~0ull, sum, mask, QK8_1);
  }
  const float d = amax / 127.0f;
  output[block].qs[lane] = amax == 0.0f ? 0 : (int8_t)roundf(value / d);
  if (lane == 0) {
    output[block].ds = __halves2half2(__float2half(d), __float2half(sum));
  }
}

template <int BLOCKS_PER_ROW, int WARPS_PER_CTA>
__global__ void iq3_swiglu_q8_fused(
    const block_iq3_xxs* weights, const block_q8_1* activations,
    const int* expert_ids, half* output, block_q8_1* output_q8,
    int topk, long long expert_stride) {
  __shared__ half values[QK8_1];
  const int route = blockIdx.z;
  const int expert = expert_ids[route];
  const block_iq3_xxs* expert_weights = (const block_iq3_xxs*)
      ((const char*)weights + (long long)expert * expert_stride);
  for (int output_chunk = 0; output_chunk < QK8_1;
       output_chunk += WARPS_PER_CTA) {
    const int row = blockIdx.x * QK8_1 + output_chunk + threadIdx.y;
    float gate_sum = 0.0f;
    float up_sum = 0.0f;
#pragma unroll
    for (int i = threadIdx.x / QI3_XXS; i < BLOCKS_PER_ROW;
         i += WARP_SIZE / QI3_XXS) {
      const int iqs = threadIdx.x % QI3_XXS;
      const int iby = i * (QK_K / QK8_1);
      const int gate_block = row * BLOCKS_PER_ROW + i;
      const int up_block = (640 + row) * BLOCKS_PER_ROW + i;
      const float2 pair = vec_dot_iq3_xxs_q8_1_pair(
          &expert_weights[gate_block], &expert_weights[up_block],
          &activations[iby], iqs);
      gate_sum += pair.x;
      up_sum += pair.y;
    }
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
      gate_sum += SGLANG_SHFL_XOR_SYNC_WIDTH(~0ull, gate_sum, mask, WARP_SIZE);
      up_sum += SGLANG_SHFL_XOR_SYNC_WIDTH(~0ull, up_sum, mask, WARP_SIZE);
    }
    if (threadIdx.x == 0) {
      const float gate = __half2float(__float2half(gate_sum));
      const float up = __half2float(__float2half(up_sum));
      const half value = __float2half((gate / (1.0f + expf(-gate))) * up);
      values[output_chunk + threadIdx.y] = value;
      output[route * 640 + row] = value;
    }
  }
  __syncthreads();

  if (threadIdx.y == 0) {
    const int lane = threadIdx.x;
    const float value = __half2float(values[lane]);
    float amax = fabsf(value);
    float sum = value;
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
      amax = fmaxf(amax, SGLANG_SHFL_XOR_SYNC_WIDTH(~0ull, amax, mask, WARP_SIZE));
      sum += SGLANG_SHFL_XOR_SYNC_WIDTH(~0ull, sum, mask, WARP_SIZE);
    }
    const float d = amax / 127.0f;
    output_q8[route * 20 + blockIdx.x].qs[lane] =
        amax == 0.0f ? 0 : (int8_t)roundf(value / d);
    if (lane == 0) {
      output_q8[route * 20 + blockIdx.x].ds =
          __halves2half2(__float2half(d), __float2half(sum));
    }
  }
}

struct Graph { hipGraph_t graph{}; hipGraphExec_t exec{}; };

template <typename Fn>
Graph capture(hipStream_t stream, Fn&& fn) {
  Graph result;
  HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
  fn();
  HIP_CHECK(hipStreamEndCapture(stream, &result.graph));
  HIP_CHECK(hipGraphInstantiate(&result.exec, result.graph, nullptr, nullptr, 0));
  return result;
}

static float median(std::vector<float> values) {
  std::sort(values.begin(), values.end());
  return values[values.size() / 2];
}

static float measure(Graph graph, hipStream_t stream, int repeats) {
  hipEvent_t start, stop;
  HIP_CHECK(hipEventCreate(&start));
  HIP_CHECK(hipEventCreate(&stop));
  for (int i = 0; i < 5; ++i) HIP_CHECK(hipGraphLaunch(graph.exec, stream));
  HIP_CHECK(hipStreamSynchronize(stream));
  HIP_CHECK(hipEventRecord(start, stream));
  for (int i = 0; i < repeats; ++i) HIP_CHECK(hipGraphLaunch(graph.exec, stream));
  HIP_CHECK(hipEventRecord(stop, stream));
  HIP_CHECK(hipEventSynchronize(stop));
  float elapsed = 0.0f;
  HIP_CHECK(hipEventElapsedTime(&elapsed, start, stop));
  HIP_CHECK(hipEventDestroy(start));
  HIP_CHECK(hipEventDestroy(stop));
  return elapsed * 1000.0f / repeats;
}

int main(int argc, char** argv) {
  const int repeats = argc > 1 ? std::atoi(argv[1]) : 1000;
  const int trials = argc > 2 ? std::atoi(argv[2]) : 15;
  constexpr int hidden = 2560;
  constexpr int intermediate = 640;
  constexpr int topk = 10;
  constexpr int experts = 32;
  constexpr int blocks_per_row = hidden / QK_K;
  constexpr int padded_hidden = (hidden + 511) / 512 * 512;
  constexpr int hidden_q8_blocks = padded_hidden / QK8_1;
  constexpr int intermediate_q8_blocks = intermediate / QK8_1;
  if (repeats < 1 || trials < 1) return 2;

  HIP_CHECK(hipSetDevice(0));
  hipDeviceProp_t prop{};
  HIP_CHECK(hipGetDeviceProperties(&prop, 0));
  std::mt19937 rng(1179929430u);
  std::uniform_int_distribution<int> byte(0, 255);
  std::uniform_real_distribution<float> val(-1.0f, 1.0f);
  std::vector<block_iq3_xxs> host_weights(
      (size_t)experts * 2 * intermediate * blocks_per_row);
  for (auto& block : host_weights) {
    auto* bytes = reinterpret_cast<uint8_t*>(&block);
    for (size_t i = 0; i < sizeof(block); ++i) bytes[i] = (uint8_t)byte(rng);
    block.d = __float2half(0.001f);
  }
  std::vector<half> host_input(hidden);
  for (auto& value : host_input) value = __float2half(val(rng));
  std::vector<int> host_ids(topk);
  for (int i = 0; i < topk; ++i) host_ids[i] = i;

  block_iq3_xxs* d_weights = nullptr;
  block_q8_1 *d_input_q8 = nullptr, *d_output_q8_base = nullptr, *d_output_q8_fused = nullptr;
  half *d_input = nullptr, *d_output_base = nullptr, *d_output_fused = nullptr;
  int* d_ids = nullptr;
  HIP_CHECK(hipMalloc(&d_weights, host_weights.size() * sizeof(block_iq3_xxs)));
  HIP_CHECK(hipMalloc(&d_input_q8, hidden_q8_blocks * sizeof(block_q8_1)));
  HIP_CHECK(hipMalloc(&d_output_q8_base, (size_t)topk * intermediate_q8_blocks * sizeof(block_q8_1)));
  HIP_CHECK(hipMalloc(&d_output_q8_fused, (size_t)topk * intermediate_q8_blocks * sizeof(block_q8_1)));
  HIP_CHECK(hipMalloc(&d_input, hidden * sizeof(half)));
  HIP_CHECK(hipMalloc(&d_output_base, (size_t)topk * intermediate * sizeof(half)));
  HIP_CHECK(hipMalloc(&d_output_fused, (size_t)topk * intermediate * sizeof(half)));
  HIP_CHECK(hipMalloc(&d_ids, topk * sizeof(int)));
  HIP_CHECK(hipMemcpy(d_weights, host_weights.data(), host_weights.size() * sizeof(block_iq3_xxs), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_input, host_input.data(), hidden * sizeof(half), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_ids, host_ids.data(), topk * sizeof(int), hipMemcpyHostToDevice));
  const int token_stride = hidden_q8_blocks * (sizeof(block_q8_1) / sizeof(int));
  const long long expert_stride = (long long)2 * intermediate * blocks_per_row * sizeof(block_iq3_xxs);
  hipStream_t stream;
  HIP_CHECK(hipStreamCreate(&stream));
  auto run_base = [&] {
    quantize_q8_1<<<dim3(padded_hidden / 256, 1), 256, 0, stream>>>(
        d_input, d_input_q8, hidden, padded_hidden);
    moe_vec_iq3_xxs_q8_1_swiglu_paired_cuda<half>(
        d_weights, d_input_q8, d_output_base, d_ids, topk, 1, hidden,
        2 * intermediate, token_stride, expert_stride, stream);
    quantize_q8_1<<<dim3(intermediate_q8_blocks, topk), QK8_1, 0, stream>>>(
        d_output_base, d_output_q8_base, intermediate, intermediate);
  };
  auto run_fused = [&] {
    quantize_q8_1<<<dim3(padded_hidden / 256, 1), 256, 0, stream>>>(
        d_input, d_input_q8, hidden, padded_hidden);
    iq3_swiglu_q8_fused<blocks_per_row, FT_FUSED_WARPS_PER_CTA>
        <<<dim3(intermediate_q8_blocks, 1, topk),
            dim3(WARP_SIZE, FT_FUSED_WARPS_PER_CTA, 1), 0, stream>>>(
            d_weights, d_input_q8, d_ids, d_output_fused, d_output_q8_fused,
            topk, expert_stride);
  };
  Graph base = capture(stream, run_base);
  Graph fused = capture(stream, run_fused);
  HIP_CHECK(hipGraphLaunch(base.exec, stream));
  HIP_CHECK(hipGraphLaunch(fused.exec, stream));
  HIP_CHECK(hipStreamSynchronize(stream));
  std::vector<half> base_output((size_t)topk * intermediate), fused_output((size_t)topk * intermediate);
  std::vector<block_q8_1> base_q8((size_t)topk * intermediate_q8_blocks), fused_q8(base_q8.size());
  HIP_CHECK(hipMemcpy(base_output.data(), d_output_base, base_output.size() * sizeof(half), hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(fused_output.data(), d_output_fused, fused_output.size() * sizeof(half), hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(base_q8.data(), d_output_q8_base, base_q8.size() * sizeof(block_q8_1), hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(fused_q8.data(), d_output_q8_fused, fused_q8.size() * sizeof(block_q8_1), hipMemcpyDeviceToHost));
  int output_mismatches = 0, q8_mismatches = 0;
  for (size_t i = 0; i < base_output.size(); ++i)
    output_mismatches += std::memcmp(&base_output[i], &fused_output[i], sizeof(half)) != 0;
  for (size_t i = 0; i < base_q8.size(); ++i)
    q8_mismatches += std::memcmp(&base_q8[i], &fused_q8[i], sizeof(block_q8_1)) != 0;
  if (output_mismatches || q8_mismatches) {
    std::fprintf(stderr, "parity failed: fp16=%d/%zu q8=%d/%zu\n",
        output_mismatches, base_output.size(), q8_mismatches, base_q8.size());
    return 1;
  }
  std::vector<float> base_times, fused_times;
  for (int trial = 0; trial < trials; ++trial) {
    for (int order = 0; order < 2; ++order) {
      const bool fused_first = (trial % 2) != order;
      const float first = measure(fused_first ? fused : base, stream, repeats);
      const float second = measure(fused_first ? base : fused, stream, repeats);
      (fused_first ? fused_times : base_times).push_back(first);
      (fused_first ? base_times : fused_times).push_back(second);
    }
  }
  const float base_us = median(base_times);
  const float fused_us = median(fused_times);
  std::printf("GPU: %s (%s) IQ3_XXS SwiGLU + Q8 warps=%d: separate=%.3f us fused=%.3f us speedup=%.3fx fp16_mismatches=%d q8_mismatches=%d\n",
      prop.name, prop.gcnArchName, FT_FUSED_WARPS_PER_CTA,
      base_us, fused_us, base_us / fused_us,
      output_mismatches, q8_mismatches);
  return 0;
}
