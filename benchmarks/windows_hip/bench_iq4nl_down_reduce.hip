#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define USE_ROCM 1
#define WARP_SIZE 32
using half = __half;
using half2 = __half2;
using cudaStream_t = hipStream_t;
namespace c10 { struct BFloat16 { __host__ __device__ BFloat16(float) {} }; }
#define SGLANG_SHFL_MASK_T unsigned long long
#define SGLANG_SHFL_XOR_SYNC(mask, value, lane_mask) \
  __shfl_xor_sync((SGLANG_SHFL_MASK_T)(mask), (value), (lane_mask))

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

__global__ void quantize_q8_1(const half* x, block_q8_1* y, int cols,
                             int padded_cols) {
  const int col = blockDim.x * blockIdx.x + threadIdx.x;
  const int row = blockIdx.y;
  if (col >= padded_cols) return;
  const int block = row * (padded_cols / QK8_1) + col / QK8_1;
  const int lane = col % QK8_1;
  const float value = col < cols ? __half2float(x[row * cols + col]) : 0.0f;
  float amax = fabsf(value);
  float sum = value;
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(~0ull, amax, mask, QK8_1));
    sum += __shfl_xor_sync(~0ull, sum, mask, QK8_1);
  }
  const float d = amax / 127.0f;
  y[block].qs[lane] = amax == 0.0f ? 0 : (int8_t)roundf(value / d);
  if (lane == 0) y[block].ds = __halves2half2(__float2half(d), __float2half(sum));
}

__global__ void route_weight_reduce(const half* routes, const float* weights,
                                    half* output, int tokens, int topk,
                                    int hidden) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int token = blockIdx.y;
  if (col >= hidden) return;
  float sum = 0.0f;
  for (int route = 0; route < topk; ++route) {
    const half weight = __float2half(weights[token * topk + route]);
    const half value = routes[(token * topk + route) * hidden + col];
    sum += __half2float(__float2half(__half2float(value) * __half2float(weight)));
  }
  output[token * hidden + col] = __float2half(sum);
}

template <int ROWS>
__global__ void iq4nl_weighted_sum_rows(
    const void* weights, const void* activations, half* output,
    const int* ids, const float* route_weights, int topk, int tokens,
    int ncols, int nrows, int token_stride, long long expert_stride) {
  const int row = blockIdx.x * ROWS + threadIdx.z;
  const int token = blockIdx.y;
  const int route = threadIdx.y;
  const bool valid = row < nrows;
  const int blocks_per_row = ncols / QK4_NL;
  const int blocks_per_warp = VDR_Q4_0_Q8_1_MMVQ * WARP_SIZE / QI4_NL;
  const int expert = ids[token * topk + route];
  const int* q8 = (const int*)activations + (token * topk + route) * token_stride;
  const block_iq4_nl* w = (const block_iq4_nl*)
      ((const char*)weights + (long long)expert * expert_stride);
  float partial = 0.0f;
  if (valid) {
    for (int i = threadIdx.x / (QI4_NL / VDR_Q4_0_Q8_1_MMVQ);
         i < blocks_per_row; i += blocks_per_warp) {
      const int iqs = VDR_Q4_0_Q8_1_MMVQ *
                      (threadIdx.x % (QI4_NL / VDR_Q4_0_Q8_1_MMVQ));
      partial += vec_dot_iq4_nl_q8_1(
          &w[row * blocks_per_row + i],
          (const block_q8_1*)q8 + i * (QK4_NL / QK8_1), iqs);
    }
  }
#pragma unroll
  for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
    partial += SGLANG_SHFL_XOR_SYNC(uint32_t(-1), partial, mask);
  }
  __shared__ float weighted[ROWS * 32];
  if (threadIdx.x == 0) {
    const half route_value = __float2half(partial);
    const half route_weight = __float2half(route_weights[token * topk + route]);
    weighted[threadIdx.z * topk + route] = valid
        ? __half2float(__float2half(__half2float(route_value) * __half2float(route_weight)))
        : 0.0f;
  }
  __syncthreads();
  if (threadIdx.x == 0 && route == 0 && valid) {
    float total = 0.0f;
    for (int r = 0; r < topk; ++r) total += weighted[threadIdx.z * topk + r];
    output[token * nrows + row] = __float2half(total);
  }
}

template <int ROWS>
static void launch_iq4nl_weighted_sum_rows(
    const void* weights, const void* activations, half* output,
    const int* ids, const float* route_weights, int topk, int tokens,
    int ncols, int nrows, int token_stride, long long expert_stride,
    hipStream_t stream) {
  const dim3 grid((nrows + ROWS - 1) / ROWS, tokens, 1);
  const dim3 block(WARP_SIZE, topk, ROWS);
  iq4nl_weighted_sum_rows<ROWS><<<grid, block, 0, stream>>>(
      weights, activations, output, ids, route_weights, topk, tokens,
      ncols, nrows, token_stride, expert_stride);
}

static float median(std::vector<float> values) {
  std::sort(values.begin(), values.end());
  return values[values.size() / 2];
}

int main(int argc, char** argv) {
  const int tokens = argc > 1 ? std::atoi(argv[1]) : 1;
  const int repeats = argc > 2 ? std::atoi(argv[2]) : 500;
  const int trials = argc > 3 ? std::atoi(argv[3]) : 11;
  constexpr int topk = 10;
  constexpr int experts = 256;
  constexpr int hidden = 2560;
  constexpr int intermediate = 640;
  constexpr int padded = (intermediate + 511) / 512 * 512;
  constexpr int blocks_per_row = intermediate / QK4_NL;
  const int route_rows = tokens * topk;
  if (tokens < 1 || repeats < 1 || trials < 1) return 2;

  HIP_CHECK(hipSetDevice(0));
  hipDeviceProp_t prop{};
  HIP_CHECK(hipGetDeviceProperties(&prop, 0));
  std::printf("device=%s tokens=%d hidden=%d intermediate=%d topk=%d\n",
              prop.name, tokens, hidden, intermediate, topk);

  std::mt19937 rng(1179929430u + tokens);
  std::uniform_int_distribution<int> byte(0, 255);
  std::uniform_real_distribution<float> input_value(-1.0f, 1.0f);
  std::vector<block_iq4_nl> weights((size_t)experts * hidden * blocks_per_row);
  for (auto& block : weights) {
    block.d = __float2half(0.02f);
    for (auto& q : block.qs) q = (uint8_t)byte(rng);
  }
  std::vector<half> input((size_t)route_rows * intermediate);
  for (auto& x : input) x = __float2half(input_value(rng));
  std::vector<int> ids(route_rows);
  std::vector<float> route_weights(route_rows);
  for (int t = 0; t < tokens; ++t) {
    float total = 0.0f;
    for (int r = 0; r < topk; ++r) {
      ids[t * topk + r] = (t * topk + r) % experts;
      route_weights[t * topk + r] = 1.0f + ((r * 17 + t * 3) % 13) / 13.0f;
      total += route_weights[t * topk + r];
    }
    for (int r = 0; r < topk; ++r) route_weights[t * topk + r] /= total;
  }

  block_iq4_nl* d_weights = nullptr;
  block_q8_1* d_activations = nullptr;
  int* d_ids = nullptr;
  float* d_route_weights = nullptr;
  half *d_input = nullptr, *d_routes = nullptr, *d_separate = nullptr, *d_fused = nullptr;
  const size_t weight_bytes = weights.size() * sizeof(block_iq4_nl);
  const int token_stride = padded / QK8_1 * (sizeof(block_q8_1) / sizeof(int));
  const long long expert_stride = (long long)hidden * blocks_per_row * sizeof(block_iq4_nl);
  HIP_CHECK(hipMalloc(&d_weights, weight_bytes));
  HIP_CHECK(hipMalloc(&d_activations, (size_t)route_rows * padded / QK8_1 * sizeof(block_q8_1)));
  HIP_CHECK(hipMalloc(&d_ids, ids.size() * sizeof(int)));
  HIP_CHECK(hipMalloc(&d_route_weights, route_weights.size() * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_input, input.size() * sizeof(half)));
  HIP_CHECK(hipMalloc(&d_routes, (size_t)route_rows * hidden * sizeof(half)));
  HIP_CHECK(hipMalloc(&d_separate, (size_t)tokens * hidden * sizeof(half)));
  HIP_CHECK(hipMalloc(&d_fused, (size_t)tokens * hidden * sizeof(half)));
  HIP_CHECK(hipMemcpy(d_weights, weights.data(), weight_bytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_ids, ids.data(), ids.size() * sizeof(int), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_route_weights, route_weights.data(), route_weights.size() * sizeof(float), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_input, input.data(), input.size() * sizeof(half), hipMemcpyHostToDevice));

  hipStream_t stream;
  HIP_CHECK(hipStreamCreate(&stream));
  auto quantize = [&] {
    quantize_q8_1<<<dim3(padded / 256, route_rows), 256, 0, stream>>>(
        d_input, d_activations, intermediate, padded);
  };
  auto separate = [&] {
    quantize();
    moe_vec_iq4_nl_q8_1_cuda<half>(d_weights, d_activations, d_routes, d_ids,
        1, route_rows, intermediate, hidden, token_stride, expert_stride, stream);
    route_weight_reduce<<<dim3((hidden + 127) / 128, tokens), 128, 0, stream>>>(
        d_routes, d_route_weights, d_separate, tokens, topk, hidden);
  };
  auto launch_variant = [&](int arm) {
    if (arm == 0) {
      separate();
    } else {
      quantize();
      if (arm == 1) {
        moe_vec_iq4_nl_weighted_sum_cuda<half>(d_weights, d_activations, d_fused,
            d_ids, d_route_weights, topk, tokens, intermediate, hidden,
            token_stride, expert_stride, stream);
      } else if (arm == 2) {
        launch_iq4nl_weighted_sum_rows<2>(d_weights, d_activations, d_fused,
            d_ids, d_route_weights, topk, tokens, intermediate, hidden,
            token_stride, expert_stride, stream);
      } else {
        launch_iq4nl_weighted_sum_rows<3>(d_weights, d_activations, d_fused,
            d_ids, d_route_weights, topk, tokens, intermediate, hidden,
            token_stride, expert_stride, stream);
      }
    }
  };

  launch_variant(0); launch_variant(1);
  HIP_CHECK(hipDeviceSynchronize());
  std::vector<half> host_separate((size_t)tokens * hidden), host_fused(host_separate.size());
  HIP_CHECK(hipMemcpy(host_separate.data(), d_separate, host_separate.size() * sizeof(half), hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(host_fused.data(), d_fused, host_fused.size() * sizeof(half), hipMemcpyDeviceToHost));
  size_t mismatches = 0;
  float max_abs = 0.0f;
  for (size_t i = 0; i < host_separate.size(); ++i) {
    mismatches += __half_as_ushort(host_separate[i]) != __half_as_ushort(host_fused[i]);
    max_abs = std::max(max_abs, fabsf(__half2float(host_separate[i]) - __half2float(host_fused[i])));
  }

  hipGraph_t graphs[4]{};
  hipGraphExec_t executables[4]{};
  auto capture = [&](int arm, auto&& fn) {
    HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    fn();
    HIP_CHECK(hipStreamEndCapture(stream, &graphs[arm]));
    HIP_CHECK(hipGraphInstantiate(&executables[arm], graphs[arm], nullptr, nullptr, 0));
  };
  for (int arm = 0; arm < 4; ++arm)
    capture(arm, [&] { launch_variant(arm); });
  for (int arm = 0; arm < 4; ++arm)
    for (int i = 0; i < 5; ++i) HIP_CHECK(hipGraphLaunch(executables[arm], stream));
  HIP_CHECK(hipStreamSynchronize(stream));

  hipEvent_t start, stop;
  HIP_CHECK(hipEventCreate(&start)); HIP_CHECK(hipEventCreate(&stop));
  std::vector<float> samples[4];
  for (int trial = 0; trial < trials; ++trial) {
    for (int offset = 0; offset < 4; ++offset) {
      const int arm = (trial + offset) % 4;
      HIP_CHECK(hipEventRecord(start, stream));
      for (int i = 0; i < repeats; ++i) HIP_CHECK(hipGraphLaunch(executables[arm], stream));
      HIP_CHECK(hipEventRecord(stop, stream));
      HIP_CHECK(hipEventSynchronize(stop));
      float ms = 0.0f;
      HIP_CHECK(hipEventElapsedTime(&ms, start, stop));
      samples[arm].push_back(ms * 1000.0f / repeats);
    }
  }
  const float separate_us = median(samples[0]);
  const float fused_us = median(samples[1]);
  const float rows2_us = median(samples[2]);
  const float rows3_us = median(samples[3]);
  for (int arm = 1; arm < 4; ++arm) {
    HIP_CHECK(hipGraphLaunch(executables[arm], stream));
    HIP_CHECK(hipStreamSynchronize(stream));
    HIP_CHECK(hipMemcpy(host_fused.data(), d_fused,
                        host_fused.size() * sizeof(half), hipMemcpyDeviceToHost));
    size_t arm_mismatches = 0;
    float arm_max_abs = 0.0f;
    for (size_t i = 0; i < host_separate.size(); ++i) {
      arm_mismatches += __half_as_ushort(host_separate[i]) != __half_as_ushort(host_fused[i]);
      arm_max_abs = std::max(arm_max_abs,
          fabsf(__half2float(host_separate[i]) - __half2float(host_fused[i])));
    }
    std::printf("arm=%d time=%.3f us speedup=%.3fx exact_mismatches=%zu/%zu max_abs=%g\n",
                arm, arm == 1 ? fused_us : arm == 2 ? rows2_us : rows3_us,
                separate_us / (arm == 1 ? fused_us : arm == 2 ? rows2_us : rows3_us),
                arm_mismatches, host_separate.size(), arm_max_abs);
    if (arm_mismatches != 0) return 1;
  }
  std::printf("arm=0 separate time=%.3f us\n", separate_us);
  std::printf("reference fused mismatch count before sweep=%zu max_abs=%g\n", mismatches, max_abs);

  HIP_CHECK(hipEventDestroy(start)); HIP_CHECK(hipEventDestroy(stop));
  for (int arm = 0; arm < 4; ++arm) {
    HIP_CHECK(hipGraphExecDestroy(executables[arm]));
    HIP_CHECK(hipGraphDestroy(graphs[arm]));
  }
  HIP_CHECK(hipStreamDestroy(stream));
  HIP_CHECK(hipFree(d_weights)); HIP_CHECK(hipFree(d_activations));
  HIP_CHECK(hipFree(d_ids)); HIP_CHECK(hipFree(d_route_weights));
  HIP_CHECK(hipFree(d_input)); HIP_CHECK(hipFree(d_routes));
  HIP_CHECK(hipFree(d_separate)); HIP_CHECK(hipFree(d_fused));
  return mismatches ? 1 : 0;
}
