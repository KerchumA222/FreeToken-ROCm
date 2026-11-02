#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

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
using half = __half;
using half2 = __half2;
using cudaStream_t = hipStream_t;
namespace c10 {
struct BFloat16 { __host__ __device__ BFloat16(float) {} };
}  // namespace c10
#define SGLANG_SHFL_MASK_T unsigned long long
#define SGLANG_SHFL_XOR_SYNC(mask, value, lane_mask) \
  __shfl_xor_sync((SGLANG_SHFL_MASK_T)(mask), (value), (lane_mask))
#define SGLANG_SHFL_XOR_SYNC_WIDTH(mask, value, lane_mask, width) \
  __shfl_xor_sync((SGLANG_SHFL_MASK_T)(mask), (value), (lane_mask), (width))

#include "../../python/freetoken/kernel/csrc/gguf/ggml-common.h"
#include "../../python/freetoken/kernel/csrc/gguf/vecdotq.cuh"
#include "../../python/freetoken/kernel/csrc/gguf/moe_vec.cuh"

#define HIP_CHECK(call)                                                        \
  do {                                                                         \
    const hipError_t status = (call);                                          \
    if (status != hipSuccess) {                                                \
      std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__,               \
                   hipGetErrorString(status));                                 \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

template <typename scalar_t, int static_blocks_per_row>
__global__ void iq3_xxs_splitwarp_swiglu(
    const block_iq3_xxs* weights, const block_q8_1* activations,
    scalar_t* output, const int* expert_ids, int ncols, int nrows,
    long long expert_stride) {
  __shared__ float gate_value;
  __shared__ float up_value;
  const int row = blockIdx.x;
  const int projection = threadIdx.x / WARP_SIZE;
  const int lane = threadIdx.x % WARP_SIZE;
  if (row < nrows / 2) {
    const int blocks_per_row = ncols / QK_K;
    const int expert = expert_ids[blockIdx.z];
    const auto* expert_weights = reinterpret_cast<const block_iq3_xxs*>(
        reinterpret_cast<const char*>(weights) + expert * expert_stride);
    const auto* q8 = activations;
    const int weight_row = projection * (nrows / 2) + row;
    float sum = 0.0f;
#pragma unroll
    for (int iter = 0;
         iter < (static_blocks_per_row + WARP_SIZE / QI3_XXS - 1) /
                    (WARP_SIZE / QI3_XXS);
         ++iter) {
      const int i = lane / QI3_XXS + iter * (WARP_SIZE / QI3_XXS);
      if (i < static_blocks_per_row) {
        const int q8_block = i * (QK_K / QK8_1);
        const int q8_lane = lane % QI3_XXS;
        sum += vec_dot_iq3_xxs_q8_1(
            &expert_weights[weight_row * blocks_per_row + i], &q8[q8_block], q8_lane);
      }
    }
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
      sum += SGLANG_SHFL_XOR_SYNC_WIDTH(~0ull, sum, mask, WARP_SIZE);
    }
    if (lane == 0) {
      if (projection == 0) gate_value = sum;
      else up_value = sum;
    }
  }
  __syncthreads();
  if (row < nrows / 2 && threadIdx.x == 0) {
    const scalar_t gate_rounded = static_cast<scalar_t>(gate_value);
    const scalar_t up_rounded = static_cast<scalar_t>(up_value);
    const float gate = static_cast<float>(gate_rounded);
    const float up = static_cast<float>(up_rounded);
    output[blockIdx.z * (nrows / 2) + row] =
        static_cast<scalar_t>((gate / (1.0f + expf(-gate))) * up);
  }
}

static float median(std::vector<float> values) {
  std::sort(values.begin(), values.end());
  return values[values.size() / 2];
}

int main(int argc, char** argv) {
  const int hidden = argc > 1 ? std::atoi(argv[1]) : 2560;
  const int intermediate = argc > 2 ? std::atoi(argv[2]) : 640;
  const int top_k = argc > 3 ? std::atoi(argv[3]) : 10;
  const int repeats = argc > 4 ? std::atoi(argv[4]) : 500;
  const int trials = argc > 5 ? std::atoi(argv[5]) : 13;
  if (hidden != 2560 || intermediate < 1 || top_k < 1 || repeats < 1 || trials < 1) {
    std::fprintf(stderr, "usage: bench_iq3_splitwarp [2560] [640] [10] [500] [13]\n");
    return 2;
  }
  HIP_CHECK(hipSetDevice(0));
  hipDeviceProp_t properties{};
  HIP_CHECK(hipGetDeviceProperties(&properties, 0));
  const int rows = 2 * intermediate;
  constexpr int blocks_per_row = 2560 / QK_K;
  const size_t weight_bytes = (size_t)top_k * rows * blocks_per_row * sizeof(block_iq3_xxs);
  const size_t activation_bytes = (size_t)(hidden / QK8_1) * sizeof(block_q8_1);
  const size_t output_count = (size_t)top_k * intermediate;
  std::mt19937 rng(0x46544b56);
  std::uniform_int_distribution<int> byte(0, 255);
  std::vector<block_iq3_xxs> host_weights((size_t)top_k * rows * blocks_per_row);
  for (auto& block : host_weights) {
    auto* data = reinterpret_cast<uint8_t*>(&block);
    for (size_t i = 0; i < sizeof(block); ++i) data[i] = (uint8_t)byte(rng);
    block.d = __float2half(0.001f);
  }
  std::vector<block_q8_1> host_activations(hidden / QK8_1);
  for (auto& block : host_activations) {
    for (auto& value : block.qs) value = (int8_t)(byte(rng) - 128);
    block.ds = __halves2half2(__float2half(0.01f), __float2half(0.0f));
  }
  std::vector<int> host_expert_ids(top_k);
  for (int i = 0; i < top_k; ++i) host_expert_ids[i] = i;

  block_iq3_xxs* d_weights = nullptr;
  block_q8_1* d_activations = nullptr;
  int* d_expert_ids = nullptr;
  half* d_paired = nullptr;
  half* d_split = nullptr;
  HIP_CHECK(hipMalloc(&d_weights, weight_bytes));
  HIP_CHECK(hipMalloc(&d_activations, activation_bytes));
  HIP_CHECK(hipMalloc(&d_expert_ids, top_k * sizeof(int)));
  HIP_CHECK(hipMalloc(&d_paired, output_count * sizeof(half)));
  HIP_CHECK(hipMalloc(&d_split, output_count * sizeof(half)));
  HIP_CHECK(hipMemcpy(d_weights, host_weights.data(), weight_bytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_activations, host_activations.data(), activation_bytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_expert_ids, host_expert_ids.data(), top_k * sizeof(int), hipMemcpyHostToDevice));
  const int token_stride = (hidden / QK8_1) * (sizeof(block_q8_1) / sizeof(int));
  const long long expert_stride = (long long)rows * blocks_per_row * sizeof(block_iq3_xxs);
  const auto stream = (cudaStream_t)0;
  auto launch_paired = [&] {
    moe_vec_iq3_xxs_q8_1_swiglu_paired_cuda<half>(
        d_weights, d_activations, d_paired, d_expert_ids, top_k, 1, hidden, rows,
        token_stride, expert_stride, stream);
  };
  auto launch_split = [&] {
    iq3_xxs_splitwarp_swiglu<half, blocks_per_row>
        <<<dim3(intermediate, 1, top_k), dim3(2 * WARP_SIZE, 1, 1), 0, stream>>>(
            d_weights, d_activations, d_split, d_expert_ids, hidden, rows, expert_stride);
  };
  launch_paired();
  launch_split();
  HIP_CHECK(hipDeviceSynchronize());
  std::vector<half> paired(output_count), split(output_count);
  HIP_CHECK(hipMemcpy(paired.data(), d_paired, output_count * sizeof(half), hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(split.data(), d_split, output_count * sizeof(half), hipMemcpyDeviceToHost));
  int mismatches = 0;
  for (size_t i = 0; i < output_count; ++i) {
    mismatches += std::memcmp(&paired[i], &split[i], sizeof(half)) != 0;
  }
  if (mismatches != 0) {
    std::fprintf(stderr, "split-warp output differs from paired-dot at %d/%zu values\n",
                 mismatches, output_count);
    return 1;
  }

  hipEvent_t start, stop;
  HIP_CHECK(hipEventCreate(&start));
  HIP_CHECK(hipEventCreate(&stop));
  std::vector<float> paired_times, split_times;
  for (int trial = 0; trial < trials; ++trial) {
    for (int arm = 0; arm < 2; ++arm) {
      if ((trial + arm) % 2 == 0) {
        for (int i = 0; i < 20; ++i) { launch_paired(); launch_split(); }
      } else {
        for (int i = 0; i < 20; ++i) { launch_split(); launch_paired(); }
      }
      HIP_CHECK(hipDeviceSynchronize());
      HIP_CHECK(hipEventRecord(start, stream));
      for (int i = 0; i < repeats; ++i) {
        if (arm == 0) launch_paired(); else launch_split();
      }
      HIP_CHECK(hipEventRecord(stop, stream));
      HIP_CHECK(hipEventSynchronize(stop));
      float elapsed_ms = 0.0f;
      HIP_CHECK(hipEventElapsedTime(&elapsed_ms, start, stop));
      (arm == 0 ? paired_times : split_times).push_back(elapsed_ms * 1000.0f / repeats);
    }
  }
  const float paired_us = median(paired_times);
  const float split_us = median(split_times);
  std::printf("GPU: %s (%s) paired=%.3f us split_warp=%.3f us speedup=%.3fx exact_mismatches=%d\n",
              properties.name, properties.gcnArchName, paired_us, split_us,
              paired_us / split_us, mismatches);
  HIP_CHECK(hipEventDestroy(start));
  HIP_CHECK(hipEventDestroy(stop));
  HIP_CHECK(hipFree(d_weights));
  HIP_CHECK(hipFree(d_activations));
  HIP_CHECK(hipFree(d_expert_ids));
  HIP_CHECK(hipFree(d_paired));
  HIP_CHECK(hipFree(d_split));
  return 0;
}
