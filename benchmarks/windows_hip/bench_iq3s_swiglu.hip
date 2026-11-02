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
struct BFloat16 {
  __host__ __device__ BFloat16(float) {}
};
}  // namespace c10
#define SGLANG_SHFL_MASK_T unsigned long long
#define SGLANG_SHFL_XOR_SYNC(mask, value, lane_mask) \
  __shfl_xor_sync((SGLANG_SHFL_MASK_T)(mask), (value), (lane_mask))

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

__global__ static void apply_swiglu(const half* gate_up, half* out,
                                    int intermediate, int output_count) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= output_count) return;
  const int expert = index / intermediate;
  const int row = index % intermediate;
  const float gate = __half2float(gate_up[expert * 2 * intermediate + row]);
  const float up =
      __half2float(gate_up[expert * 2 * intermediate + intermediate + row]);
  out[index] = __float2half((gate / (1.0f + expf(-gate))) * up);
}

template <int M>
static void launch_fused_iq3s(const block_iq3_s* weights,
                              const block_q8_1* activations, half* output,
                              const int* expert_ids, int hidden, int rows,
                              int token_stride, long long expert_stride) {
  const int intermediate = rows / 2;
  constexpr int top_k = 10;
  const dim3 grid((intermediate + M - 1) / M, 1, top_k);
  const dim3 block(WARP_SIZE, M, 1);
  moe_vec_q_swiglu<half, QK_K, QI3_XS, block_iq3_s, 1,
                   vec_dot_iq3_s_q8_1>
      <<<grid, block>>>(weights, activations, output, expert_ids, top_k,
                        hidden, rows, token_stride, expert_stride);
}

template <int M>
static void launch_moe_iq3s(const block_iq3_s* weights,
                            const block_q8_1* activations, half* output,
                            const int* expert_ids, int hidden, int rows,
                            int token_stride, long long expert_stride) {
  constexpr int top_k = 10;
  const dim3 grid((rows + M - 1) / M, 1, top_k);
  const dim3 block(WARP_SIZE, M, 1);
  moe_vec_q<half, QK_K, QI3_XS, block_iq3_s, 1, vec_dot_iq3_s_q8_1>
      <<<grid, block>>>(weights, activations, output, expert_ids, top_k,
                        hidden, rows, token_stride, expert_stride);
}

template <int M, int STATIC_BLOCKS_PER_ROW = 0>
__global__ static void moe_vec_iq3s_pair_rows(
    const block_iq3_s* weights, const block_q8_1* activations, half* output,
    const int* expert_ids, int hidden, int rows, int token_stride,
    long long expert_stride) {
  constexpr int top_k = 10;
  const int intermediate = rows / 2;
  const int row = blockIdx.x * M + threadIdx.y;
  if (row >= intermediate) return;
  const int token = blockIdx.z / top_k;
  const int expert = expert_ids[blockIdx.z];
  const int blocks_per_row = hidden / QK_K;
  const int blocks_per_warp = WARP_SIZE / QI3_XS;
  const block_iq3_s* x = (const block_iq3_s*)
      ((const char*)weights + (long long)expert * expert_stride);
  const block_q8_1* y = (const block_q8_1*)
      (((const int*)activations) + token * token_stride);
  const int up_offset = intermediate * blocks_per_row;
  float gate_sum = 0.0f;
  float up_sum = 0.0f;
  if constexpr (STATIC_BLOCKS_PER_ROW > 0) {
#pragma unroll
    for (int iter = 0;
         iter < (STATIC_BLOCKS_PER_ROW + blocks_per_warp - 1) /
                    blocks_per_warp;
         ++iter) {
      const int i = threadIdx.x / QI3_XS + iter * blocks_per_warp;
      if (i < STATIC_BLOCKS_PER_ROW) {
        const int iqs = threadIdx.x % QI3_XS;
        const float2 pair = vec_dot_iq3_s_q8_1_pair(
            &x[row * blocks_per_row + i],
            &x[up_offset + row * blocks_per_row + i],
            &y[i * (QK_K / QK8_1)], iqs);
        gate_sum += pair.x;
        up_sum += pair.y;
      }
    }
  } else {
    for (int i = threadIdx.x / QI3_XS; i < blocks_per_row;
         i += blocks_per_warp) {
      const int iqs = threadIdx.x % QI3_XS;
      const float2 pair = vec_dot_iq3_s_q8_1_pair(
          &x[row * blocks_per_row + i],
          &x[up_offset + row * blocks_per_row + i],
          &y[i * (QK_K / QK8_1)], iqs);
      gate_sum += pair.x;
      up_sum += pair.y;
    }
  }
#pragma unroll
  for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
    gate_sum += SGLANG_SHFL_XOR_SYNC(uint32_t(-1), gate_sum, mask);
    up_sum += SGLANG_SHFL_XOR_SYNC(uint32_t(-1), up_sum, mask);
  }
  if (threadIdx.x == 0) {
    const float gate = (float)__float2half(gate_sum);
    const float up = (float)__float2half(up_sum);
    output[blockIdx.z * intermediate + row] =
        __float2half((gate / (1.0f + expf(-gate))) * up);
  }
}

template <int M, int STATIC_BLOCKS_PER_ROW = 0>
static void launch_paired_rows(const block_iq3_s* weights,
                               const block_q8_1* activations, half* output,
                               const int* expert_ids, int hidden, int rows,
                               int token_stride, long long expert_stride) {
  constexpr int top_k = 10;
  const int intermediate = rows / 2;
  const dim3 grid((intermediate + M - 1) / M, 1, top_k);
  const dim3 block(WARP_SIZE, M, 1);
  moe_vec_iq3s_pair_rows<M, STATIC_BLOCKS_PER_ROW><<<grid, block>>>(
      weights, activations, output, expert_ids, hidden, rows, token_stride,
      expert_stride);
}

template <typename LaunchA, typename LaunchB>
static void time_pair(LaunchA launch_a, LaunchB launch_b, int repeats,
                      int trials, float& median_a, float& median_b) {
  for (int i = 0; i < 10; ++i) {
    launch_a();
    launch_b();
  }
  HIP_CHECK(hipDeviceSynchronize());
  hipEvent_t start, stop;
  HIP_CHECK(hipEventCreate(&start));
  HIP_CHECK(hipEventCreate(&stop));
  std::vector<float> a, b;
  a.reserve(trials);
  b.reserve(trials);
  for (int trial = 0; trial < trials; ++trial) {
    auto measure = [&](auto launch) {
      HIP_CHECK(hipEventRecord(start));
      for (int i = 0; i < repeats; ++i) launch();
      HIP_CHECK(hipEventRecord(stop));
      HIP_CHECK(hipEventSynchronize(stop));
      float elapsed_ms = 0.0f;
      HIP_CHECK(hipEventElapsedTime(&elapsed_ms, start, stop));
      return elapsed_ms * 1000.0f / repeats;
    };
    if (trial % 2 == 0) {
      a.push_back(measure(launch_a));
      b.push_back(measure(launch_b));
    } else {
      b.push_back(measure(launch_b));
      a.push_back(measure(launch_a));
    }
  }
  HIP_CHECK(hipEventDestroy(start));
  HIP_CHECK(hipEventDestroy(stop));
  std::sort(a.begin(), a.end());
  std::sort(b.begin(), b.end());
  median_a = a[a.size() / 2];
  median_b = b[b.size() / 2];
}

int main(int argc, char** argv) {
  int repeats = 500;
  int trials = 13;
  if (argc > 1) repeats = std::atoi(argv[1]);
  if (argc > 2) trials = std::atoi(argv[2]);
  if (repeats < 1 || trials < 1) return 2;
  constexpr int hidden = 2560;
  constexpr int intermediate = 640;
  constexpr int rows = 2 * intermediate;
  constexpr int top_k = 10;
  constexpr int blocks_per_row = hidden / QK_K;
  constexpr int token_stride = (hidden / QK8_1) *
                               (sizeof(block_q8_1) / sizeof(int));
  constexpr long long expert_stride =
      (long long)rows * blocks_per_row * sizeof(block_iq3_s);
  constexpr size_t weight_count = (size_t)top_k * rows * blocks_per_row;
  constexpr size_t activation_count = hidden / QK8_1;
  constexpr size_t output_count = (size_t)top_k * intermediate;

  HIP_CHECK(hipSetDevice(0));
  hipDeviceProp_t props{};
  HIP_CHECK(hipGetDeviceProperties(&props, 0));
  std::printf("device=%s arch=gfx%d%d hidden=%d intermediate=%d top_k=%d\n",
              props.name, props.major, props.minor, hidden, intermediate,
              top_k);

  std::mt19937 rng(0x46544b56);
  std::uniform_int_distribution<int> byte_dist(0, 255);
  std::vector<block_iq3_s> host_weights(weight_count);
  for (auto& block : host_weights) {
    auto* bytes = reinterpret_cast<uint8_t*>(&block);
    for (size_t i = 0; i < sizeof(block); ++i) {
      bytes[i] = static_cast<uint8_t>(byte_dist(rng));
    }
    block.d = __float2half(0.001f);
  }
  std::vector<block_q8_1> host_activations(activation_count);
  for (auto& block : host_activations) {
    for (auto& value : block.qs) {
      value = static_cast<int8_t>(byte_dist(rng) - 128);
    }
    block.ds = __halves2half2(__float2half(0.01f), __float2half(0.0f));
  }
  std::vector<int> host_expert_ids(top_k);
  for (int i = 0; i < top_k; ++i) host_expert_ids[i] = i;

  block_iq3_s* weights = nullptr;
  block_q8_1* activations = nullptr;
  int* expert_ids = nullptr;
  half* gate_up = nullptr;
  half* matvec_alt = nullptr;
  half* fused_paired = nullptr;
  half* separate = nullptr;
  half* fused = nullptr;
  HIP_CHECK(hipMalloc(&weights, weight_count * sizeof(block_iq3_s)));
  HIP_CHECK(hipMalloc(&activations, activation_count * sizeof(block_q8_1)));
  HIP_CHECK(hipMalloc(&expert_ids, top_k * sizeof(int)));
  HIP_CHECK(hipMalloc(&gate_up, (size_t)top_k * rows * sizeof(half)));
  HIP_CHECK(hipMalloc(&matvec_alt, (size_t)top_k * rows * sizeof(half)));
  HIP_CHECK(hipMalloc(&separate, output_count * sizeof(half)));
  HIP_CHECK(hipMalloc(&fused, output_count * sizeof(half)));
  HIP_CHECK(hipMalloc(&fused_paired, output_count * sizeof(half)));
  HIP_CHECK(hipMemcpy(weights, host_weights.data(),
                      weight_count * sizeof(block_iq3_s), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(activations, host_activations.data(),
                      activation_count * sizeof(block_q8_1), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(expert_ids, host_expert_ids.data(),
                      top_k * sizeof(int), hipMemcpyHostToDevice));

  auto launch_separate = [&]() {
    launch_moe_iq3s<1>(weights, activations, gate_up, expert_ids, hidden, rows,
                       token_stride, expert_stride);
    apply_swiglu<<<(output_count + 255) / 256, 256>>>(
        gate_up, separate, intermediate, output_count);
  };
  launch_separate();
  HIP_CHECK(hipDeviceSynchronize());
  std::vector<half> reference(output_count);
  HIP_CHECK(hipMemcpy(reference.data(), separate,
                      output_count * sizeof(half), hipMemcpyDeviceToHost));

  auto report_mmv_y = [&](int mmv_y, auto launch) {
    float one_row_us = 0.0f;
    float candidate_us = 0.0f;
    auto one_row = [&]() {
      launch_moe_iq3s<1>(weights, activations, gate_up, expert_ids, hidden,
                         rows, token_stride, expert_stride);
    };
    time_pair(one_row, launch, repeats, trials, one_row_us, candidate_us);
    std::vector<half> baseline_values((size_t)top_k * rows);
    std::vector<half> candidate_values((size_t)top_k * rows);
    HIP_CHECK(hipMemcpy(baseline_values.data(), gate_up,
                        baseline_values.size() * sizeof(half),
                        hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(candidate_values.data(), matvec_alt,
                        candidate_values.size() * sizeof(half),
                        hipMemcpyDeviceToHost));
    int mismatches = 0;
    float max_abs = 0.0f;
    for (size_t i = 0; i < baseline_values.size(); ++i) {
      const float error = std::abs(__half2float(baseline_values[i]) -
                                   __half2float(candidate_values[i]));
      max_abs = std::max(max_abs, error);
      mismatches += std::memcmp(&baseline_values[i], &candidate_values[i],
                                sizeof(half)) != 0;
    }
    std::printf("MMV_Y=1 %.3f us; MMV_Y=%d %.3f us speedup=%.3fx "
                "mismatches=%d/%zu max_abs=%.7g\n",
                one_row_us, mmv_y, candidate_us, one_row_us / candidate_us,
                mismatches, baseline_values.size(), max_abs);
  };
  auto report = [&](int mmv_y, half* candidate_output, auto launch) {
    float separate_us = 0.0f;
    float fused_us = 0.0f;
    time_pair(launch_separate, launch, repeats, trials, separate_us, fused_us);
    std::vector<half> result(output_count);
    HIP_CHECK(hipMemcpy(result.data(), candidate_output,
                        output_count * sizeof(half),
                        hipMemcpyDeviceToHost));
    int mismatches = 0;
    float max_abs = 0.0f;
    for (size_t i = 0; i < output_count; ++i) {
      const float error = std::abs(__half2float(reference[i]) -
                                   __half2float(result[i]));
      max_abs = std::max(max_abs, error);
      mismatches += std::memcmp(&reference[i], &result[i], sizeof(half)) != 0;
    }
    std::printf("separate=%.3f us fused MMV_Y=%d=%.3f us speedup=%.3fx "
                "mismatches=%d/%zu max_abs=%.7g\n",
                separate_us, mmv_y, fused_us, separate_us / fused_us,
                mismatches, output_count, max_abs);
  };
  report(1, fused, [&]() {
    launch_fused_iq3s<1>(weights, activations, fused, expert_ids, hidden,
                         rows, token_stride, expert_stride);
  });
  report(4, fused, [&]() {
    launch_fused_iq3s<4>(weights, activations, fused, expert_ids, hidden,
                         rows, token_stride, expert_stride);
  });
  report(8, fused, [&]() {
    launch_fused_iq3s<8>(weights, activations, fused, expert_ids, hidden,
                         rows, token_stride, expert_stride);
  });
  report(16, fused, [&]() {
    launch_fused_iq3s<16>(weights, activations, fused, expert_ids, hidden,
                          rows, token_stride, expert_stride);
  });
  auto launch_paired = [&]() {
    moe_vec_iq3_s_q8_1_swiglu_paired_cuda<half>(
        weights, activations, fused_paired, expert_ids, top_k, 1, hidden, rows,
        token_stride, expert_stride, nullptr);
  };
  report(1, fused_paired, launch_paired);
  auto report_paired_rows = [&](const char* variant, int rows_per_cta,
                                auto launch) {
    float separate_us = 0.0f;
    float paired_us = 0.0f;
    time_pair(launch_separate, launch, repeats, trials, separate_us, paired_us);
    std::vector<half> result(output_count);
    HIP_CHECK(hipMemcpy(result.data(), fused_paired,
                        output_count * sizeof(half), hipMemcpyDeviceToHost));
    int mismatches = 0;
    float max_abs = 0.0f;
    for (size_t i = 0; i < output_count; ++i) {
      const float error = std::abs(__half2float(reference[i]) -
                                   __half2float(result[i]));
      max_abs = std::max(max_abs, error);
      mismatches += std::memcmp(&reference[i], &result[i], sizeof(half)) != 0;
    }
    std::printf("separate=%.3f us paired %s rows/CTA=%d %.3f us speedup=%.3fx "
                "mismatches=%d/%zu max_abs=%.7g\n",
                separate_us, variant, rows_per_cta, paired_us,
                separate_us / paired_us, mismatches, output_count, max_abs);
  };
  report_paired_rows("dynamic", 2, [&]() {
    launch_paired_rows<2>(weights, activations, fused_paired, expert_ids,
                          hidden, rows, token_stride, expert_stride);
  });
  report_paired_rows("dynamic", 4, [&]() {
    launch_paired_rows<4>(weights, activations, fused_paired, expert_ids,
                          hidden, rows, token_stride, expert_stride);
  });
  report_paired_rows("dynamic", 8, [&]() {
    launch_paired_rows<8>(weights, activations, fused_paired, expert_ids,
                          hidden, rows, token_stride, expert_stride);
  });
  report_paired_rows("static-10", 1, [&]() {
    launch_paired_rows<1, blocks_per_row>(
        weights, activations, fused_paired, expert_ids, hidden, rows,
        token_stride, expert_stride);
  });
  report_mmv_y(2, [&]() {
    launch_moe_iq3s<2>(weights, activations, matvec_alt, expert_ids, hidden,
                       rows, token_stride, expert_stride);
  });
  report_mmv_y(4, [&]() {
    launch_moe_iq3s<4>(weights, activations, matvec_alt, expert_ids, hidden,
                       rows, token_stride, expert_stride);
  });
  report_mmv_y(8, [&]() {
    launch_moe_iq3s<8>(weights, activations, matvec_alt, expert_ids, hidden,
                       rows, token_stride, expert_stride);
  });
  report_mmv_y(16, [&]() {
    launch_moe_iq3s<16>(weights, activations, matvec_alt, expert_ids, hidden,
                        rows, token_stride, expert_stride);
  });

  HIP_CHECK(hipFree(fused));
  HIP_CHECK(hipFree(fused_paired));
  HIP_CHECK(hipFree(separate));
  HIP_CHECK(hipFree(gate_up));
  HIP_CHECK(hipFree(matvec_alt));
  HIP_CHECK(hipFree(expert_ids));
  HIP_CHECK(hipFree(activations));
  HIP_CHECK(hipFree(weights));
  return 0;
}
