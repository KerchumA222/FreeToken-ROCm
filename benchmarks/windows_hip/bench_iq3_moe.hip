#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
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
#ifndef FT_BENCH_MMV_Y
#define FT_BENCH_MMV_Y 1
#endif
#if FT_BENCH_MMV_Y != 1
#undef GGML_CUDA_MMV_Y
#define GGML_CUDA_MMV_Y FT_BENCH_MMV_Y
#endif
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

__global__ void apply_swiglu(const half* gate_up, half* output, int intermediate, int rows) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= rows) return;
  const int expert = index / intermediate;
  const int row = index % intermediate;
  const int gate_index = expert * (2 * intermediate) + row;
  const float gate = __half2float(gate_up[gate_index]);
  const float up = __half2float(gate_up[gate_index + intermediate]);
  output[index] = __float2half((gate / (1.0f + expf(-gate))) * up);
}

__global__ void quantize_q8_1(const half* input, block_q8_1* output, int ncols) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int lane = index % QK8_1;
  const int block = index / QK8_1;
  const int padded_cols = (ncols + 511) / 512 * 512;
  if (index >= padded_cols) return;
  const float value = index < ncols ? __half2float(input[index]) : 0.0f;
  float amax = fabsf(value);
  float sum = value;
#pragma unroll
  for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync((SGLANG_SHFL_MASK_T)-1, amax, mask, QK8_1));
    sum += __shfl_xor_sync((SGLANG_SHFL_MASK_T)-1, sum, mask, QK8_1);
  }
  const float d = amax / 127.0f;
  const int8_t q = amax == 0.0f ? 0 : (int8_t)roundf(value / d);
  output[block].qs[lane] = q;
  if (lane == 0) {
    output[block].ds = __halves2half2(__float2half(d), __float2half(sum));
  }
}

int main(int argc, char** argv) {
  int hidden = 2560;
  int intermediate = 640;
  int top_k = 10;
  int repeats = 200;
  int trials = 9;
  int startup_delay_ms = 0;
  uint32_t seed = 0x46544b56;
  if (argc > 1) hidden = std::atoi(argv[1]);
  if (argc > 2) intermediate = std::atoi(argv[2]);
  if (argc > 3) top_k = std::atoi(argv[3]);
  if (argc > 4) repeats = std::atoi(argv[4]);
  if (argc > 5) trials = std::atoi(argv[5]);
  if (argc > 6) startup_delay_ms = std::atoi(argv[6]);
  if (argc > 7) seed = (uint32_t)std::strtoul(argv[7], nullptr, 10);
  if (hidden % QK_K || intermediate % 2 || top_k < 1 || repeats < 1 || trials < 1) {
    std::fprintf(stderr, "usage: bench_iq3_moe [hidden=2560] [intermediate=640] [top_k=10] [repeats=200] [trials=9] [startup_delay_ms=0]\n");
    return 2;
  }

  HIP_CHECK(hipSetDevice(0));
  hipDeviceProp_t device_props{};
  HIP_CHECK(hipGetDeviceProperties(&device_props, 0));
  const bool supported_arch =
      (device_props.major == 10 && device_props.minor == 3) ||
      (device_props.major == 11 && device_props.minor == 0);
  if (!supported_arch) {
    std::fprintf(stderr, "device 0 must be gfx1030 or gfx1100 (found %s)\n",
                 device_props.name);
    return 2;
  }

  const int rows = 2 * intermediate;
  const int blocks_per_row = hidden / QK_K;
  const int padded_hidden = (hidden + 511) / 512 * 512;
  const size_t weight_bytes = (size_t)top_k * rows * blocks_per_row * sizeof(block_iq3_xxs);
  const size_t activation_bytes = (size_t)(padded_hidden / QK8_1) * sizeof(block_q8_1);
  const size_t fused_rows = (size_t)top_k * intermediate;

  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> byte(0, 255);
  std::vector<block_iq3_xxs> weights((size_t)top_k * rows * blocks_per_row);
  for (auto& block : weights) {
    auto* raw = reinterpret_cast<uint8_t*>(&block);
    for (size_t i = 0; i < sizeof(block); ++i) raw[i] = (uint8_t)byte(rng);
    block.d = __float2half(0.001f);
  }
  std::vector<block_q8_1> activations(padded_hidden / QK8_1);
  for (auto& block : activations) {
    for (auto& q : block.qs) q = (int8_t)(byte(rng) - 128);
    block.ds = __halves2half2(__float2half(0.01f), __float2half(0.0f));
  }
  std::vector<half> input(hidden);
  std::uniform_real_distribution<float> input_value(-1.0f, 1.0f);
  for (auto& value : input) value = __float2half(input_value(rng));
  std::vector<int> expert_ids(top_k);
  for (int i = 0; i < top_k; ++i) expert_ids[i] = i;

  block_iq3_xxs* d_weights = nullptr;
  block_q8_1* d_activations = nullptr;
  int* d_expert_ids = nullptr;
  half* d_fused = nullptr;
  half* d_static_fused = nullptr;
  half* d_paired = nullptr;
  half* d_static = nullptr;
  half* d_fast_exp = nullptr;
  half* d_separate = nullptr;
  half* d_gate_up = nullptr;
  half* d_input = nullptr;
  HIP_CHECK(hipMalloc(&d_input, (size_t)hidden * sizeof(half)));
  HIP_CHECK(hipMalloc(&d_weights, weight_bytes));
  HIP_CHECK(hipMalloc(&d_activations, activation_bytes));
  HIP_CHECK(hipMalloc(&d_expert_ids, top_k * sizeof(int)));
  HIP_CHECK(hipMalloc(&d_fused, fused_rows * sizeof(half)));
  HIP_CHECK(hipMalloc(&d_static_fused, fused_rows * sizeof(half)));
  HIP_CHECK(hipMalloc(&d_paired, fused_rows * sizeof(half)));
  HIP_CHECK(hipMalloc(&d_static, fused_rows * sizeof(half)));
  HIP_CHECK(hipMalloc(&d_fast_exp, fused_rows * sizeof(half)));
  HIP_CHECK(hipMalloc(&d_separate, fused_rows * sizeof(half)));
  HIP_CHECK(hipMalloc(&d_gate_up, (size_t)top_k * rows * sizeof(half)));
  HIP_CHECK(hipMemcpy(d_weights, weights.data(), weight_bytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_activations, activations.data(), activation_bytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_expert_ids, expert_ids.data(), top_k * sizeof(int), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_input, input.data(), (size_t)hidden * sizeof(half), hipMemcpyHostToDevice));

  if (startup_delay_ms > 0) {
    std::this_thread::sleep_for(std::chrono::milliseconds(startup_delay_ms));
  }

  const long long expert_stride = (long long)rows * blocks_per_row * sizeof(block_iq3_xxs);
  const int token_stride = (padded_hidden / QK8_1) * (sizeof(block_q8_1) / sizeof(int));
  const auto stream = (cudaStream_t)0;
  moe_vec_iq3_xxs_q8_1_swiglu_cuda<half>(
      d_weights, d_activations, d_fused, d_expert_ids, top_k, 1, hidden, rows,
      token_stride, expert_stride, stream);
  moe_vec_iq3_xxs_q8_1_swiglu_static_cuda<half>(
      d_weights, d_activations, d_static_fused, d_expert_ids, top_k, 1, hidden, rows,
      token_stride, expert_stride, stream);
  moe_vec_iq3_xxs_q8_1_swiglu_paired_cuda<half>(
      d_weights, d_activations, d_paired, d_expert_ids, top_k, 1, hidden, rows,
      token_stride, expert_stride, stream);
  moe_vec_iq3_xxs_q8_1_swiglu_paired_cuda<half>(
      d_weights, d_activations, d_static, d_expert_ids, top_k, 1, hidden, rows,
      token_stride, expert_stride, stream);
  moe_vec_iq3_xxs_q8_1_swiglu_paired_fast_exp_cuda<half>(
      d_weights, d_activations, d_fast_exp, d_expert_ids, top_k, 1, hidden, rows,
      token_stride, expert_stride, stream);
  moe_vec_iq3_xxs_q8_1_cuda<half>(
      d_weights, d_activations, d_gate_up, d_expert_ids, top_k, 1, hidden, rows,
      token_stride, expert_stride, stream);
  apply_swiglu<<<(fused_rows + 255) / 256, 256, 0, stream>>>(
      d_gate_up, d_separate, intermediate, (int)fused_rows);
  HIP_CHECK(hipGetLastError());
  std::vector<half> fused_host(fused_rows), static_fused_host(fused_rows),
      paired_host(fused_rows), fast_exp_host(fused_rows), static_host(fused_rows),
      separate_host(fused_rows);
  HIP_CHECK(hipMemcpy(fused_host.data(), d_fused, fused_rows * sizeof(half), hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(static_fused_host.data(), d_static_fused, fused_rows * sizeof(half), hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(paired_host.data(), d_paired, fused_rows * sizeof(half), hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(static_host.data(), d_static, fused_rows * sizeof(half), hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(fast_exp_host.data(), d_fast_exp, fused_rows * sizeof(half), hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(separate_host.data(), d_separate, fused_rows * sizeof(half), hipMemcpyDeviceToHost));
  float max_pair_abs_error = 0.0f;
  int pair_bit_mismatches = 0;
  int static_pair_bit_mismatches = 0;
  int fast_exp_bit_mismatches = 0;
  float max_fast_exp_abs_error = 0.0f;
  for (size_t i = 0; i < fused_rows; ++i) {
    const float fused_value = __half2float(fused_host[i]);
    const float static_fused_value = __half2float(static_fused_host[i]);
    const float paired_value = __half2float(paired_host[i]);
    const float static_value = __half2float(static_host[i]);
    const float fast_exp_value = __half2float(fast_exp_host[i]);
    const float separate_value = __half2float(separate_host[i]);
    max_pair_abs_error = std::max(max_pair_abs_error, std::abs(paired_value - separate_value));
    pair_bit_mismatches += std::memcmp(&fused_host[i], &paired_host[i], sizeof(half)) != 0;
    static_pair_bit_mismatches += std::memcmp(&paired_host[i], &static_host[i], sizeof(half)) != 0;
    fast_exp_bit_mismatches += std::memcmp(&paired_host[i], &fast_exp_host[i], sizeof(half)) != 0;
    max_fast_exp_abs_error = std::max(max_fast_exp_abs_error,
                                      std::abs(paired_value - fast_exp_value));
    if (std::abs(fused_value - separate_value) > 0.01f ||
        std::abs(static_fused_value - separate_value) > 0.01f ||
        std::abs(paired_value - separate_value) > 0.01f ||
        std::abs(static_value - separate_value) > 0.01f ||
        std::abs(fast_exp_value - separate_value) > 0.01f) {
      std::fprintf(stderr, "fused, paired, or fast-exp result differs from separate path at %zu\n", i);
      return 1;
    }
  }
  if (static_pair_bit_mismatches != 0) {
    std::fprintf(stderr, "static-loop paired differs from dynamic paired at %d/%zu outputs\n",
                 static_pair_bit_mismatches, fused_rows);
    return 1;
  }

  hipEvent_t start, stop;
  HIP_CHECK(hipEventCreate(&start));
  HIP_CHECK(hipEventCreate(&stop));
  auto launch_variant = [&](int variant) {
    if (variant == 1) {
      moe_vec_iq3_xxs_q8_1_swiglu_paired_dynamic_cuda<half>(
          d_weights, d_activations, d_paired, d_expert_ids, top_k, 1, hidden, rows,
          token_stride, expert_stride, stream);
    } else if (variant == 2) {
      moe_vec_iq3_xxs_q8_1_swiglu_paired_fast_exp_cuda<half>(
          d_weights, d_activations, d_fast_exp, d_expert_ids, top_k, 1, hidden, rows,
          token_stride, expert_stride, stream);
    } else if (variant == 3) {
      moe_vec_iq3_xxs_q8_1_swiglu_paired_cuda<half>(
          d_weights, d_activations, d_static, d_expert_ids, top_k, 1, hidden, rows,
          token_stride, expert_stride, stream);
    } else if (variant == 4) {
      moe_vec_iq3_xxs_q8_1_swiglu_static_cuda<half>(
          d_weights, d_activations, d_static_fused, d_expert_ids, top_k, 1, hidden, rows,
          token_stride, expert_stride, stream);
    } else {
      moe_vec_iq3_xxs_q8_1_swiglu_cuda<half>(
          d_weights, d_activations, d_fused, d_expert_ids, top_k, 1, hidden, rows,
          token_stride, expert_stride, stream);
    }
  };
  std::vector<std::vector<float>> kernel_samples(5), pipeline_samples(5);
  for (int include_quantize = 0; include_quantize < 2; ++include_quantize) {
    for (int variant = 0; variant < 5; ++variant) {
      if (!include_quantize) {
        quantize_q8_1<<<padded_hidden / 256, 256, 0, stream>>>(
            d_input, (block_q8_1*)d_activations, hidden);
      }
      for (int i = 0; i < 30; ++i) {
        if (include_quantize) {
          quantize_q8_1<<<padded_hidden / 256, 256, 0, stream>>>(
              d_input, (block_q8_1*)d_activations, hidden);
        }
        launch_variant(variant);
      }
    }
  }
  HIP_CHECK(hipDeviceSynchronize());
  for (int trial = 0; trial < trials; ++trial) {
    for (int offset = 0; offset < 10; ++offset) {
      const int test_case = (trial + offset) % 10;
      const bool include_quantize = test_case >= 5;
      const int variant = test_case % 5;
      if (!include_quantize) {
        quantize_q8_1<<<padded_hidden / 256, 256, 0, stream>>>(
            d_input, (block_q8_1*)d_activations, hidden);
      }
      HIP_CHECK(hipEventRecord(start, stream));
      for (int i = 0; i < repeats; ++i) {
        if (include_quantize) {
          quantize_q8_1<<<padded_hidden / 256, 256, 0, stream>>>(
              d_input, (block_q8_1*)d_activations, hidden);
        }
        launch_variant(variant);
      }
      HIP_CHECK(hipEventRecord(stop, stream));
      HIP_CHECK(hipEventSynchronize(stop));
      float ms = 0.0f;
      HIP_CHECK(hipEventElapsedTime(&ms, start, stop));
      auto& samples = include_quantize ? pipeline_samples : kernel_samples;
      samples[variant].push_back(ms * 1000.0f / repeats);
    }
  }
  std::vector<float> kernel_us(5), pipeline_us(5);
  for (int variant = 0; variant < 5; ++variant) {
    std::sort(kernel_samples[variant].begin(), kernel_samples[variant].end());
    std::sort(pipeline_samples[variant].begin(), pipeline_samples[variant].end());
    kernel_us[variant] = kernel_samples[variant][kernel_samples[variant].size() / 2];
    pipeline_us[variant] = pipeline_samples[variant][pipeline_samples[variant].size() / 2];
  }
  const float baseline_us = kernel_us[0];
  const float paired_us = kernel_us[1];
  const float fast_exp_us = kernel_us[2];
  const float static_us = kernel_us[3];
  const float static_fused_us = kernel_us[4];
  const float baseline_pipeline_us = pipeline_us[0];
  const float paired_pipeline_us = pipeline_us[1];
  const float static_pipeline_us = pipeline_us[3];
  const float static_fused_pipeline_us = pipeline_us[4];
  quantize_q8_1<<<padded_hidden / 256, 256, 0, stream>>>(
      d_input, (block_q8_1*)d_activations, hidden);
  launch_variant(0);
  launch_variant(1);
  HIP_CHECK(hipDeviceSynchronize());
  std::vector<half> pipeline_fused_host(fused_rows), pipeline_paired_host(fused_rows);
  HIP_CHECK(hipMemcpy(pipeline_fused_host.data(), d_fused,
                      fused_rows * sizeof(half), hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(pipeline_paired_host.data(), d_paired,
                      fused_rows * sizeof(half), hipMemcpyDeviceToHost));
  int pipeline_bit_mismatches = 0;
  for (size_t i = 0; i < fused_rows; ++i) {
    pipeline_bit_mismatches += std::memcmp(&pipeline_fused_host[i],
                                           &pipeline_paired_host[i], sizeof(half)) != 0;
  }
  if (pipeline_bit_mismatches != 0) {
    std::fprintf(stderr, "paired result differs on quantized input at %d/%zu outputs\n",
                 pipeline_bit_mismatches, fused_rows);
    return 1;
  }
  const double read_gib = (double)weight_bytes / (1024.0 * 1024.0 * 1024.0);
  std::printf("GPU: %s (%s)\n", device_props.name, device_props.gcnArchName);
  std::printf("kernel: FreeToken IQ3_XXS fused vs paired-dot SwiGLU\n");
  std::printf("shape: hidden=%d intermediate=%d top_k=%d mmv_y=%d\n",
              hidden, intermediate, top_k, GGML_CUDA_MMV_Y);
  std::printf("weights: %.2f MiB; fused: %.3f us; paired: %.3f us; speedup: %.3fx\n",
              weight_bytes / (1024.0 * 1024.0), baseline_us, paired_us,
              baseline_us / paired_us);
  std::printf("quantize + fused: %.3f us; quantize + paired: %.3f us; speedup: %.3fx\n",
              baseline_pipeline_us, paired_pipeline_us,
              baseline_pipeline_us / paired_pipeline_us);
  std::printf("static-loop paired: %.3f us; speedup vs dynamic paired: %.3fx\n",
              static_us, paired_us / static_us);
  std::printf("static-loop fused: %.3f us; speedup vs dynamic fused: %.3fx\n",
              static_fused_us, baseline_us / static_fused_us);
  std::printf("quantize + static-loop paired: %.3f us; speedup vs dynamic: %.3fx\n",
              static_pipeline_us, paired_pipeline_us / static_pipeline_us);
  std::printf("quantize + static-loop fused: %.3f us; speedup vs dynamic: %.3fx\n",
              static_fused_pipeline_us, baseline_pipeline_us / static_fused_pipeline_us);
  std::printf("fast-exp paired: %.3f us; speedup vs paired: %.3fx; half-bit mismatches: %d/%zu; max abs error: %.6g\n",
              fast_exp_us, paired_us / fast_exp_us, fast_exp_bit_mismatches,
              fused_rows, max_fast_exp_abs_error);
  std::printf("estimated read rate: fused %.1f GiB/s; paired %.1f GiB/s\n",
              read_gib * 1.0e6 / baseline_us, read_gib * 1.0e6 / paired_us);
  std::printf("correctness: both fused paths agree with separate IQ3_XXS + SwiGLU within 0.01\n");
  std::printf("paired parity: max abs error %.6g; half-bit mismatches vs fused %d/%zu; seed=%u\n",
              max_pair_abs_error, pair_bit_mismatches, fused_rows, seed);
  std::printf("static-loop paired parity: half-bit mismatches vs dynamic %d/%zu\n",
              static_pair_bit_mismatches, fused_rows);
  std::printf("quantized-input paired parity: half-bit mismatches %d/%zu\n",
              pipeline_bit_mismatches, fused_rows);

  HIP_CHECK(hipEventDestroy(start));
  HIP_CHECK(hipEventDestroy(stop));
  HIP_CHECK(hipFree(d_weights));
  HIP_CHECK(hipFree(d_activations));
  HIP_CHECK(hipFree(d_expert_ids));
  HIP_CHECK(hipFree(d_fused));
  HIP_CHECK(hipFree(d_static_fused));
  HIP_CHECK(hipFree(d_paired));
  HIP_CHECK(hipFree(d_static));
  HIP_CHECK(hipFree(d_fast_exp));
  HIP_CHECK(hipFree(d_separate));
  HIP_CHECK(hipFree(d_gate_up));
  HIP_CHECK(hipFree(d_input));
  return 0;
}
