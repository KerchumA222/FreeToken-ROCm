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

template <int M>
static void launch_iq2_s(const void* weights, const void* activations, half* out,
                         const int* expert_ids, int top_k, int hidden,
                         int rows, int token_stride, long long expert_stride,
                         hipStream_t stream) {
  const dim3 grid((rows + M - 1) / M, 1, top_k);
  const dim3 block(WARP_SIZE, M, 1);
  moe_vec_q<half, QK_K, QI2_S, block_iq2_s, 1, vec_dot_iq2_s_q8_1>
      <<<grid, block, 0, stream>>>(weights, activations, out, expert_ids, top_k,
                                   hidden, rows, token_stride, expert_stride);
}

template <int M>
static void launch_iq2_s_swiglu(const void* weights, const void* activations,
                                half* out, const int* expert_ids, int top_k,
                                int hidden, int rows, int token_stride,
                                long long expert_stride, hipStream_t stream) {
  const int intermediate = rows / 2;
  const dim3 grid((intermediate + M - 1) / M, 1, top_k);
  const dim3 block(WARP_SIZE, M, 1);
  moe_vec_q_swiglu<half, QK_K, QI2_S, block_iq2_s, 1, vec_dot_iq2_s_q8_1>
      <<<grid, block, 0, stream>>>(weights, activations, out, expert_ids, top_k,
                                   hidden, rows, token_stride, expert_stride);
}

__global__ void apply_swiglu(const half* gate_up, half* out, int intermediate,
                             int output_count) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= output_count) return;
  const int expert = index / intermediate;
  const int row = index % intermediate;
  const float gate = __half2float(gate_up[expert * 2 * intermediate + row]);
  const float up = __half2float(
      gate_up[expert * 2 * intermediate + intermediate + row]);
  out[index] = __float2half((gate / (1.0f + expf(-gate))) * up);
}

template <typename Launch>
static float time_launches(Launch launch, int repeats, int trials) {
  for (int i = 0; i < 10; ++i) launch();
  HIP_CHECK(hipDeviceSynchronize());
  hipEvent_t start, stop;
  HIP_CHECK(hipEventCreate(&start));
  HIP_CHECK(hipEventCreate(&stop));
  std::vector<float> samples;
  samples.reserve(trials);
  for (int trial = 0; trial < trials; ++trial) {
    HIP_CHECK(hipEventRecord(start));
    for (int i = 0; i < repeats; ++i) launch();
    HIP_CHECK(hipEventRecord(stop));
    HIP_CHECK(hipEventSynchronize(stop));
    float elapsed_ms = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&elapsed_ms, start, stop));
    samples.push_back(elapsed_ms * 1000.0f / repeats);
  }
  HIP_CHECK(hipEventDestroy(start));
  HIP_CHECK(hipEventDestroy(stop));
  std::sort(samples.begin(), samples.end());
  return samples[samples.size() / 2];
}

template <int M>
static float time_variant(const void* weights, const void* activations,
                          half* out, const int* expert_ids, int top_k,
                          int hidden, int rows, int token_stride,
                          long long expert_stride, int repeats, int trials) {
  auto launch = [&]() {
    launch_iq2_s<M>(weights, activations, out, expert_ids, top_k, hidden, rows,
                    token_stride, expert_stride, nullptr);
  };
  for (int i = 0; i < 10; ++i) launch();
  HIP_CHECK(hipDeviceSynchronize());

  hipEvent_t start, stop;
  HIP_CHECK(hipEventCreate(&start));
  HIP_CHECK(hipEventCreate(&stop));
  std::vector<float> samples;
  samples.reserve(trials);
  for (int trial = 0; trial < trials; ++trial) {
    HIP_CHECK(hipEventRecord(start));
    for (int i = 0; i < repeats; ++i) launch();
    HIP_CHECK(hipEventRecord(stop));
    HIP_CHECK(hipEventSynchronize(stop));
    float elapsed_ms = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&elapsed_ms, start, stop));
    samples.push_back(elapsed_ms * 1000.0f / repeats);
  }
  HIP_CHECK(hipEventDestroy(start));
  HIP_CHECK(hipEventDestroy(stop));
  std::sort(samples.begin(), samples.end());
  return samples[samples.size() / 2];
}

template <int M>
static void run_shape(const void* weights, const void* activations, half* out,
                      const int* expert_ids, int top_k, int hidden, int rows,
                      int token_stride, long long expert_stride, int repeats,
                      int trials, std::vector<half>& reference) {
  const size_t out_count = (size_t)top_k * rows;
  const float us = time_variant<M>(weights, activations, out, expert_ids, top_k,
                                   hidden, rows, token_stride, expert_stride,
                                   repeats, trials);
  std::vector<half> host(out_count);
  HIP_CHECK(hipMemcpy(host.data(), out, out_count * sizeof(half),
                      hipMemcpyDeviceToHost));
  if (M == 1) reference = host;
  int mismatches = 0;
  float max_abs_error = 0.0f;
  if (M != 1) {
    for (size_t i = 0; i < out_count; ++i) {
      const float error = std::abs(__half2float(host[i]) -
                                   __half2float(reference[i]));
      max_abs_error = std::max(max_abs_error, error);
      mismatches += std::memcmp(&host[i], &reference[i], sizeof(half)) != 0;
    }
  }
  std::printf("MMV_Y=%d %.4f us/kernel", M, us);
  if (M == 1) {
    std::printf(" reference\n");
  } else {
    std::printf(" mismatches=%d/%zu max_abs=%.7g\n", mismatches, out_count,
                max_abs_error);
  }
}

int main(int argc, char** argv) {
  int hidden = 2560;
  int intermediate = 640;
  int top_k = 10;
  int repeats = 500;
  int trials = 11;
  uint32_t seed = 0x46544b56;
  if (argc > 1) hidden = std::atoi(argv[1]);
  if (argc > 2) intermediate = std::atoi(argv[2]);
  if (argc > 3) top_k = std::atoi(argv[3]);
  if (argc > 4) repeats = std::atoi(argv[4]);
  if (argc > 5) trials = std::atoi(argv[5]);
  if (argc > 6) seed = (uint32_t)std::strtoul(argv[6], nullptr, 10);
  if (hidden % QK_K != 0 || intermediate < 1 || top_k < 1 ||
      repeats < 1 || trials < 1) {
    std::fprintf(stderr,
                 "usage: bench_iq2s_moe_mmv_y [hidden=2560] [intermediate=640] "
                 "[top_k=10] [repeats=500] [trials=11] [seed]\n");
    return 2;
  }

  HIP_CHECK(hipSetDevice(0));
  hipDeviceProp_t props{};
  HIP_CHECK(hipGetDeviceProperties(&props, 0));
  std::printf("device=%s arch=gfx%d%d hidden=%d intermediate=%d top_k=%d\n",
              props.name, props.major, props.minor, hidden, intermediate,
              top_k);

  const int rows = 2 * intermediate;
  const int blocks_per_row = hidden / QK_K;
  const int padded_hidden = (hidden + QK8_1 - 1) / QK8_1 * QK8_1;
  const int token_stride = (padded_hidden / QK8_1) *
                           (sizeof(block_q8_1) / sizeof(int));
  const long long expert_stride = (long long)rows * blocks_per_row *
                                  sizeof(block_iq2_s);
  const size_t weight_count = (size_t)top_k * rows * blocks_per_row;
  const size_t activation_count = padded_hidden / QK8_1;
  const size_t output_count = (size_t)top_k * rows;

  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> byte_dist(0, 255);
  std::vector<block_iq2_s> host_weights(weight_count);
  for (auto& block : host_weights) {
    auto* raw = reinterpret_cast<uint8_t*>(&block);
    for (size_t i = 0; i < sizeof(block); ++i) {
      raw[i] = static_cast<uint8_t>(byte_dist(rng));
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

  block_iq2_s* weights = nullptr;
  block_q8_1* activations = nullptr;
  int* expert_ids = nullptr;
  half* output = nullptr;
  half* swiglu_baseline = nullptr;
  half* swiglu_fused = nullptr;
  HIP_CHECK(hipMalloc(&weights, weight_count * sizeof(block_iq2_s)));
  HIP_CHECK(hipMalloc(&activations, activation_count * sizeof(block_q8_1)));
  HIP_CHECK(hipMalloc(&expert_ids, top_k * sizeof(int)));
  HIP_CHECK(hipMalloc(&output, output_count * sizeof(half)));
  HIP_CHECK(hipMalloc(&swiglu_baseline,
                      (size_t)top_k * intermediate * sizeof(half)));
  HIP_CHECK(hipMalloc(&swiglu_fused,
                      (size_t)top_k * intermediate * sizeof(half)));
  HIP_CHECK(hipMemcpy(weights, host_weights.data(),
                      weight_count * sizeof(block_iq2_s),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(activations, host_activations.data(),
                      activation_count * sizeof(block_q8_1),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(expert_ids, host_expert_ids.data(),
                      top_k * sizeof(int), hipMemcpyHostToDevice));

  std::vector<half> reference;
  run_shape<1>(weights, activations, output, expert_ids, top_k, hidden, rows,
               token_stride, expert_stride, repeats, trials, reference);
  run_shape<2>(weights, activations, output, expert_ids, top_k, hidden, rows,
               token_stride, expert_stride, repeats, trials, reference);
  run_shape<4>(weights, activations, output, expert_ids, top_k, hidden, rows,
               token_stride, expert_stride, repeats, trials, reference);
  run_shape<8>(weights, activations, output, expert_ids, top_k, hidden, rows,
               token_stride, expert_stride, repeats, trials, reference);
  run_shape<12>(weights, activations, output, expert_ids, top_k, hidden, rows,
                token_stride, expert_stride, repeats, trials, reference);
  run_shape<16>(weights, activations, output, expert_ids, top_k, hidden, rows,
                token_stride, expert_stride, repeats, trials, reference);
  run_shape<20>(weights, activations, output, expert_ids, top_k, hidden, rows,
                token_stride, expert_stride, repeats, trials, reference);
  run_shape<24>(weights, activations, output, expert_ids, top_k, hidden, rows,
                token_stride, expert_stride, repeats, trials, reference);
  run_shape<32>(weights, activations, output, expert_ids, top_k, hidden, rows,
                token_stride, expert_stride, repeats, trials, reference);

  const int swiglu_count = top_k * intermediate;
  auto separate = [&]() {
    launch_iq2_s<1>(weights, activations, output, expert_ids, top_k, hidden,
                   rows, token_stride, expert_stride, nullptr);
    apply_swiglu<<<(swiglu_count + 255) / 256, 256>>>(
        output, swiglu_baseline, intermediate, swiglu_count);
  };
  const float separate_us = time_launches(separate, repeats, trials);
  std::vector<half> baseline_host(swiglu_count);
  HIP_CHECK(hipMemcpy(baseline_host.data(), swiglu_baseline,
                      (size_t)swiglu_count * sizeof(half),
                      hipMemcpyDeviceToHost));
  std::printf("separate IQ2_S matvec + SwiGLU: %.4f us\n", separate_us);

  auto measure_fused = [&](const char* kernel_name, int mmv_y,
                           auto launch_fused) {
    const float fused_us = time_launches(launch_fused, repeats, trials);
    std::vector<half> fused_host(swiglu_count);
    HIP_CHECK(hipMemcpy(fused_host.data(), swiglu_fused,
                        (size_t)swiglu_count * sizeof(half),
                        hipMemcpyDeviceToHost));
    int mismatches = 0;
    float max_abs_error = 0.0f;
    for (int i = 0; i < swiglu_count; ++i) {
      const float error = std::abs(__half2float(fused_host[i]) -
                                   __half2float(baseline_host[i]));
      max_abs_error = std::max(max_abs_error, error);
      mismatches += std::memcmp(&fused_host[i], &baseline_host[i],
                                sizeof(half)) != 0;
    }
    std::printf("%s IQ2_S MMV_Y=%d: %.4f us, speedup=%.3fx, "
                "mismatches=%d/%d max_abs=%.7g\n",
                kernel_name, mmv_y, fused_us, separate_us / fused_us, mismatches,
                swiglu_count, max_abs_error);
  };
  measure_fused("fused", 1, [&]() {
    launch_iq2_s_swiglu<1>(weights, activations, swiglu_fused, expert_ids,
                           top_k, hidden, rows, token_stride, expert_stride,
                           nullptr);
  });
  measure_fused("fused", 4, [&]() {
    launch_iq2_s_swiglu<4>(weights, activations, swiglu_fused, expert_ids,
                           top_k, hidden, rows, token_stride, expert_stride,
                           nullptr);
  });
  measure_fused("fused", 8, [&]() {
    launch_iq2_s_swiglu<8>(weights, activations, swiglu_fused, expert_ids,
                           top_k, hidden, rows, token_stride, expert_stride,
                           nullptr);
  });
  measure_fused("fused", 12, [&]() {
    launch_iq2_s_swiglu<12>(weights, activations, swiglu_fused, expert_ids,
                            top_k, hidden, rows, token_stride, expert_stride,
                            nullptr);
  });
  measure_fused("fused", 16, [&]() {
    launch_iq2_s_swiglu<16>(weights, activations, swiglu_fused, expert_ids,
                            top_k, hidden, rows, token_stride, expert_stride,
                            nullptr);
  });
  measure_fused("fused", 24, [&]() {
    launch_iq2_s_swiglu<24>(weights, activations, swiglu_fused, expert_ids,
                            top_k, hidden, rows, token_stride, expert_stride,
                            nullptr);
  });

  HIP_CHECK(hipFree(swiglu_fused));
  HIP_CHECK(hipFree(swiglu_baseline));
  HIP_CHECK(hipFree(output));
  HIP_CHECK(hipFree(expert_ids));
  HIP_CHECK(hipFree(activations));
  HIP_CHECK(hipFree(weights));
  return 0;
}
