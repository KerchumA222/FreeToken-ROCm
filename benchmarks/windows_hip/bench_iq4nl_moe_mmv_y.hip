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

template <int M>
static void launch_iq4nl(const void* weights, const void* activations,
                         half* output, const int* expert_ids, int top_k,
                         int hidden, int intermediate, int token_stride,
                         long long expert_stride, hipStream_t stream) {
  const dim3 grid((hidden + M - 1) / M, 1, top_k);
  const dim3 block(WARP_SIZE, M, 1);
  moe_vec_q<half, QK4_NL, QI4_NL, block_iq4_nl,
            VDR_Q4_0_Q8_1_MMVQ, vec_dot_iq4_nl_q8_1>
      <<<grid, block, 0, stream>>>(weights, activations, output, expert_ids,
          top_k, intermediate, hidden, token_stride, expert_stride);
}

template <int VDR>
static __device__ __forceinline__ float vec_dot_iq4_nl_q8_1_vdr(
    const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
    const int& iqs) {
  const block_iq4_nl* bq = (const block_iq4_nl*)vbq;
  const uint16_t* q4 = (const uint16_t*)bq->qs + 2 * iqs;
  const int32_t* q8 = (const int32_t*)bq8_1->qs + iqs;
  const uint8_t* values = (const uint8_t*)kvalues_iq4nl;
  int v1, v2;
  int sumi1 = 0, sumi2 = 0;
#pragma unroll
  for (int l = 0; l < VDR; ++l) {
    const uint32_t aux = q4[2 * l] | (q4[2 * l + 1] << 16);
    get_int_from_table_16(aux, values, v1, v2);
    sumi1 = __dp4a(v1, q8[l + 0], sumi1);
    sumi2 = __dp4a(v2, q8[l + 4], sumi2);
  }
  const float d = __half2float(bq->d) * __low2float(bq8_1->ds);
  return d * (sumi1 + sumi2);
}

template <int VDR>
static __device__ __forceinline__ float vec_dot_iq4_nl_q8_1_vdr_u32(
    const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
    const int& iqs) {
  const block_iq4_nl* bq = (const block_iq4_nl*)vbq;
  const uint32_t* q4 = (const uint32_t*)bq->qs + iqs;
  const int32_t* q8 = (const int32_t*)bq8_1->qs + iqs;
  const uint8_t* values = (const uint8_t*)kvalues_iq4nl;
  int v1, v2;
  int sumi1 = 0, sumi2 = 0;
#pragma unroll
  for (int l = 0; l < VDR; ++l) {
    get_int_from_table_16(q4[l], values, v1, v2);
    sumi1 = __dp4a(v1, q8[l + 0], sumi1);
    sumi2 = __dp4a(v2, q8[l + 4], sumi2);
  }
  const float d = __half2float(bq->d) * __low2float(bq8_1->ds);
  return d * (sumi1 + sumi2);
}

template <int M, int VDR>
static void launch_iq4nl_vdr(const void* weights, const void* activations,
                             half* output, const int* expert_ids, int top_k,
                             int hidden, int intermediate, int token_stride,
                             long long expert_stride, hipStream_t stream) {
  const dim3 grid((hidden + M - 1) / M, 1, top_k);
  const dim3 block(WARP_SIZE, M, 1);
  moe_vec_q<half, QK4_NL, QI4_NL, block_iq4_nl, VDR,
            vec_dot_iq4_nl_q8_1_vdr<VDR>>
      <<<grid, block, 0, stream>>>(weights, activations, output, expert_ids,
          top_k, intermediate, hidden, token_stride, expert_stride);
}

template <int M, int VDR>
static void launch_iq4nl_vdr_u32(const void* weights, const void* activations,
                                 half* output, const int* expert_ids,
                                 int top_k, int hidden, int intermediate,
                                 int token_stride, long long expert_stride,
                                 hipStream_t stream) {
  const dim3 grid((hidden + M - 1) / M, 1, top_k);
  const dim3 block(WARP_SIZE, M, 1);
  moe_vec_q<half, QK4_NL, QI4_NL, block_iq4_nl, VDR,
            vec_dot_iq4_nl_q8_1_vdr_u32<VDR>>
      <<<grid, block, 0, stream>>>(weights, activations, output, expert_ids,
          top_k, intermediate, hidden, token_stride, expert_stride);
}

template <int M>
static float time_variant(const void* weights, const void* activations,
                          half* output, const int* expert_ids, int top_k,
                          int hidden, int intermediate, int token_stride,
                          long long expert_stride, int repeats, int trials,
                          hipStream_t stream) {
  auto launch = [&] {
    launch_iq4nl<M>(weights, activations, output, expert_ids, top_k, hidden,
                    intermediate, token_stride, expert_stride, stream);
  };
  for (int i = 0; i < 10; ++i) launch();
  HIP_CHECK(hipStreamSynchronize(stream));
  hipEvent_t start, stop;
  HIP_CHECK(hipEventCreate(&start));
  HIP_CHECK(hipEventCreate(&stop));
  std::vector<float> samples;
  samples.reserve(trials);
  for (int trial = 0; trial < trials; ++trial) {
    HIP_CHECK(hipEventRecord(start, stream));
    for (int i = 0; i < repeats; ++i) launch();
    HIP_CHECK(hipEventRecord(stop, stream));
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
static bool run_shape(const void* weights, const void* activations,
                      half* output, const int* expert_ids, int top_k,
                      int hidden, int intermediate, int token_stride,
                      long long expert_stride, int repeats, int trials,
                      hipStream_t stream, std::vector<half>& reference) {
  const size_t count = (size_t)top_k * hidden;
  const float us = time_variant<M>(weights, activations, output, expert_ids,
      top_k, hidden, intermediate, token_stride, expert_stride, repeats,
      trials, stream);
  std::vector<half> host(count);
  HIP_CHECK(hipMemcpy(host.data(), output, count * sizeof(half),
                      hipMemcpyDeviceToHost));
  if (M == 1) {
    reference = host;
  } else {
    int mismatches = 0;
    float max_abs = 0.0f;
    for (size_t i = 0; i < count; ++i) {
      mismatches += std::memcmp(&host[i], &reference[i], sizeof(half)) != 0;
      max_abs = std::max(max_abs, std::abs(__half2float(host[i]) -
                                           __half2float(reference[i])));
    }
    std::printf("MMV_Y=%d %.4f us mismatches=%d/%zu max_abs=%.7g\n",
                M, us, mismatches, count, max_abs);
    return mismatches == 0;
  }
  std::printf("MMV_Y=%d %.4f us reference\n", M, us);
  return true;
}

template <int M, int VDR>
static bool run_vdr(const void* weights, const void* activations, half* output,
                    const int* expert_ids, int top_k, int hidden,
                    int intermediate, int token_stride, long long expert_stride,
                    int repeats, int trials, hipStream_t stream,
                    const std::vector<half>& reference) {
  auto launch = [&] {
    launch_iq4nl_vdr<M, VDR>(weights, activations, output, expert_ids, top_k,
        hidden, intermediate, token_stride, expert_stride, stream);
  };
  for (int i = 0; i < 10; ++i) launch();
  HIP_CHECK(hipStreamSynchronize(stream));
  hipEvent_t start, stop;
  HIP_CHECK(hipEventCreate(&start));
  HIP_CHECK(hipEventCreate(&stop));
  std::vector<float> samples;
  samples.reserve(trials);
  for (int trial = 0; trial < trials; ++trial) {
    HIP_CHECK(hipEventRecord(start, stream));
    for (int i = 0; i < repeats; ++i) launch();
    HIP_CHECK(hipEventRecord(stop, stream));
    HIP_CHECK(hipEventSynchronize(stop));
    float elapsed_ms = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&elapsed_ms, start, stop));
    samples.push_back(elapsed_ms * 1000.0f / repeats);
  }
  HIP_CHECK(hipEventDestroy(start));
  HIP_CHECK(hipEventDestroy(stop));
  std::sort(samples.begin(), samples.end());
  const float us = samples[samples.size() / 2];
  std::vector<half> host(reference.size());
  HIP_CHECK(hipMemcpy(host.data(), output, host.size() * sizeof(half),
                      hipMemcpyDeviceToHost));
  int mismatches = 0;
  float max_abs = 0.0f;
  for (size_t i = 0; i < host.size(); ++i) {
    mismatches += std::memcmp(&host[i], &reference[i], sizeof(half)) != 0;
    max_abs = std::max(max_abs, std::abs(__half2float(host[i]) -
                                         __half2float(reference[i])));
  }
  std::printf("VDR=%d MMV_Y=%d %.4f us mismatches=%d/%zu max_abs=%.7g\n",
              VDR, M, us, mismatches, host.size(), max_abs);
  return max_abs <= 0.05f;
}

static bool interleaved_vdr_compare(
    const void* weights, const void* activations, half* output,
    const int* expert_ids, int top_k, int hidden, int intermediate,
    int token_stride, long long expert_stride, int repeats, int trials,
    hipStream_t stream, const std::vector<half>& reference) {
  constexpr int arms = 9;
  hipGraph_t graphs[arms]{};
  hipGraphExec_t executables[arms]{};
  auto capture = [&](int arm) {
    HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    if (arm == 0) {
      launch_iq4nl<1>(weights, activations, output, expert_ids, top_k,
          hidden, intermediate, token_stride, expert_stride, stream);
    } else if (arm < 5) {
      constexpr int mmv_y[] = {1, 2, 4, 8};
      const int m = mmv_y[arm - 1];
      if (m == 1) launch_iq4nl_vdr<1, 4>(weights, activations, output, expert_ids, top_k,
          hidden, intermediate, token_stride, expert_stride, stream);
      else if (m == 2) launch_iq4nl_vdr<2, 4>(weights, activations, output, expert_ids, top_k,
          hidden, intermediate, token_stride, expert_stride, stream);
      else if (m == 4) launch_iq4nl_vdr<4, 4>(weights, activations, output, expert_ids, top_k,
          hidden, intermediate, token_stride, expert_stride, stream);
      else launch_iq4nl_vdr<8, 4>(weights, activations, output, expert_ids, top_k,
          hidden, intermediate, token_stride, expert_stride, stream);
    } else {
      constexpr int mmv_y[] = {1, 2, 4, 8};
      const int m = mmv_y[arm - 5];
      if (m == 1) launch_iq4nl_vdr_u32<1, 4>(weights, activations, output,
          expert_ids, top_k, hidden, intermediate, token_stride, expert_stride, stream);
      else if (m == 2) launch_iq4nl_vdr_u32<2, 4>(weights, activations, output,
          expert_ids, top_k, hidden, intermediate, token_stride, expert_stride, stream);
      else if (m == 4) launch_iq4nl_vdr_u32<4, 4>(weights, activations, output,
          expert_ids, top_k, hidden, intermediate, token_stride, expert_stride, stream);
      else launch_iq4nl_vdr_u32<8, 4>(weights, activations, output,
          expert_ids, top_k, hidden, intermediate, token_stride, expert_stride, stream);
    }
    HIP_CHECK(hipStreamEndCapture(stream, &graphs[arm]));
    HIP_CHECK(hipGraphInstantiate(&executables[arm], graphs[arm], nullptr,
                                  nullptr, 0));
  };
  for (int arm = 0; arm < arms; ++arm) capture(arm);
  for (int arm = 0; arm < arms; ++arm) {
    for (int i = 0; i < 10; ++i) {
      HIP_CHECK(hipGraphLaunch(executables[arm], stream));
    }
  }
  HIP_CHECK(hipStreamSynchronize(stream));
  hipEvent_t start, stop;
  HIP_CHECK(hipEventCreate(&start));
  HIP_CHECK(hipEventCreate(&stop));
  std::vector<float> samples[arms];
  for (int trial = 0; trial < trials; ++trial) {
    for (int offset = 0; offset < arms; ++offset) {
      const int arm = (trial + offset) % arms;
      HIP_CHECK(hipEventRecord(start, stream));
      for (int i = 0; i < repeats; ++i) {
        HIP_CHECK(hipGraphLaunch(executables[arm], stream));
      }
      HIP_CHECK(hipEventRecord(stop, stream));
      HIP_CHECK(hipEventSynchronize(stop));
      float elapsed_ms = 0.0f;
      HIP_CHECK(hipEventElapsedTime(&elapsed_ms, start, stop));
      samples[arm].push_back(elapsed_ms * 1000.0f / repeats);
    }
  }
  const char* labels[] = {"VDR=2 MMV_Y=1", "VDR=4 MMV_Y=1",
                          "VDR=4 MMV_Y=2", "VDR=4 MMV_Y=4",
                          "VDR=4 MMV_Y=8", "VDR=4 MMV_Y=1 u32 load",
                          "VDR=4 MMV_Y=2 u32 load", "VDR=4 MMV_Y=4 u32 load",
                          "VDR=4 MMV_Y=8 u32 load"};
  const float baseline = [&] {
    std::sort(samples[0].begin(), samples[0].end());
    return samples[0][samples[0].size() / 2];
  }();
  for (int arm = 0; arm < arms; ++arm) {
    std::sort(samples[arm].begin(), samples[arm].end());
    const float us = samples[arm][samples[arm].size() / 2];
    std::printf("interleaved %s %.4f us speedup=%.3fx\n", labels[arm], us,
                baseline / us);
  }
  HIP_CHECK(hipGraphLaunch(executables[1], stream));
  HIP_CHECK(hipStreamSynchronize(stream));
  std::vector<half> old(reference.size());
  HIP_CHECK(hipMemcpy(old.data(), output, old.size() * sizeof(half),
                      hipMemcpyDeviceToHost));
  HIP_CHECK(hipGraphLaunch(executables[5], stream));
  HIP_CHECK(hipStreamSynchronize(stream));
  std::vector<half> host(reference.size());
  HIP_CHECK(hipMemcpy(host.data(), output, host.size() * sizeof(half),
                      hipMemcpyDeviceToHost));
  int mismatches = 0;
  float max_abs = 0.0f;
  for (size_t i = 0; i < host.size(); ++i) {
    mismatches += std::memcmp(&host[i], &old[i], sizeof(half)) != 0;
    max_abs = std::max(max_abs, std::abs(__half2float(host[i]) -
                                         __half2float(old[i])));
  }
  std::printf("VDR=4 MMV_Y=1 u32-vs-current mismatches=%d/%zu max_abs=%.7g\n",
              mismatches, host.size(), max_abs);
  HIP_CHECK(hipEventDestroy(start));
  HIP_CHECK(hipEventDestroy(stop));
  for (int arm = 0; arm < arms; ++arm) {
    HIP_CHECK(hipGraphExecDestroy(executables[arm]));
    HIP_CHECK(hipGraphDestroy(graphs[arm]));
  }
  return max_abs <= 0.05f;
}

int main(int argc, char** argv) {
  constexpr int hidden = 2560;
  constexpr int intermediate = 640;
  constexpr int top_k = 10;
  constexpr int experts = 256;
  const int repeats = argc > 1 ? std::atoi(argv[1]) : 500;
  const int trials = argc > 2 ? std::atoi(argv[2]) : 11;
  constexpr int padded = (intermediate + 511) / 512 * 512;
  constexpr int blocks_per_row = intermediate / QK4_NL;
  if (repeats < 1 || trials < 1) return 2;

  HIP_CHECK(hipSetDevice(0));
  hipDeviceProp_t prop{};
  HIP_CHECK(hipGetDeviceProperties(&prop, 0));
  std::printf("device=%s arch=gfx%d%d hidden=%d intermediate=%d top_k=%d\n",
              prop.name, prop.major, prop.minor, hidden, intermediate, top_k);

  std::mt19937 rng(0x4e4c4d4d);
  std::uniform_int_distribution<int> byte(0, 255);
  std::vector<block_iq4_nl> host_weights(
      (size_t)experts * hidden * blocks_per_row);
  for (auto& block : host_weights) {
    block.d = __float2half(0.02f);
    for (auto& q : block.qs) q = (uint8_t)byte(rng);
  }
  const int activation_blocks = padded / QK8_1;
  std::vector<block_q8_1> host_activations(top_k * activation_blocks);
  for (auto& block : host_activations) {
    for (auto& q : block.qs) q = (int8_t)(byte(rng) - 128);
    block.ds = __halves2half2(__float2half(0.01f), __float2half(0.0f));
  }
  std::vector<int> host_ids(top_k);
  for (int i = 0; i < top_k; ++i) host_ids[i] = i;

  block_iq4_nl* weights = nullptr;
  block_q8_1* activations = nullptr;
  int* expert_ids = nullptr;
  half* output = nullptr;
  HIP_CHECK(hipMalloc(&weights, host_weights.size() * sizeof(block_iq4_nl)));
  HIP_CHECK(hipMalloc(&activations,
                      host_activations.size() * sizeof(block_q8_1)));
  HIP_CHECK(hipMalloc(&expert_ids, top_k * sizeof(int)));
  HIP_CHECK(hipMalloc(&output, (size_t)top_k * hidden * sizeof(half)));
  HIP_CHECK(hipMemcpy(weights, host_weights.data(),
      host_weights.size() * sizeof(block_iq4_nl), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(activations, host_activations.data(),
      host_activations.size() * sizeof(block_q8_1), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(expert_ids, host_ids.data(), top_k * sizeof(int),
                      hipMemcpyHostToDevice));

  const int token_stride = activation_blocks *
      (sizeof(block_q8_1) / sizeof(int));
  const long long expert_stride = (long long)hidden * blocks_per_row *
      sizeof(block_iq4_nl);
  hipStream_t stream;
  HIP_CHECK(hipStreamCreate(&stream));
  std::vector<half> reference;
  bool ok = true;
#define RUN_M(M) ok &= run_shape<M>(weights, activations, output, expert_ids, \
    top_k, hidden, intermediate, token_stride, expert_stride, repeats, trials, \
    stream, reference)
  RUN_M(1);
  RUN_M(2);
  RUN_M(4);
  RUN_M(8);
  RUN_M(12);
  RUN_M(16);
  RUN_M(20);
  RUN_M(24);
  RUN_M(32);
#undef RUN_M
  ok &= run_vdr<1, 1>(weights, activations, output, expert_ids, top_k, hidden,
      intermediate, token_stride, expert_stride, repeats, trials, stream,
      reference);
  ok &= run_vdr<1, 4>(weights, activations, output, expert_ids, top_k, hidden,
      intermediate, token_stride, expert_stride, repeats, trials, stream,
      reference);
  ok &= run_vdr<4, 4>(weights, activations, output, expert_ids, top_k, hidden,
      intermediate, token_stride, expert_stride, repeats, trials, stream,
      reference);
  ok &= interleaved_vdr_compare(weights, activations, output, expert_ids, top_k,
      hidden, intermediate, token_stride, expert_stride, repeats, trials,
      stream, reference);

  HIP_CHECK(hipStreamDestroy(stream));
  HIP_CHECK(hipFree(output));
  HIP_CHECK(hipFree(expert_ids));
  HIP_CHECK(hipFree(activations));
  HIP_CHECK(hipFree(weights));
  return ok ? 0 : 1;
}
