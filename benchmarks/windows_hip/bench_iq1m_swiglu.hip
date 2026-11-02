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
                                    int intermediate, int output_count);

template <int M>
static void launch_separate(const block_iq1_m* weights,
                            const block_q8_1* activations, half* gate_up,
                            half* output, const int* expert_ids, int top_k,
                            int hidden, int rows, int token_stride,
                            long long expert_stride, hipStream_t stream) {
  const dim3 grid((rows + M - 1) / M, 1, top_k);
  const dim3 block(WARP_SIZE, M, 1);
  moe_vec_q<half, QK_K, QI1_M, block_iq1_m, 1, vec_dot_iq1_m_q8_1>
      <<<grid, block, 0, stream>>>(weights, activations, gate_up, expert_ids, top_k,
                        hidden, rows, token_stride, expert_stride);
  const int count = top_k * (rows / 2);
  apply_swiglu<<<(count + 255) / 256, 256, 0, stream>>>(
      gate_up, output, rows / 2, count);
}

__global__ static void apply_swiglu(const half* gate_up, half* out,
                                    int intermediate, int output_count) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= output_count) return;
  const int expert = index / intermediate;
  const int row = index % intermediate;
  const float gate = __half2float(gate_up[expert * 2 * intermediate + row]);
  const float up = __half2float(
      gate_up[expert * 2 * intermediate + intermediate + row]);
  out[index] = __float2half((gate / (1.0f + expf(-gate))) * up);
}

template <int M, int StaticBlocks>
static void launch_fused(const block_iq1_m* weights,
                         const block_q8_1* activations, half* output,
                         const int* expert_ids, int top_k, int hidden,
                         int rows, int token_stride, long long expert_stride,
                         hipStream_t stream) {
  const int intermediate = rows / 2;
  const dim3 grid((intermediate + M - 1) / M, 1, top_k);
  const dim3 block(WARP_SIZE, M, 1);
  moe_vec_q_swiglu<half, QK_K, QI1_M, block_iq1_m, 1,
                   vec_dot_iq1_m_q8_1, StaticBlocks>
      <<<grid, block, 0, stream>>>(weights, activations, output, expert_ids, top_k, hidden,
                        rows, token_stride, expert_stride);
}

template <int M, int StaticBlocks>
__global__ static void iq1m_gate_up_parallel(
    const block_iq1_m* weights, const block_q8_1* activations, half* output,
    const int* expert_ids, int top_k, int hidden, int intermediate,
    int token_stride, long long expert_stride) {
  const int row = blockIdx.x * blockDim.y + threadIdx.y;
  const int token = blockIdx.z / top_k;
  const int expert = expert_ids[blockIdx.z];
  const int projection = threadIdx.z;
  const int blocks_per_row = hidden / QK_K;
  const int blocks_per_warp = WARP_SIZE / QI1_M;
  const block_iq1_m* expert_weights = (const block_iq1_m*)
      ((const char*)weights + (long long)expert * expert_stride);
  const int weight_row = row + projection * intermediate;
  const block_iq1_m* weight = expert_weights + weight_row * blocks_per_row;
  const block_q8_1* activation = (const block_q8_1*)
      (((const int*)activations) + token * token_stride);
  float partial = 0.0f;
  if constexpr (StaticBlocks > 0) {
#pragma unroll
    for (int iter = 0;
         iter < (StaticBlocks + blocks_per_warp - 1) / blocks_per_warp;
         ++iter) {
      const int i = threadIdx.x / QI1_M + iter * blocks_per_warp;
      if (i < StaticBlocks) {
        const int iqs = threadIdx.x % QI1_M;
        partial += vec_dot_iq1_m_q8_1(
            &weight[i], &activation[i * (QK_K / QK8_1)], iqs);
      }
    }
  } else {
    for (int i = threadIdx.x / QI1_M; i < blocks_per_row;
         i += blocks_per_warp) {
      const int iqs = threadIdx.x % QI1_M;
      partial += vec_dot_iq1_m_q8_1(
          &weight[i], &activation[i * (QK_K / QK8_1)], iqs);
    }
  }
#pragma unroll
  for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
    partial += SGLANG_SHFL_XOR_SYNC(uint32_t(-1), partial, mask);
  }
  __shared__ float sums[M][2];
  if (threadIdx.x == 0) sums[threadIdx.y][projection] = partial;
  __syncthreads();
  if (threadIdx.x == 0 && projection == 0) {
    const float gate = (float)__float2half(sums[threadIdx.y][0]);
    const float up = (float)__float2half(sums[threadIdx.y][1]);
    output[blockIdx.z * intermediate + row] =
        __float2half((gate / (1.0f + expf(-gate))) * up);
  }
}

template <int M, int StaticBlocks>
static void launch_parallel(const block_iq1_m* weights,
                            const block_q8_1* activations, half* output,
                            const int* expert_ids, int top_k, int hidden,
                            int intermediate, int token_stride,
                            long long expert_stride, hipStream_t stream) {
  const dim3 grid((intermediate + M - 1) / M, 1, top_k);
  const dim3 block(WARP_SIZE, M, 2);
  iq1m_gate_up_parallel<M, StaticBlocks><<<grid, block, 0, stream>>>(
      weights, activations, output, expert_ids, top_k, hidden, intermediate,
      token_stride, expert_stride);
}

static __device__ __forceinline__ float2 vec_dot_iq1_m_q8_1_pair(
    const block_iq1_m* gate, const block_iq1_m* up,
    const block_q8_1* activation, int iqs) {
  const int gate_packed = get_int_b4(gate->qs, iqs);
  const int up_packed = get_int_b4(up->qs, iqs);
  const uint8_t* gate_qs = (const uint8_t*)&gate_packed;
  const uint8_t* up_qs = (const uint8_t*)&up_packed;
  const uint16_t* gate_scales = (const uint16_t*)gate->scales;
  const uint16_t* up_scales = (const uint16_t*)up->scales;
  int gate_int[2] = {0, 0};
  int up_int[2] = {0, 0};
  float gate_delta[2] = {0.0f, 0.0f};
  float up_delta[2] = {0.0f, 0.0f};
#pragma unroll
  for (int l0 = 0; l0 < 8; l0 += 2) {
    const int gate_qhl =
        gate->qh[2 * iqs + l0 / 4] >> (4 * ((l0 / 2) % 2));
    const int up_qhl = up->qh[2 * iqs + l0 / 4] >> (4 * ((l0 / 2) % 2));
    const int gate_grid =
        iq1s_grid_gpu[gate_qs[l0 / 2] | ((gate_qhl & 0x07) << 8)];
    const int up_grid =
        iq1s_grid_gpu[up_qs[l0 / 2] | ((up_qhl & 0x07) << 8)];
    const int gate0 = (gate_grid >> 0) & 0x0F0F0F0F;
    const int gate1 = (gate_grid >> 4) & 0x0F0F0F0F;
    const int up0 = (up_grid >> 0) & 0x0F0F0F0F;
    const int up1 = (up_grid >> 4) & 0x0F0F0F0F;
    const int q0 = get_int_b4(activation[iqs].qs, l0 + 0);
    const int q1 = get_int_b4(activation[iqs].qs, l0 + 1);
    const int sub = l0 / 4;
    gate_int[sub] = __dp4a(gate0, q0, gate_int[sub]);
    gate_int[sub] = __dp4a(gate1, q1, gate_int[sub]);
    up_int[sub] = __dp4a(up0, q0, up_int[sub]);
    up_int[sub] = __dp4a(up1, q1, up_int[sub]);
    const float gate_d = -1.0f + IQ1M_DELTA -
        (gate_qhl & 0x08) * (2.0f * IQ1M_DELTA / 0x08);
    const float up_d = -1.0f + IQ1M_DELTA -
        (up_qhl & 0x08) * (2.0f * IQ1M_DELTA / 0x08);
    int sumy0 = __dp4a(q0, 0x01010101, 0);
    int sumy1 = __dp4a(q1, 0x01010101, 0);
    gate_delta[sub] += gate_d * (sumy0 + sumy1);
    up_delta[sub] += up_d * (sumy0 + sumy1);
  }
  iq1m_scale_t gate_scale, up_scale;
  const uint16_t gate_d_bits = (gate_scales[0] >> 12) |
      ((gate_scales[1] >> 8) & 0x00F0) |
      ((gate_scales[2] >> 4) & 0x0F00) | (gate_scales[3] & 0xF000);
  const uint16_t up_d_bits = (up_scales[0] >> 12) |
      ((up_scales[1] >> 8) & 0x00F0) |
      ((up_scales[2] >> 4) & 0x0F00) | (up_scales[3] & 0xF000);
  gate_scale.u16 = gate_d_bits;
  up_scale.u16 = up_d_bits;
  const float q8_scale = __low2float(activation[iqs].ds);
  const int gate_tmp = gate_scales[iqs / 2] >> (6 * (iqs % 2));
  const int up_tmp = up_scales[iqs / 2] >> (6 * (iqs % 2));
  const int gate_sc0 = 2 * ((gate_tmp >> 0) & 0x07) + 1;
  const int gate_sc1 = 2 * ((gate_tmp >> 3) & 0x07) + 1;
  const int up_sc0 = 2 * ((up_tmp >> 0) & 0x07) + 1;
  const int up_sc1 = 2 * ((up_tmp >> 3) & 0x07) + 1;
  const float gate_d = __half2float(gate_scale.f16) * q8_scale;
  const float up_d = __half2float(up_scale.f16) * q8_scale;
  return make_float2(
      gate_d * ((gate_int[0] + gate_delta[0]) * gate_sc0 +
                (gate_int[1] + gate_delta[1]) * gate_sc1),
      up_d * ((up_int[0] + up_delta[0]) * up_sc0 +
              (up_int[1] + up_delta[1]) * up_sc1));
}

template <int M, int StaticBlocks>
__global__ static void iq1m_gate_up_paired(
    const block_iq1_m* weights, const block_q8_1* activations, half* output,
    const int* expert_ids, int top_k, int hidden, int intermediate,
    int token_stride, long long expert_stride) {
  const int row = blockIdx.x * blockDim.y + threadIdx.y;
  const int token = blockIdx.z / top_k;
  const int expert = expert_ids[blockIdx.z];
  const int blocks_per_row = hidden / QK_K;
  const int blocks_per_warp = WARP_SIZE / QI1_M;
  const block_iq1_m* expert_weights = (const block_iq1_m*)
      ((const char*)weights + (long long)expert * expert_stride);
  const block_iq1_m* gate = expert_weights + row * blocks_per_row;
  const block_iq1_m* up = expert_weights +
      (intermediate + row) * blocks_per_row;
  const block_q8_1* activation = (const block_q8_1*)
      (((const int*)activations) + token * token_stride);
  float gate_sum = 0.0f;
  float up_sum = 0.0f;
  if constexpr (StaticBlocks > 0) {
#pragma unroll
    for (int iter = 0;
         iter < (StaticBlocks + blocks_per_warp - 1) / blocks_per_warp;
         ++iter) {
      const int i = threadIdx.x / QI1_M + iter * blocks_per_warp;
      if (i < StaticBlocks) {
        const float2 pair = vec_dot_iq1_m_q8_1_pair(
            &gate[i], &up[i], &activation[i * (QK_K / QK8_1)],
            threadIdx.x % QI1_M);
        gate_sum += pair.x;
        up_sum += pair.y;
      }
    }
  } else {
    for (int i = threadIdx.x / QI1_M; i < blocks_per_row;
         i += blocks_per_warp) {
      const float2 pair = vec_dot_iq1_m_q8_1_pair(
          &gate[i], &up[i], &activation[i * (QK_K / QK8_1)],
          threadIdx.x % QI1_M);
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
    const float gate_value = (float)__float2half(gate_sum);
    const float up_value = (float)__float2half(up_sum);
    output[blockIdx.z * intermediate + row] =
        __float2half((gate_value / (1.0f + expf(-gate_value))) * up_value);
  }
}

template <int M, int StaticBlocks>
static void launch_paired(const block_iq1_m* weights,
                          const block_q8_1* activations, half* output,
                          const int* expert_ids, int top_k, int hidden,
                          int intermediate, int token_stride,
                          long long expert_stride, hipStream_t stream) {
  const dim3 grid((intermediate + M - 1) / M, 1, top_k);
  const dim3 block(WARP_SIZE, M, 1);
  iq1m_gate_up_paired<M, StaticBlocks><<<grid, block, 0, stream>>>(
      weights, activations, output, expert_ids, top_k, hidden, intermediate,
      token_stride, expert_stride);
}

template <typename LaunchA, typename LaunchB>
static void time_pair(LaunchA launch_a, LaunchB launch_b, int repeats,
                      int trials, float& median_a, float& median_b,
                      hipStream_t stream) {
  hipGraph_t graphs[2]{};
  hipGraphExec_t executables[2]{};
  auto capture = [&](int arm, auto launch) {
    HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    launch();
    HIP_CHECK(hipStreamEndCapture(stream, &graphs[arm]));
    HIP_CHECK(hipGraphInstantiate(&executables[arm], graphs[arm], nullptr,
                                  nullptr, 0));
  };
  capture(0, launch_a);
  capture(1, launch_b);
  for (int i = 0; i < 10; ++i) {
    HIP_CHECK(hipGraphLaunch(executables[0], stream));
    HIP_CHECK(hipGraphLaunch(executables[1], stream));
  }
  HIP_CHECK(hipDeviceSynchronize());
  hipEvent_t start, stop;
  HIP_CHECK(hipEventCreate(&start));
  HIP_CHECK(hipEventCreate(&stop));
  std::vector<float> samples_a;
  std::vector<float> samples_b;
  samples_a.reserve(trials);
  samples_b.reserve(trials);
  for (int trial = 0; trial < trials; ++trial) {
    auto measure = [&](int arm) {
      HIP_CHECK(hipEventRecord(start, stream));
      for (int i = 0; i < repeats; ++i) {
        HIP_CHECK(hipGraphLaunch(executables[arm], stream));
      }
      HIP_CHECK(hipEventRecord(stop, stream));
      HIP_CHECK(hipEventSynchronize(stop));
      float elapsed_ms = 0.0f;
      HIP_CHECK(hipEventElapsedTime(&elapsed_ms, start, stop));
      return elapsed_ms * 1000.0f / repeats;
    };
    if (trial % 2 == 0) {
      samples_a.push_back(measure(0));
      samples_b.push_back(measure(1));
    } else {
      samples_b.push_back(measure(1));
      samples_a.push_back(measure(0));
    }
  }
  HIP_CHECK(hipEventDestroy(start));
  HIP_CHECK(hipEventDestroy(stop));
  for (int arm = 0; arm < 2; ++arm) {
    HIP_CHECK(hipGraphExecDestroy(executables[arm]));
    HIP_CHECK(hipGraphDestroy(graphs[arm]));
  }
  std::sort(samples_a.begin(), samples_a.end());
  std::sort(samples_b.begin(), samples_b.end());
  median_a = samples_a[samples_a.size() / 2];
  median_b = samples_b[samples_b.size() / 2];
}

int main(int argc, char** argv) {
  int hidden = 2560;
  int intermediate = 640;
  int top_k = 10;
  int repeats = 400;
  int trials = 11;
  if (argc > 1) hidden = std::atoi(argv[1]);
  if (argc > 2) intermediate = std::atoi(argv[2]);
  if (argc > 3) top_k = std::atoi(argv[3]);
  if (argc > 4) repeats = std::atoi(argv[4]);
  if (argc > 5) trials = std::atoi(argv[5]);
  if (hidden != 2560 || intermediate != 640 || top_k != 10 || repeats < 1 ||
      trials < 1) {
    std::fprintf(stderr, "usage: bench_iq1m_swiglu [hidden=2560] "
                         "[intermediate=640] [top_k=10] [repeats=400] "
                         "[trials=11]; this benchmark is shape-specific\n");
    return 2;
  }

  HIP_CHECK(hipSetDevice(0));
  hipDeviceProp_t props{};
  HIP_CHECK(hipGetDeviceProperties(&props, 0));
  std::printf("device=%s arch=gfx%d%d hidden=%d intermediate=%d top_k=%d\n",
              props.name, props.major, props.minor, hidden, intermediate,
              top_k);
  hipStream_t stream{};
  HIP_CHECK(hipStreamCreate(&stream));

  const int rows = 2 * intermediate;
  const int blocks_per_row = hidden / QK_K;
  const int token_stride = (hidden / QK8_1) *
                           (sizeof(block_q8_1) / sizeof(int));
  const long long expert_stride = (long long)rows * blocks_per_row *
                                  sizeof(block_iq1_m);
  const size_t weight_count = (size_t)top_k * rows * blocks_per_row;
  const size_t activation_count = hidden / QK8_1;
  const size_t route_count = (size_t)top_k * intermediate;
  std::mt19937 rng(0x46544b56);
  std::uniform_int_distribution<int> byte_dist(0, 255);
  std::vector<block_iq1_m> host_weights(weight_count);
  for (auto& block : host_weights) {
    auto* bytes = reinterpret_cast<uint8_t*>(&block);
    for (size_t i = 0; i < sizeof(block); ++i) {
      bytes[i] = static_cast<uint8_t>(byte_dist(rng));
    }
    const uint16_t d_bits = __half_as_ushort(__float2half(0.001f));
    auto* scales = reinterpret_cast<uint16_t*>(block.scales);
    scales[0] = (d_bits & 0x000f) << 12;
    scales[1] = (d_bits & 0x00f0) << 8;
    scales[2] = (d_bits & 0x0f00) << 4;
    scales[3] = d_bits & 0xf000;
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

  block_iq1_m* weights = nullptr;
  block_q8_1* activations = nullptr;
  int* expert_ids = nullptr;
  half* gate_up = nullptr;
  half* separate = nullptr;
  half* fused = nullptr;
  HIP_CHECK(hipMalloc(&weights, weight_count * sizeof(block_iq1_m)));
  HIP_CHECK(hipMalloc(&activations, activation_count * sizeof(block_q8_1)));
  HIP_CHECK(hipMalloc(&expert_ids, top_k * sizeof(int)));
  HIP_CHECK(hipMalloc(&gate_up, (size_t)top_k * rows * sizeof(half)));
  HIP_CHECK(hipMalloc(&separate, route_count * sizeof(half)));
  HIP_CHECK(hipMalloc(&fused, route_count * sizeof(half)));
  HIP_CHECK(hipMemcpy(weights, host_weights.data(),
                      weight_count * sizeof(block_iq1_m), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(activations, host_activations.data(),
                      activation_count * sizeof(block_q8_1), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(expert_ids, host_expert_ids.data(),
                      top_k * sizeof(int), hipMemcpyHostToDevice));

  auto separate_launch = [&]() {
    launch_separate<1>(weights, activations, gate_up, separate, expert_ids,
                       top_k, hidden, rows, token_stride, expert_stride,
                       stream);
  };
  std::vector<half> reference(route_count);
  separate_launch();
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipMemcpy(reference.data(), separate, route_count * sizeof(half),
                      hipMemcpyDeviceToHost));

  auto report = [&](const char* name, int mmv_y, auto launch) {
    float separate_us = 0.0f;
    float elapsed = 0.0f;
    time_pair(separate_launch, launch, repeats, trials, separate_us, elapsed,
              stream);
    std::vector<half> result(route_count);
    HIP_CHECK(hipMemcpy(result.data(), fused, route_count * sizeof(half),
                        hipMemcpyDeviceToHost));
    int mismatches = 0;
    float max_abs = 0.0f;
    for (size_t i = 0; i < route_count; ++i) {
      const float error = std::abs(__half2float(reference[i]) -
                                   __half2float(result[i]));
      max_abs = std::max(max_abs, error);
      mismatches += std::memcmp(&reference[i], &result[i], sizeof(half)) != 0;
    }
    std::printf("separate=%.3f us; %s MMV_Y=%d=%.3f us speedup=%.3fx "
                "mismatches=%d/%zu max_abs=%.7g\n",
                separate_us, name, mmv_y, elapsed, separate_us / elapsed,
                mismatches, route_count, max_abs);
  };
  report("separate", 2, [&]() {
    launch_separate<2>(weights, activations, gate_up, fused, expert_ids,
                       top_k, hidden, rows, token_stride, expert_stride,
                       stream);
  });
  report("separate", 4, [&]() {
    launch_separate<4>(weights, activations, gate_up, fused, expert_ids,
                       top_k, hidden, rows, token_stride, expert_stride,
                       stream);
  });
  report("separate", 8, [&]() {
    launch_separate<8>(weights, activations, gate_up, fused, expert_ids,
                       top_k, hidden, rows, token_stride, expert_stride,
                       stream);
  });
  report("separate", 16, [&]() {
    launch_separate<16>(weights, activations, gate_up, fused, expert_ids,
                        top_k, hidden, rows, token_stride, expert_stride,
                        stream);
  });
  report("fused dynamic", 1, [&]() {
    launch_fused<1, 0>(weights, activations, fused, expert_ids, top_k, hidden,
                       rows, token_stride, expert_stride, stream);
  });
  report("fused static", 1, [&]() {
    launch_fused<1, 10>(weights, activations, fused, expert_ids, top_k, hidden,
                        rows, token_stride, expert_stride, stream);
  });
  report("fused static", 2, [&]() {
    launch_fused<2, 10>(weights, activations, fused, expert_ids, top_k, hidden,
                        rows, token_stride, expert_stride, stream);
  });
  report("fused static", 4, [&]() {
    launch_fused<4, 10>(weights, activations, fused, expert_ids, top_k, hidden,
                        rows, token_stride, expert_stride, stream);
  });
  report("fused static", 8, [&]() {
    launch_fused<8, 10>(weights, activations, fused, expert_ids, top_k, hidden,
                        rows, token_stride, expert_stride, stream);
  });
  report("fused static", 16, [&]() {
    launch_fused<16, 10>(weights, activations, fused, expert_ids, top_k, hidden,
                         rows, token_stride, expert_stride, stream);
  });
  report("parallel static", 1, [&]() {
    launch_parallel<1, 10>(weights, activations, fused, expert_ids, top_k,
                           hidden, intermediate, token_stride, expert_stride,
                           stream);
  });
  report("parallel static", 2, [&]() {
    launch_parallel<2, 10>(weights, activations, fused, expert_ids, top_k,
                           hidden, intermediate, token_stride, expert_stride,
                           stream);
  });
  report("parallel static", 4, [&]() {
    launch_parallel<4, 10>(weights, activations, fused, expert_ids, top_k,
                           hidden, intermediate, token_stride, expert_stride,
                           stream);
  });
  report("parallel static", 8, [&]() {
    launch_parallel<8, 10>(weights, activations, fused, expert_ids, top_k,
                           hidden, intermediate, token_stride, expert_stride,
                           stream);
  });
  report("paired static", 1, [&]() {
    launch_paired<1, 10>(weights, activations, fused, expert_ids, top_k,
                         hidden, intermediate, token_stride, expert_stride,
                         stream);
  });
  report("paired static", 2, [&]() {
    launch_paired<2, 10>(weights, activations, fused, expert_ids, top_k,
                         hidden, intermediate, token_stride, expert_stride,
                         stream);
  });
  report("paired static", 4, [&]() {
    launch_paired<4, 10>(weights, activations, fused, expert_ids, top_k,
                         hidden, intermediate, token_stride, expert_stride,
                         stream);
  });
  report("paired static", 8, [&]() {
    launch_paired<8, 10>(weights, activations, fused, expert_ids, top_k,
                         hidden, intermediate, token_stride, expert_stride,
                         stream);
  });

  HIP_CHECK(hipFree(fused));
  HIP_CHECK(hipFree(separate));
  HIP_CHECK(hipFree(gate_up));
  HIP_CHECK(hipFree(expert_ids));
  HIP_CHECK(hipFree(activations));
  HIP_CHECK(hipFree(weights));
  HIP_CHECK(hipStreamDestroy(stream));
  return 0;
}
