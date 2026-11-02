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

__global__ void quantize_q8_1(const half* x, block_q8_1* y, int columns,
                              int padded_columns) {
  const int column = blockDim.x * blockIdx.x + threadIdx.x;
  if (column >= padded_columns) return;
  const int row = blockIdx.y;
  const int block = row * (padded_columns / QK8_1) + column / QK8_1;
  const int lane = column % QK8_1;
  const float value = column < columns ? __half2float(x[row * columns + column]) : 0.0f;
  float amax = fabsf(value);
  float sum = value;
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    amax = fmaxf(amax, SGLANG_SHFL_XOR_SYNC_WIDTH(~0ull, amax, mask, QK8_1));
    sum += SGLANG_SHFL_XOR_SYNC_WIDTH(~0ull, sum, mask, QK8_1);
  }
  const float d = amax / 127.0f;
  y[block].qs[lane] = amax == 0.0f ? 0 : (int8_t)roundf(value / d);
  if (lane == 0) y[block].ds = __halves2half2(__float2half(d), __float2half(sum));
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
  constexpr int routes = 10;
  constexpr int experts = 32;
  constexpr int columns = 640;
  constexpr int padded = 1024;
  constexpr int rows = 2560;
  constexpr int q8_blocks_per_row = padded / QK8_1;
  if (repeats < 1 || trials < 1) return 2;
  HIP_CHECK(hipSetDevice(0));
  hipDeviceProp_t prop{};
  HIP_CHECK(hipGetDeviceProperties(&prop, 0));

  std::mt19937 rng(1179929430u);
  std::uniform_int_distribution<int> byte(0, 255);
  std::uniform_real_distribution<float> val(-1.0f, 1.0f);
  std::vector<block_iq4_nl> host_weights((size_t)experts * rows * columns / QK4_NL);
  for (auto& block : host_weights) {
    block.d = __float2half(0.02f);
    for (auto& q : block.qs) q = (uint8_t)byte(rng);
  }
  std::vector<half> host_x((size_t)routes * columns);
  for (auto& value : host_x) value = __float2half(val(rng));
  std::vector<int> host_ids(routes);
  for (int i = 0; i < routes; ++i) host_ids[i] = i;

  block_iq4_nl *d_weights = nullptr;
  half* d_x = nullptr;
  block_q8_1* d_q8 = nullptr;
  int* d_ids = nullptr;
  half *d_full = nullptr, *d_compact = nullptr;
  const size_t q8_bytes = (size_t)routes * q8_blocks_per_row * sizeof(block_q8_1);
  HIP_CHECK(hipMalloc(&d_weights, host_weights.size() * sizeof(block_iq4_nl)));
  HIP_CHECK(hipMalloc(&d_x, host_x.size() * sizeof(half)));
  HIP_CHECK(hipMalloc(&d_q8, q8_bytes));
  HIP_CHECK(hipMalloc(&d_ids, routes * sizeof(int)));
  HIP_CHECK(hipMalloc(&d_full, (size_t)routes * rows * sizeof(half)));
  HIP_CHECK(hipMalloc(&d_compact, (size_t)routes * rows * sizeof(half)));
  HIP_CHECK(hipMemcpy(d_weights, host_weights.data(), host_weights.size() * sizeof(block_iq4_nl), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_x, host_x.data(), host_x.size() * sizeof(half), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_ids, host_ids.data(), routes * sizeof(int), hipMemcpyHostToDevice));

  const int token_stride = q8_blocks_per_row * (sizeof(block_q8_1) / sizeof(int));
  const long long expert_stride = (long long)rows * columns / QK4_NL * sizeof(block_iq4_nl);
  hipStream_t stream;
  HIP_CHECK(hipStreamCreate(&stream));
  auto launch_moe = [&](half* output) {
    moe_vec_iq4_nl_q8_1_cuda<half>(
        d_weights, d_q8, output, d_ids, 1, routes, columns, rows,
        token_stride, expert_stride, stream);
  };
  auto run_full = [&] {
    quantize_q8_1<<<dim3(padded / 256, routes), 256, 0, stream>>>(d_x, d_q8, columns, padded);
    launch_moe(d_full);
  };
  auto run_compact = [&] {
    quantize_q8_1<<<dim3((columns + 255) / 256, routes), 256, 0, stream>>>(d_x, d_q8, columns, padded);
    launch_moe(d_compact);
  };
  Graph full = capture(stream, run_full);
  Graph compact = capture(stream, run_compact);
  HIP_CHECK(hipGraphLaunch(full.exec, stream));
  HIP_CHECK(hipGraphLaunch(compact.exec, stream));
  HIP_CHECK(hipStreamSynchronize(stream));
  std::vector<half> host_full((size_t)routes * rows), host_compact(host_full.size());
  HIP_CHECK(hipMemcpy(host_full.data(), d_full, host_full.size() * sizeof(half), hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(host_compact.data(), d_compact, host_compact.size() * sizeof(half), hipMemcpyDeviceToHost));
  int mismatches = 0;
  for (size_t i = 0; i < host_full.size(); ++i)
    mismatches += std::memcmp(&host_full[i], &host_compact[i], sizeof(half)) != 0;
  if (mismatches) {
    std::fprintf(stderr, "compact Q8 changed %d/%zu GEMV outputs\n", mismatches, host_full.size());
    return 1;
  }
  std::vector<float> full_times, compact_times;
  for (int trial = 0; trial < trials; ++trial) {
    for (int order = 0; order < 2; ++order) {
      const bool compact_first = (trial % 2) != order;
      const float first = measure(compact_first ? compact : full, stream, repeats);
      const float second = measure(compact_first ? full : compact, stream, repeats);
      (compact_first ? compact_times : full_times).push_back(first);
      (compact_first ? full_times : compact_times).push_back(second);
    }
  }
  const float full_us = median(full_times);
  const float compact_us = median(compact_times);
  std::printf("GPU: %s (%s) IQ4_NL down rows=%d in=%d routes=%d full_q8=%.3f us compact_q8=%.3f us speedup=%.3fx exact_mismatches=%d\n",
      prop.name, prop.gcnArchName, rows, columns, routes, full_us, compact_us,
      full_us / compact_us, mismatches);
  return 0;
}
