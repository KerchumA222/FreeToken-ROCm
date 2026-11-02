#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <rocblas/rocblas.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <utility>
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
#include "../../python/freetoken/kernel/csrc/gguf/mmvq.cuh"
#include "../../python/freetoken/kernel/csrc/gguf/dequantize.cuh"

#define HIP_CHECK(call)                                                        \
  do {                                                                         \
    const hipError_t status = (call);                                          \
    if (status != hipSuccess) {                                                \
      std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__,                \
                   hipGetErrorString(status));                                 \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

#define ROCBLAS_CHECK(call)                                                    \
  do {                                                                         \
    const rocblas_status status = (call);                                      \
    if (status != rocblas_status_success) {                                    \
      std::fprintf(stderr, "%s:%d: rocBLAS status %d\n", __FILE__, __LINE__,  \
                   static_cast<int>(status));                                  \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

__global__ void quantize_q8_1(const half* input, block_q8_1* output,
                              int ncols, int rows) {
  const int lane = threadIdx.x;
  const int block = blockIdx.x;
  const int row = blockIdx.y;
  const int index = row * ncols + block * QK8_1 + lane;
  const float value = __half2float(input[index]);
  float amax = fabsf(value);
  float sum = value;
#pragma unroll
  for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync((SGLANG_SHFL_MASK_T)-1, amax, mask));
    sum += __shfl_xor_sync((SGLANG_SHFL_MASK_T)-1, sum, mask);
  }
  const float d = amax / 127.0f;
  output[row * (ncols / QK8_1) + block].qs[lane] =
      amax == 0.0f ? 0 : static_cast<int8_t>(roundf(value / d));
  if (lane == 0) {
    output[row * (ncols / QK8_1) + block].ds =
        __halves2half2(__float2half(d), __float2half(sum));
  }
}

struct Graph {
  hipGraph_t graph{};
  hipGraphExec_t exec{};
};

template <typename Fn>
Graph capture(hipStream_t stream, Fn&& fn) {
  Graph captured;
  HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
  fn();
  HIP_CHECK(hipStreamEndCapture(stream, &captured.graph));
  HIP_CHECK(hipGraphInstantiate(&captured.exec, captured.graph, nullptr, nullptr, 0));
  return captured;
}

float measure_once(Graph graph, hipStream_t stream, int repeats) {
  hipEvent_t start, stop;
  HIP_CHECK(hipEventCreate(&start));
  HIP_CHECK(hipEventCreate(&stop));
  for (int i = 0; i < 5; ++i) HIP_CHECK(hipGraphLaunch(graph.exec, stream));
  HIP_CHECK(hipStreamSynchronize(stream));
  HIP_CHECK(hipEventRecord(start, stream));
  for (int i = 0; i < repeats; ++i) HIP_CHECK(hipGraphLaunch(graph.exec, stream));
  HIP_CHECK(hipEventRecord(stop, stream));
  HIP_CHECK(hipEventSynchronize(stop));
  float elapsed = 0;
  HIP_CHECK(hipEventElapsedTime(&elapsed, start, stop));
  HIP_CHECK(hipEventDestroy(start));
  HIP_CHECK(hipEventDestroy(stop));
  return elapsed * 1000.0f / repeats;
}

std::pair<float, float> measure_pair(Graph first, Graph second, hipStream_t stream,
                                     int repeats, int trials) {
  std::vector<float> samples[2];
  for (int trial = 0; trial < trials; ++trial) {
    const int order[] = {trial % 2, 1 - trial % 2};
    for (const int arm : order) {
      samples[arm].push_back(measure_once(arm == 0 ? first : second, stream, repeats));
    }
  }
  for (auto& arm : samples) std::sort(arm.begin(), arm.end());
  return {samples[0][samples[0].size() / 2], samples[1][samples[1].size() / 2]};
}

int main(int argc, char** argv) {
  const int repeats = argc > 1 ? std::atoi(argv[1]) : 50;
  const int trials = argc > 2 ? std::atoi(argv[2]) : 7;
  const int rows_to_test[] = {1, 4, 8, 12, 16, 24, 32, 48, 64};
  const int out_sizes[] = {6240, 12800};
  constexpr int hidden = 2560;
  constexpr int blocks_per_row = hidden / QK_K;
  constexpr int q8_blocks_per_row = hidden / QK8_1;

  hipDeviceProp_t properties{};
  HIP_CHECK(hipGetDeviceProperties(&properties, 0));
  std::printf("GPU: %s (%s), IQ2_XS production kernels, graph replay\n",
              properties.name, properties.gcnArchName);
  rocblas_handle handle;
  ROCBLAS_CHECK(rocblas_create_handle(&handle));
  hipStream_t stream;
  HIP_CHECK(hipStreamCreate(&stream));
  ROCBLAS_CHECK(rocblas_set_stream(handle, stream));
  rocblas_half alpha{}, beta{};
  *reinterpret_cast<uint16_t*>(&alpha) = 0x3c00;
  *reinterpret_cast<uint16_t*>(&beta) = 0;
  std::mt19937 rng(20261006);
  std::uniform_int_distribution<int> grid(0, 511);
  std::uniform_int_distribution<int> signs(0, 127);
  std::uniform_int_distribution<int> byte(0, 255);
  std::normal_distribution<float> normal(0.0f, 1.0f);

  for (const int out_features : out_sizes) {
    std::vector<block_iq2_xs> host_weights(out_features * blocks_per_row);
    for (auto& block : host_weights) {
      uint16_t scale_bits = 0x211f;  // fp16 0.01
      std::memcpy(&block.d, &scale_bits, sizeof(scale_bits));
      for (int i = 0; i < QK_K / 8; ++i) {
        block.qs[i] = static_cast<uint16_t>(grid(rng) | (signs(rng) << 9));
      }
      for (auto& scale : block.scales) scale = static_cast<uint8_t>(byte(rng));
    }
    block_iq2_xs* weights;
    half* dense_weights;
    HIP_CHECK(hipMalloc(&weights, host_weights.size() * sizeof(block_iq2_xs)));
    HIP_CHECK(hipMalloc(&dense_weights,
                        static_cast<size_t>(out_features) * hidden * sizeof(half)));
    HIP_CHECK(hipMemcpy(weights, host_weights.data(),
                        host_weights.size() * sizeof(block_iq2_xs),
                        hipMemcpyHostToDevice));

    for (const int rows : rows_to_test) {
      std::vector<half> host_x(static_cast<size_t>(rows) * hidden);
      for (auto& value : host_x) value = __float2half(normal(rng));
      half* x;
      block_q8_1* x_q8;
      half* mmvq_output;
      half* gemm_output;
      HIP_CHECK(hipMalloc(&x, host_x.size() * sizeof(half)));
      HIP_CHECK(hipMalloc(&x_q8,
                          static_cast<size_t>(rows) * q8_blocks_per_row * sizeof(block_q8_1)));
      HIP_CHECK(hipMalloc(&mmvq_output,
                          static_cast<size_t>(rows) * out_features * sizeof(half)));
      HIP_CHECK(hipMalloc(&gemm_output,
                          static_cast<size_t>(rows) * out_features * sizeof(half)));
      HIP_CHECK(hipMemcpy(x, host_x.data(), host_x.size() * sizeof(half),
                          hipMemcpyHostToDevice));

      Graph mmvq = capture(stream, [&] {
        for (int first = 0; first < rows; first += 6) {
          const int count = std::min(6, rows - first);
          quantize_q8_1<<<dim3(q8_blocks_per_row, count), QK8_1, 0, stream>>>(
              x + static_cast<size_t>(first) * hidden,
              x_q8 + static_cast<size_t>(first) * q8_blocks_per_row, hidden, count);
          mul_mat_vec_iq2_xs_q8_1_cuda<half>(
              weights, x_q8 + static_cast<size_t>(first) * q8_blocks_per_row,
              mmvq_output + static_cast<size_t>(first) * out_features,
              hidden, out_features, count, stream);
        }
      });
      Graph dequant_gemm = capture(stream, [&] {
        dequantize_block_iq2_xs<<<out_features * blocks_per_row, 32, 0, stream>>>(
            weights, dense_weights);
        ROCBLAS_CHECK(rocblas_hgemm(
            handle, rocblas_operation_transpose, rocblas_operation_none,
            out_features, rows, hidden, &alpha,
            reinterpret_cast<const rocblas_half*>(dense_weights), hidden,
            reinterpret_cast<const rocblas_half*>(x), hidden, &beta,
            reinterpret_cast<rocblas_half*>(gemm_output), out_features));
      });

      HIP_CHECK(hipGraphLaunch(mmvq.exec, stream));
      HIP_CHECK(hipGraphLaunch(dequant_gemm.exec, stream));
      HIP_CHECK(hipStreamSynchronize(stream));
      std::vector<half> host_mmvq(static_cast<size_t>(rows) * out_features);
      std::vector<half> host_gemm(static_cast<size_t>(rows) * out_features);
      HIP_CHECK(hipMemcpy(host_mmvq.data(), mmvq_output,
                          host_mmvq.size() * sizeof(half), hipMemcpyDeviceToHost));
      HIP_CHECK(hipMemcpy(host_gemm.data(), gemm_output,
                          host_gemm.size() * sizeof(half), hipMemcpyDeviceToHost));
      float max_abs = 0.0f;
      double squared = 0.0;
      for (size_t i = 0; i < host_mmvq.size(); ++i) {
        const float diff = __half2float(host_mmvq[i]) - __half2float(host_gemm[i]);
        max_abs = std::max(max_abs, std::fabs(diff));
        squared += static_cast<double>(diff) * diff;
      }
      const auto [mmvq_us, gemm_us] = measure_pair(mmvq, dequant_gemm, stream,
                                                   repeats, trials);
      std::printf("out=%d rows=%d mmvq=%0.2f us dequant_gemm=%0.2f us "
                  "speedup=%0.3fx max_abs=%g rms=%g\n",
                  out_features, rows, mmvq_us, gemm_us, mmvq_us / gemm_us,
                  max_abs, std::sqrt(squared / host_mmvq.size()));

      HIP_CHECK(hipGraphExecDestroy(mmvq.exec));
      HIP_CHECK(hipGraphDestroy(mmvq.graph));
      HIP_CHECK(hipGraphExecDestroy(dequant_gemm.exec));
      HIP_CHECK(hipGraphDestroy(dequant_gemm.graph));
      HIP_CHECK(hipFree(x));
      HIP_CHECK(hipFree(x_q8));
      HIP_CHECK(hipFree(mmvq_output));
      HIP_CHECK(hipFree(gemm_output));
    }
    HIP_CHECK(hipFree(weights));
    HIP_CHECK(hipFree(dense_weights));
  }
  HIP_CHECK(hipStreamDestroy(stream));
  ROCBLAS_CHECK(rocblas_destroy_handle(handle));
  return 0;
}
