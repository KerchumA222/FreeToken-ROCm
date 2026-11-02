#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <rocwmma/rocwmma.hpp>

using cudaStream_t = hipStream_t;
namespace c10 {
struct BFloat16 {
  __host__ __device__ BFloat16(float value) : bits(__float2half(value)) {}
  half bits;
};
}  // namespace c10

#include "../../python/freetoken/kernel/csrc/gguf/ggml-common.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <vector>

#define HIP_CHECK(call)                                                        \
  do {                                                                         \
    const hipError_t status = (call);                                          \
    if (status != hipSuccess) {                                                \
      std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__,               \
                   hipGetErrorString(status));                                 \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

#define ROCBLAS_CHECK(call)                                                    \
  do {                                                                         \
    const rocblas_status status = (call);                                      \
    if (status != rocblas_status_success) {                                    \
      std::fprintf(stderr, "%s:%d: rocBLAS status %d\n", __FILE__, __LINE__, \
                   static_cast<int>(status));                                  \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

static const float kRocblasAlpha = 1.0f;
static const float kRocblasBeta = 0.0f;

static __device__ __forceinline__ float iq3s_value(const block_iq3_s* block,
                                                    int index) {
  const int ib = index / 32;
  const int within = index % 32;
  const int il = within / 8;
  const int j = within % 8;
  const uint8_t* qs = block->qs + 8 * ib;
  const uint32_t grid_index0 = qs[2 * il] | ((block->qh[ib] << (8 - 2 * il)) & 256);
  const uint32_t grid_index1 = qs[2 * il + 1] | ((block->qh[ib] << (7 - 2 * il)) & 256);
  const uint8_t* grid0 = reinterpret_cast<const uint8_t*>(iq3xs_grid + grid_index0);
  const uint8_t* grid1 = reinterpret_cast<const uint8_t*>(iq3xs_grid + grid_index1);
  const uint8_t signs = block->signs[4 * ib + il];
  const float d = __half2float(block->d)
      * (0.5f + ((block->scales[ib / 2] >> (4 * (ib % 2))) & 0xf)) * 0.5f;
  const uint8_t q = j < 4 ? grid0[j] : grid1[j - 4];
  return d * q * ((signs & kmask_iq2xs[j]) ? -1.0f : 1.0f);
}

__global__ void dequantize_iq3s(const block_iq3_s* __restrict__ packed,
                               half* __restrict__ dense, int rows, int cols) {
  const int block_index = blockIdx.x;
  const int row = blockIdx.y;
  const int expert = blockIdx.z;
  const block_iq3_s* source = packed +
      (static_cast<int64_t>(expert) * rows + row) * (cols / QK_K) + block_index;
  half* destination = dense + (static_cast<int64_t>(expert) * rows + row) * cols
      + block_index * QK_K;
  for (int lane = threadIdx.x; lane < QK_K; lane += blockDim.x) {
    destination[lane] = __float2half(iq3s_value(source, lane));
  }
}

template <int N_TILE, int K_BLOCK>
__global__ void iq3s_packed_gemm(const block_iq3_s* __restrict__ weights,
                                const half* __restrict__ input,
                                half* __restrict__ output,
                                int rows, int cols, int tokens) {
  using FragA = rocwmma::fragment<rocwmma::matrix_a, 16, 16, 16, half,
                                  rocwmma::row_major>;
  using FragB = rocwmma::fragment<rocwmma::matrix_b, 16, 16, 16, half,
                                  rocwmma::col_major>;
  using FragC = rocwmma::fragment<rocwmma::accumulator, 16, 16, 16, float>;
  static_assert(K_BLOCK >= 16 && K_BLOCK <= 256 && K_BLOCK % 16 == 0);
  static_assert(N_TILE == 16 || N_TILE == 64);
  __shared__ half a_tile[16 * K_BLOCK];
  __shared__ half b_tile[N_TILE * K_BLOCK];
  __shared__ float c_tile[N_TILE / 16][16 * 16];

  const int expert = blockIdx.z;
  const int row_base = blockIdx.y * 16;
  const int token_base = blockIdx.x * N_TILE;
  const int lane = threadIdx.x;
  const block_iq3_s* expert_weights = weights +
      static_cast<int64_t>(expert) * rows * (cols / QK_K);
  const half* expert_input = input + static_cast<int64_t>(expert) * tokens * cols;

  FragC accum[N_TILE / 16];
  for (int n_tile = 0; n_tile < N_TILE / 16; ++n_tile) {
    rocwmma::fill_fragment(accum[n_tile], 0.0f);
  }
  for (int k_base = 0; k_base < cols; k_base += K_BLOCK) {
    for (int item = lane; item < 16 * K_BLOCK; item += 32) {
      const int m = item / K_BLOCK;
      const int k = item % K_BLOCK;
      const int row = row_base + m;
      const int col = k_base + k;
      float value = 0.0f;
      if (row < rows && col < cols) {
        const block_iq3_s* block = expert_weights +
            static_cast<int64_t>(row) * (cols / QK_K) + col / QK_K;
        value = iq3s_value(block, col % QK_K);
      }
      a_tile[item] = __float2half(value);
    }
    for (int item = lane; item < N_TILE * K_BLOCK; item += 32) {
      const int token = item / K_BLOCK;
      const int k = item % K_BLOCK;
      const int row = token_base + token;
      const int col = k_base + k;
      b_tile[item] = row < tokens && col < cols
          ? expert_input[static_cast<int64_t>(row) * cols + col]
          : __float2half(0.0f);
    }
    __syncthreads();
    for (int sub_k = 0; sub_k < K_BLOCK; sub_k += 16) {
      FragA a;
      rocwmma::load_matrix_sync(a, a_tile + sub_k, K_BLOCK);
      for (int n_tile = 0; n_tile < N_TILE / 16; ++n_tile) {
        FragB b;
        rocwmma::load_matrix_sync(b, b_tile + n_tile * 16 * K_BLOCK + sub_k,
                                  K_BLOCK);
        rocwmma::mma_sync(accum[n_tile], a, b, accum[n_tile]);
      }
    }
    __syncthreads();
  }

  half* expert_out = output + static_cast<int64_t>(expert) * rows * tokens;
  for (int n_tile = 0; n_tile < N_TILE / 16; ++n_tile) {
    const int tile_token_base = token_base + n_tile * 16;
    rocwmma::store_matrix_sync(c_tile[n_tile], accum[n_tile], 16,
                               rocwmma::mem_row_major);
    __syncthreads();
    for (int item = lane; item < 256; item += 32) {
      const int m = item / 16;
      const int n = item % 16;
      if (row_base + m < rows && tile_token_base + n < tokens) {
        expert_out[static_cast<int64_t>(row_base + m) * tokens + tile_token_base + n]
            = __float2half(c_tile[n_tile][item]);
      }
    }
    __syncthreads();
  }
}

static void check(hipError_t status, const char* operation) {
  if (status != hipSuccess) {
    std::fprintf(stderr, "%s failed: %s\n", operation, hipGetErrorString(status));
    std::exit(1);
  }
}

static hipGraphExec_t capture(hipStream_t stream, const char* name,
                              const block_iq3_s* packed, const half* input,
                              half* dense, half* output, int experts, int rows,
                              int cols, int tokens, rocblas_handle handle,
                              const float* alpha, const float* beta,
                              int n_tile, int k_tile) {
  HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
  if (k_tile > 0) {
    const dim3 grid((tokens + n_tile - 1) / n_tile, (rows + 15) / 16, experts);
    if (n_tile == 16 && k_tile == 16) {
      hipLaunchKernelGGL(HIP_KERNEL_NAME(iq3s_packed_gemm<16, 16>), grid, dim3(32), 0,
                         stream, packed, input, output, rows, cols, tokens);
    } else if (n_tile == 16 && k_tile == 64) {
      hipLaunchKernelGGL(HIP_KERNEL_NAME(iq3s_packed_gemm<16, 64>), grid, dim3(32), 0,
                         stream, packed, input, output, rows, cols, tokens);
    } else if (n_tile == 16) {
      hipLaunchKernelGGL(HIP_KERNEL_NAME(iq3s_packed_gemm<16, 256>), grid, dim3(32), 0,
                         stream, packed, input, output, rows, cols, tokens);
    } else if (k_tile == 16) {
      hipLaunchKernelGGL(HIP_KERNEL_NAME(iq3s_packed_gemm<64, 16>), grid, dim3(32), 0,
                         stream, packed, input, output, rows, cols, tokens);
    } else if (k_tile == 64) {
      hipLaunchKernelGGL(HIP_KERNEL_NAME(iq3s_packed_gemm<64, 64>), grid, dim3(32), 0,
                         stream, packed, input, output, rows, cols, tokens);
    } else {
      hipLaunchKernelGGL(HIP_KERNEL_NAME(iq3s_packed_gemm<64, 256>), grid, dim3(32), 0,
                         stream, packed, input, output, rows, cols, tokens);
    }
  } else {
    const dim3 grid(cols / QK_K, rows, experts);
    hipLaunchKernelGGL(dequantize_iq3s, grid, dim3(32), 0, stream,
                       packed, dense, rows, cols);
    ROCBLAS_CHECK(rocblas_gemm_strided_batched_ex(
        handle, rocblas_operation_transpose, rocblas_operation_none,
        tokens, rows, cols, alpha,
        input, rocblas_datatype_f16_r, cols,
        static_cast<rocblas_stride>(tokens) * cols,
        dense, rocblas_datatype_f16_r, cols,
        static_cast<rocblas_stride>(rows) * cols,
        beta, output, rocblas_datatype_f16_r, tokens,
        static_cast<rocblas_stride>(rows) * tokens,
        output, rocblas_datatype_f16_r, tokens,
        static_cast<rocblas_stride>(rows) * tokens,
        experts, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
  }
  hipGraph_t graph{};
  HIP_CHECK(hipStreamEndCapture(stream, &graph));
  hipGraphExec_t executable{};
  HIP_CHECK(hipGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
  HIP_CHECK(hipGraphDestroy(graph));
  std::printf("captured %s graph\n", name);
  return executable;
}

static float time_graph(hipGraphExec_t executable, hipStream_t stream,
                        int repeats, int trials) {
  hipEvent_t start{}, stop{};
  HIP_CHECK(hipEventCreate(&start));
  HIP_CHECK(hipEventCreate(&stop));
  std::vector<float> samples;
  for (int i = 0; i < 5; ++i) HIP_CHECK(hipGraphLaunch(executable, stream));
  HIP_CHECK(hipStreamSynchronize(stream));
  for (int trial = 0; trial < trials; ++trial) {
    HIP_CHECK(hipEventRecord(start, stream));
    for (int i = 0; i < repeats; ++i) HIP_CHECK(hipGraphLaunch(executable, stream));
    HIP_CHECK(hipEventRecord(stop, stream));
    HIP_CHECK(hipEventSynchronize(stop));
    float elapsed_ms = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&elapsed_ms, start, stop));
    samples.push_back(elapsed_ms * 1000.0f / repeats);
  }
  HIP_CHECK(hipEventDestroy(stop));
  HIP_CHECK(hipEventDestroy(start));
  std::sort(samples.begin(), samples.end());
  return samples[samples.size() / 2];
}

int main(int argc, char** argv) {
  const int experts = argc > 1 ? std::atoi(argv[1]) : 8;
  const int intermediate = argc > 2 ? std::atoi(argv[2]) : 640;
  const int tokens = argc > 3 ? std::atoi(argv[3]) : 512;
  const int repeats = argc > 4 ? std::atoi(argv[4]) : 20;
  const int trials = argc > 5 ? std::atoi(argv[5]) : 7;
  const int n_tile = argc > 6 ? std::atoi(argv[6]) : 64;
  const int k_tile = argc > 7 ? std::atoi(argv[7]) : 256;
  const char* weight_path = argc > 8 ? argv[8] : nullptr;
  const int rows = 2 * intermediate;
  const int cols = 2560;
  if ((n_tile != 16 && n_tile != 64) ||
      (k_tile != 16 && k_tile != 64 && k_tile != 256)) {
    std::fprintf(stderr, "N tile must be 16 or 64; K tile must be 16, 64, or 256\n");
    return 2;
  }
  const int blocks_per_row = cols / QK_K;
  const size_t packed_bytes = static_cast<size_t>(experts) * rows * blocks_per_row
      * sizeof(block_iq3_s);
  std::vector<block_iq3_s> host_weights(experts * rows * blocks_per_row);
  if (weight_path) {
    std::ifstream stream(weight_path, std::ios::binary);
    if (!stream || !stream.read(reinterpret_cast<char*>(host_weights.data()), packed_bytes)) {
      std::fprintf(stderr, "cannot read %zu packed weight bytes from %s\n", packed_bytes,
                   weight_path);
      return 2;
    }
  } else {
    std::mt19937 rng(20261006);
    for (auto& block : host_weights) {
      block.d = __float2half(0.01f);
      for (auto& byte : block.qs) byte = static_cast<uint8_t>(rng());
      for (auto& byte : block.qh) byte = static_cast<uint8_t>(rng());
      for (auto& byte : block.signs) byte = static_cast<uint8_t>(rng());
      for (auto& byte : block.scales) byte = 0x11;
    }
  }
  std::vector<half> host_input(static_cast<size_t>(experts) * tokens * cols);
  std::mt19937 rng(90210);
  std::uniform_real_distribution<float> input_dist(-1.0f, 1.0f);
  for (half& value : host_input) value = __float2half(input_dist(rng));

  block_iq3_s* packed{};
  half* input{};
  half* dense{};
  half* baseline{};
  half* candidate{};
  const size_t output_elems = static_cast<size_t>(experts) * rows * tokens;
  HIP_CHECK(hipMalloc(&packed, packed_bytes));
  HIP_CHECK(hipMalloc(&input, host_input.size() * sizeof(half)));
  HIP_CHECK(hipMalloc(&dense, static_cast<size_t>(experts) * rows * cols * sizeof(half)));
  HIP_CHECK(hipMalloc(&baseline, output_elems * sizeof(half)));
  HIP_CHECK(hipMalloc(&candidate, output_elems * sizeof(half)));
  HIP_CHECK(hipMemcpy(packed, host_weights.data(), packed_bytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(input, host_input.data(), host_input.size() * sizeof(half),
                      hipMemcpyHostToDevice));

  hipStream_t stream{};
  HIP_CHECK(hipStreamCreate(&stream));
  rocblas_handle handle{};
  ROCBLAS_CHECK(rocblas_create_handle(&handle));
  ROCBLAS_CHECK(rocblas_set_stream(handle, stream));
  const auto* alpha = &kRocblasAlpha;
  const auto* beta = &kRocblasBeta;
  const auto baseline_graph = capture(stream, "dequant+bmm", packed, input, dense,
                                      baseline, experts, rows, cols, tokens,
                                      handle, alpha, beta, 16, 0);
  const auto candidate_graph = capture(stream, "packed-gemm", packed, input, dense,
                                       candidate, experts, rows, cols, tokens,
                                       handle, alpha, beta, n_tile, k_tile);

  std::vector<half> baseline_host(output_elems), candidate_host(output_elems);
  std::vector<half> dense_host(static_cast<size_t>(experts) * rows * cols);
  HIP_CHECK(hipGraphLaunch(baseline_graph, stream));
  HIP_CHECK(hipGraphLaunch(candidate_graph, stream));
  HIP_CHECK(hipStreamSynchronize(stream));
  HIP_CHECK(hipMemcpy(baseline_host.data(), baseline, output_elems * sizeof(half),
                      hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(candidate_host.data(), candidate, output_elems * sizeof(half),
                      hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(dense_host.data(), dense,
                      dense_host.size() * sizeof(half), hipMemcpyDeviceToHost));
  double squared_error = 0.0;
  float max_error = 0.0f;
  size_t max_error_index = 0;
  for (size_t i = 0; i < output_elems; ++i) {
    const float a = __half2float(baseline_host[i]);
    const float b = __half2float(candidate_host[i]);
    const float error = std::abs(a - b);
    if (error > max_error) {
      max_error = error;
      max_error_index = i;
    }
    squared_error += static_cast<double>(error) * error;
  }
  const double rms_error = std::sqrt(squared_error / output_elems);
  const size_t per_expert = static_cast<size_t>(rows) * tokens;
  const int debug_expert = static_cast<int>(max_error_index / per_expert);
  const int debug_row = static_cast<int>((max_error_index / tokens) % rows);
  const int debug_token = static_cast<int>(max_error_index % tokens);
  float cpu_dot = 0.0f;
  for (int k = 0; k < cols; ++k) {
    cpu_dot += __half2float(dense_host[
                   (static_cast<size_t>(debug_expert) * rows + debug_row) * cols + k])
        * __half2float(host_input[
                   (static_cast<size_t>(debug_expert) * tokens + debug_token) * cols + k]);
  }
  std::printf("parity_probe index=%zu baseline=%.7g candidate=%.7g\n", max_error_index,
              __half2float(baseline_host[max_error_index]),
              __half2float(candidate_host[max_error_index]));
  const size_t transposed_index = static_cast<size_t>(debug_expert) * rows * tokens
      + static_cast<size_t>(debug_token) * tokens + debug_row;
  std::printf("transposed_probe index=%zu baseline=%.7g candidate=%.7g\n",
              transposed_index, __half2float(baseline_host[transposed_index]),
              __half2float(candidate_host[transposed_index]));
  std::printf("cpu_dot expert=%d row=%d token=%d value=%.7g\n", debug_expert,
              debug_row, debug_token, cpu_dot);
  if (!std::isfinite(max_error) || max_error > 0.08f) {
    std::fprintf(stderr, "output parity failed: max_abs=%.6g rms=%.6g\n",
                 max_error, rms_error);
    return 3;
  }

  const float baseline_us = time_graph(baseline_graph, stream, repeats, trials);
  const float candidate_us = time_graph(candidate_graph, stream, repeats, trials);
  std::printf("device=gfx1100 experts=%d rows=%d cols=%d tokens_per_expert=%d\n",
              experts, rows, cols, tokens);
  std::printf("dequant+bmm_us=%.3f packed_gemm_us=%.3f speedup=%.3fx\n",
              baseline_us, candidate_us, baseline_us / candidate_us);
  std::printf("output_parity=max_abs:%.6g rms:%.6g dense_weight_bytes=%zu packed_weight_bytes=%zu\n",
              max_error, rms_error,
              static_cast<size_t>(experts) * rows * cols * sizeof(half), packed_bytes);

  HIP_CHECK(hipGraphExecDestroy(candidate_graph));
  HIP_CHECK(hipGraphExecDestroy(baseline_graph));
  ROCBLAS_CHECK(rocblas_destroy_handle(handle));
  HIP_CHECK(hipStreamDestroy(stream));
  HIP_CHECK(hipFree(candidate));
  HIP_CHECK(hipFree(baseline));
  HIP_CHECK(hipFree(dense));
  HIP_CHECK(hipFree(input));
  HIP_CHECK(hipFree(packed));
  return 0;
}
