#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define HIP_CHECK(call) do {                                                   \
  const hipError_t status = (call);                                            \
  if (status != hipSuccess) {                                                  \
    std::fprintf(stderr, "%s failed: %s\n", #call, hipGetErrorString(status)); \
    std::exit(1);                                                               \
  }                                                                             \
} while (0)

#define ROCBLAS_CHECK(call) do {                                               \
  const rocblas_status status = (call);                                        \
  if (status != rocblas_status_success) {                                      \
    std::fprintf(stderr, "%s failed: rocBLAS status %d\n", #call,             \
                 static_cast<int>(status));                                    \
    std::exit(1);                                                               \
  }                                                                             \
} while (0)

constexpr int kQueryHeads = 24;
constexpr int kKvHeads = 2;
constexpr int kGroup = kQueryHeads / kKvHeads;
constexpr int kDim = 256;
constexpr int kRatio = 4;
constexpr int kPageSize = 64;

__global__ void expand_blocks(const int* blocks, int* tokens, int topk) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < topk) tokens[i] = blocks[i / kRatio] * kRatio + i % kRatio;
}

template <int TILE_TOKENS, int DLANES, bool COMPRESSED>
__global__ void gather_kv(const int* indices, const half* k_cache,
                          const half* v_cache, half* k_out, half* v_out,
                          int topk, int context) {
  __shared__ int logical_tokens[TILE_TOKENS];
  const int token_lane = threadIdx.x / DLANES;
  const int dim_lane = threadIdx.x % DLANES;
  const int token_slot = blockIdx.x * TILE_TOKENS + token_lane;
  const int kv_head = blockIdx.y;
  if (dim_lane == 0) {
    int token = 0;
    if (token_slot < topk) {
      if constexpr (COMPRESSED) {
        token = indices[token_slot / kRatio] * kRatio + token_slot % kRatio;
      } else {
        token = indices[token_slot];
      }
    }
    logical_tokens[token_lane] = token;
  }
  __syncthreads();
  const int token = logical_tokens[token_lane];
  if (token_slot < topk && token < context) {
    for (int d = dim_lane; d < kDim; d += DLANES) {
      const size_t src = ((size_t)token * kKvHeads + kv_head) * kDim + d;
      const size_t dst = (size_t)kv_head * kDim * topk + (size_t)token_slot * kDim + d;
      k_out[dst] = k_cache[src];
      v_out[dst] = v_cache[src];
    }
  }
}

__global__ void softmax_scores(half* scores, int topk) {
  const int head = blockIdx.x % kGroup;
  const int kv_head = blockIdx.x / kGroup;
  const int tid = threadIdx.x;
  __shared__ float reduction[256];
  const size_t base = (size_t)kv_head * kGroup * topk + (size_t)head * topk;
  float local_max = -INFINITY;
  for (int token = tid; token < topk; token += blockDim.x) {
    const float score = __half2float(scores[base + token]) /
                        sqrtf((float)kDim);
    local_max = fmaxf(local_max, score);
  }
  reduction[tid] = local_max;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) reduction[tid] = fmaxf(reduction[tid], reduction[tid + stride]);
    __syncthreads();
  }
  const float max_score = reduction[0];
  float local_sum = 0.0f;
  for (int token = tid; token < topk; token += blockDim.x) {
    const size_t offset = base + token;
    const float score = __half2float(scores[offset]) / sqrtf((float)kDim);
    const float probability = expf(score - max_score);
    scores[offset] = __float2half(probability);
    local_sum += probability;
  }
  reduction[tid] = local_sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) reduction[tid] += reduction[tid + stride];
    __syncthreads();
  }
  const float inv_sum = 1.0f / reduction[0];
  for (int token = tid; token < topk; token += blockDim.x) {
    const size_t offset = base + token;
    scores[offset] = __float2half(__half2float(scores[offset]) * inv_sum);
  }
}

struct Graph {
  hipGraph_t graph{};
  hipGraphExec_t exec{};
};

template <typename Fn>
static Graph capture(Fn&& fn, hipStream_t stream) {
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

static float measure(hipGraphExec_t graph, hipEvent_t start, hipEvent_t stop,
                     hipStream_t stream, int repeats) {
  HIP_CHECK(hipEventRecord(start, stream));
  for (int i = 0; i < repeats; ++i) HIP_CHECK(hipGraphLaunch(graph, stream));
  HIP_CHECK(hipEventRecord(stop, stream));
  HIP_CHECK(hipEventSynchronize(stop));
  float elapsed = 0.0f;
  HIP_CHECK(hipEventElapsedTime(&elapsed, start, stop));
  return elapsed * 1000.0f / repeats;
}

static std::pair<float, float> measure_pair(hipGraphExec_t expanded,
                                            hipGraphExec_t compressed,
                                            hipStream_t stream, int repeats,
                                            int trials) {
  hipEvent_t start, stop;
  HIP_CHECK(hipEventCreate(&start));
  HIP_CHECK(hipEventCreate(&stop));
  std::vector<float> expanded_times, compressed_times;
  for (int i = 0; i < 5; ++i) {
    HIP_CHECK(hipGraphLaunch(expanded, stream));
    HIP_CHECK(hipGraphLaunch(compressed, stream));
  }
  HIP_CHECK(hipStreamSynchronize(stream));
  for (int trial = 0; trial < trials; ++trial) {
    if ((trial & 1) == 0) {
      expanded_times.push_back(measure(expanded, start, stop, stream, repeats));
      compressed_times.push_back(measure(compressed, start, stop, stream, repeats));
    } else {
      compressed_times.push_back(measure(compressed, start, stop, stream, repeats));
      expanded_times.push_back(measure(expanded, start, stop, stream, repeats));
    }
  }
  HIP_CHECK(hipEventDestroy(start));
  HIP_CHECK(hipEventDestroy(stop));
  return {median(expanded_times), median(compressed_times)};
}

template <int TILE_TOKENS, int DLANES>
static void run_config(const int* d_blocks, int* d_expanded,
                       const half* d_k_cache, const half* d_v_cache,
                       const half* d_q, half* d_k_expanded, half* d_v_expanded,
                       half* d_k_compressed, half* d_v_compressed,
                       half* d_scores_expanded, half* d_scores_compressed,
                       half* d_out_expanded, half* d_out_compressed,
                       int context, int topk, int repeats, int trials,
                       rocblas_handle handle, hipStream_t stream) {
  const int gather_grid = (topk + TILE_TOKENS - 1) / TILE_TOKENS;
  const int gather_threads = TILE_TOKENS * DLANES;
  const auto run_attention = [&](bool compressed) {
    half* k = compressed ? d_k_compressed : d_k_expanded;
    half* v = compressed ? d_v_compressed : d_v_expanded;
    half* scores = compressed ? d_scores_compressed : d_scores_expanded;
    half* out = compressed ? d_out_compressed : d_out_expanded;
    if (compressed) {
      hipLaunchKernelGGL((gather_kv<TILE_TOKENS, DLANES, true>),
                         dim3(gather_grid, kKvHeads), dim3(gather_threads), 0, stream,
                         d_blocks, d_k_cache, d_v_cache, k, v, topk, context);
    } else {
      hipLaunchKernelGGL((gather_kv<TILE_TOKENS, DLANES, false>),
                         dim3(gather_grid, kKvHeads), dim3(gather_threads), 0, stream,
                         d_expanded, d_k_cache, d_v_cache, k, v, topk, context);
    }
    rocblas_half alpha{}, beta{};
    *reinterpret_cast<uint16_t*>(&alpha) = 0x3c00;
    *reinterpret_cast<uint16_t*>(&beta) = 0;
    for (int kv = 0; kv < kKvHeads; ++kv) {
      ROCBLAS_CHECK(rocblas_hgemm(
          handle, rocblas_operation_transpose, rocblas_operation_none,
          topk, kGroup, kDim, reinterpret_cast<const rocblas_half*>(&alpha),
          reinterpret_cast<const rocblas_half*>(k + (size_t)kv * kDim * topk),
          kDim, reinterpret_cast<const rocblas_half*>(d_q + (size_t)kv * kDim * kGroup),
          kDim, reinterpret_cast<const rocblas_half*>(&beta),
          reinterpret_cast<rocblas_half*>(scores + (size_t)kv * kGroup * topk),
          topk));
    }
    hipLaunchKernelGGL(softmax_scores, dim3(kQueryHeads), dim3(256), 0, stream,
                       scores, topk);
    for (int kv = 0; kv < kKvHeads; ++kv) {
      ROCBLAS_CHECK(rocblas_hgemm(
          handle, rocblas_operation_none, rocblas_operation_none,
          kDim, kGroup, topk, reinterpret_cast<const rocblas_half*>(&alpha),
          reinterpret_cast<const rocblas_half*>(v + (size_t)kv * kDim * topk),
          kDim, reinterpret_cast<const rocblas_half*>(scores + (size_t)kv * kGroup * topk),
          topk, reinterpret_cast<const rocblas_half*>(&beta),
      reinterpret_cast<rocblas_half*>(out + (size_t)kv * kDim * kGroup), kDim));
    }
  };
  hipLaunchKernelGGL(expand_blocks, dim3((topk + 255) / 256), dim3(256), 0,
                     stream, d_blocks, d_expanded, topk);
  run_attention(false);
  run_attention(true);
  HIP_CHECK(hipStreamSynchronize(stream));
  const auto expanded = capture([&] {
    hipLaunchKernelGGL(expand_blocks, dim3((topk + 255) / 256), dim3(256), 0,
                       stream, d_blocks, d_expanded, topk);
    run_attention(false);
  }, stream);
  const auto compressed = capture([&] { run_attention(true); }, stream);

  HIP_CHECK(hipGraphLaunch(expanded.exec, stream));
  HIP_CHECK(hipGraphLaunch(compressed.exec, stream));
  HIP_CHECK(hipStreamSynchronize(stream));
  const size_t output_count = (size_t)kDim * kQueryHeads;
  std::vector<half> expected(output_count), actual(output_count);
  HIP_CHECK(hipMemcpy(expected.data(), d_out_expanded,
                      output_count * sizeof(half), hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(actual.data(), d_out_compressed,
                      output_count * sizeof(half), hipMemcpyDeviceToHost));
  float max_abs = 0.0f;
  double sum_squares = 0.0;
  for (size_t i = 0; i < output_count; ++i) {
    const float delta = std::abs(__half2float(expected[i]) - __half2float(actual[i]));
    max_abs = std::max(max_abs, delta);
    sum_squares += (double)delta * delta;
  }
  const auto [expanded_us, compressed_us] = measure_pair(
      expanded.exec, compressed.exec, stream, repeats, trials);
  std::printf("tile_tokens=%d dlanes=%d expanded=%.3f us compressed=%.3f us "
              "speedup=%.3fx max_abs=%.7g rms=%.7g\n",
              TILE_TOKENS, DLANES, expanded_us, compressed_us,
              expanded_us / compressed_us, max_abs,
              std::sqrt(sum_squares / output_count));
  HIP_CHECK(hipGraphExecDestroy(expanded.exec));
  HIP_CHECK(hipGraphDestroy(expanded.graph));
  HIP_CHECK(hipGraphExecDestroy(compressed.exec));
  HIP_CHECK(hipGraphDestroy(compressed.graph));
}

int main(int argc, char** argv) {
  const int context = argc > 1 ? std::atoi(argv[1]) : 131072;
  const int topk = argc > 2 ? std::atoi(argv[2]) : 8192;
  const int repeats = argc > 3 ? std::atoi(argv[3]) : 50;
  const int trials = argc > 4 ? std::atoi(argv[4]) : 7;
  if (context <= 0 || topk <= 0 || topk > context || topk % 16 != 0 ||
      context % kPageSize != 0 || context % kRatio != 0) {
    std::fprintf(stderr, "context must align to page size; topk must be a positive "
                         "multiple of 16 no larger than context\n");
    return 2;
  }
  HIP_CHECK(hipSetDevice(0));
  hipDeviceProp_t properties{};
  HIP_CHECK(hipGetDeviceProperties(&properties, 0));
  std::printf("device=%s arch=%s context=%d topk=%d q_heads=%d kv_heads=%d "
              "dim=%d repeats=%d trials=%d\n", properties.name,
              properties.gcnArchName, context, topk, kQueryHeads, kKvHeads,
              kDim, repeats, trials);

  const int block_count = topk / kRatio;
  std::mt19937 rng(240934);
  std::vector<int> candidates(context / kRatio);
  for (int i = 0; i < (int)candidates.size(); ++i) candidates[i] = i;
  std::shuffle(candidates.begin(), candidates.end(), rng);
  std::vector<int> host_blocks(candidates.begin(), candidates.begin() + block_count);
  std::normal_distribution<float> normal(0.0f, 0.5f);
  std::vector<half> host_q((size_t)kDim * kQueryHeads);
  std::vector<half> host_k((size_t)context * kKvHeads * kDim);
  std::vector<half> host_v(host_k.size());
  for (half& x : host_q) x = __float2half(normal(rng));
  for (half& x : host_k) x = __float2half(normal(rng));
  for (half& x : host_v) x = __float2half(normal(rng));

  int *d_blocks = nullptr, *d_expanded = nullptr;
  half *d_q = nullptr, *d_k_cache = nullptr, *d_v_cache = nullptr;
  half *d_k_expanded = nullptr, *d_v_expanded = nullptr;
  half *d_k_compressed = nullptr, *d_v_compressed = nullptr;
  half *d_scores_expanded = nullptr, *d_scores_compressed = nullptr;
  half *d_out_expanded = nullptr, *d_out_compressed = nullptr;
  const size_t cache_count = (size_t)context * kKvHeads * kDim;
  const size_t kv_gather_count = (size_t)kKvHeads * topk * kDim;
  const size_t score_count = (size_t)kKvHeads * kGroup * topk;
  const size_t output_count = (size_t)kDim * kQueryHeads;
  HIP_CHECK(hipMalloc(&d_blocks, (size_t)block_count * sizeof(int)));
  HIP_CHECK(hipMalloc(&d_expanded, (size_t)topk * sizeof(int)));
  HIP_CHECK(hipMalloc(&d_q, output_count * sizeof(half)));
  HIP_CHECK(hipMalloc(&d_k_cache, cache_count * sizeof(half)));
  HIP_CHECK(hipMalloc(&d_v_cache, cache_count * sizeof(half)));
  HIP_CHECK(hipMalloc(&d_k_expanded, kv_gather_count * sizeof(half)));
  HIP_CHECK(hipMalloc(&d_v_expanded, kv_gather_count * sizeof(half)));
  HIP_CHECK(hipMalloc(&d_k_compressed, kv_gather_count * sizeof(half)));
  HIP_CHECK(hipMalloc(&d_v_compressed, kv_gather_count * sizeof(half)));
  HIP_CHECK(hipMalloc(&d_scores_expanded, score_count * sizeof(half)));
  HIP_CHECK(hipMalloc(&d_scores_compressed, score_count * sizeof(half)));
  HIP_CHECK(hipMalloc(&d_out_expanded, output_count * sizeof(half)));
  HIP_CHECK(hipMalloc(&d_out_compressed, output_count * sizeof(half)));
  HIP_CHECK(hipMemcpy(d_blocks, host_blocks.data(),
                      (size_t)block_count * sizeof(int), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_q, host_q.data(), output_count * sizeof(half), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_k_cache, host_k.data(), cache_count * sizeof(half), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_v_cache, host_v.data(), cache_count * sizeof(half), hipMemcpyHostToDevice));

  hipStream_t stream;
  HIP_CHECK(hipStreamCreate(&stream));
  rocblas_handle handle;
  ROCBLAS_CHECK(rocblas_create_handle(&handle));
  ROCBLAS_CHECK(rocblas_set_stream(handle, stream));

  run_config<4, 64>(d_blocks, d_expanded, d_k_cache, d_v_cache, d_q,
                    d_k_expanded, d_v_expanded, d_k_compressed, d_v_compressed,
                    d_scores_expanded, d_scores_compressed, d_out_expanded,
                    d_out_compressed, context, topk, repeats, trials, handle, stream);
  run_config<8, 32>(d_blocks, d_expanded, d_k_cache, d_v_cache, d_q,
                    d_k_expanded, d_v_expanded, d_k_compressed, d_v_compressed,
                    d_scores_expanded, d_scores_compressed, d_out_expanded,
                    d_out_compressed, context, topk, repeats, trials, handle, stream);
  run_config<16, 16>(d_blocks, d_expanded, d_k_cache, d_v_cache, d_q,
                     d_k_expanded, d_v_expanded, d_k_compressed, d_v_compressed,
                     d_scores_expanded, d_scores_compressed, d_out_expanded,
                     d_out_compressed, context, topk, repeats, trials, handle, stream);

  ROCBLAS_CHECK(rocblas_destroy_handle(handle));
  HIP_CHECK(hipStreamDestroy(stream));
  HIP_CHECK(hipFree(d_blocks));
  HIP_CHECK(hipFree(d_expanded));
  HIP_CHECK(hipFree(d_q));
  HIP_CHECK(hipFree(d_k_cache));
  HIP_CHECK(hipFree(d_v_cache));
  HIP_CHECK(hipFree(d_k_expanded));
  HIP_CHECK(hipFree(d_v_expanded));
  HIP_CHECK(hipFree(d_k_compressed));
  HIP_CHECK(hipFree(d_v_compressed));
  HIP_CHECK(hipFree(d_scores_expanded));
  HIP_CHECK(hipFree(d_scores_compressed));
  HIP_CHECK(hipFree(d_out_expanded));
  HIP_CHECK(hipFree(d_out_compressed));
  return 0;
}
