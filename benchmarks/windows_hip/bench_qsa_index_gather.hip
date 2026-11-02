#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <utility>
#include <vector>

#define HIP_CHECK(call) do {                                                   \
  const hipError_t status = (call);                                            \
  if (status != hipSuccess) {                                                  \
    std::fprintf(stderr, "%s failed: %s\n", #call, hipGetErrorString(status)); \
    std::exit(1);                                                               \
  }                                                                             \
} while (0)

__global__ void expand_blocks(const int* blocks, int* tokens, int topk,
                              int ratio) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < topk) tokens[i] = blocks[i / ratio] * ratio + i % ratio;
}

__global__ void fill_cache(half* cache, size_t elements, unsigned int seed) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < elements) {
    unsigned int x = (unsigned int)i ^ seed;
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    cache[i] = __float2half((float)(x & 0xffffU) / 32768.0f - 1.0f);
  }
}

template <bool COMPRESSED, int TILE_TOKENS, int DLANES>
__global__ void gather_kv(const int* indices, const half* keys, const half* values,
                          half* output, int topk, int ratio, int page_size,
                          int context, int dim) {
  __shared__ int logical_tokens[TILE_TOKENS];
  const int token_lane = threadIdx.x / DLANES;
  const int dim_lane = threadIdx.x % DLANES;
  const int token_slot = blockIdx.x * TILE_TOKENS + token_lane;
  if (dim_lane == 0) {
    int token = 0;
    if (token_slot < topk) {
      if constexpr (COMPRESSED) {
        const int block = indices[token_slot / ratio];
        token = block * ratio + token_slot % ratio;
      } else {
        token = indices[token_slot];
      }
    }
    logical_tokens[token_lane] = token;
  }
  __syncthreads();
  const int token = logical_tokens[token_lane];
  if (token_slot < topk) {
    const int page = token / page_size;
    const int offset = token % page_size;
    for (int d = dim_lane; d < dim; d += DLANES) {
      const size_t cache_offset = (size_t)(page * page_size + offset) * dim + d;
      const half k = keys[cache_offset];
      const half v = values[cache_offset];
      output[(size_t)token_slot * dim + d] = __hadd(k, v);
    }
  }
}

struct CapturedGraph {
  hipGraph_t graph{};
  hipGraphExec_t exec{};
};

template <typename Fn>
static CapturedGraph capture(Fn fn, hipStream_t stream) {
  CapturedGraph result;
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

static float measure_graph(hipGraphExec_t graph, hipEvent_t start,
                           hipEvent_t stop, hipStream_t stream, int repeats) {
  HIP_CHECK(hipEventRecord(start, stream));
  for (int i = 0; i < repeats; ++i) HIP_CHECK(hipGraphLaunch(graph, stream));
  HIP_CHECK(hipEventRecord(stop, stream));
  HIP_CHECK(hipEventSynchronize(stop));
  float ms = 0.0f;
  HIP_CHECK(hipEventElapsedTime(&ms, start, stop));
  return ms * 1000.0f / repeats;
}

static std::pair<float, float> time_pair(hipGraphExec_t expanded,
                                         hipGraphExec_t compressed,
                                         hipStream_t stream, int repeats,
                                         int trials) {
  hipEvent_t start, stop;
  HIP_CHECK(hipEventCreate(&start));
  HIP_CHECK(hipEventCreate(&stop));
  std::vector<float> expanded_samples, compressed_samples;
  for (int i = 0; i < 5; ++i) {
    HIP_CHECK(hipGraphLaunch(expanded, stream));
    HIP_CHECK(hipGraphLaunch(compressed, stream));
  }
  HIP_CHECK(hipStreamSynchronize(stream));
  for (int trial = 0; trial < trials; ++trial) {
    if ((trial & 1) == 0) {
      expanded_samples.push_back(
          measure_graph(expanded, start, stop, stream, repeats));
      compressed_samples.push_back(
          measure_graph(compressed, start, stop, stream, repeats));
    } else {
      compressed_samples.push_back(
          measure_graph(compressed, start, stop, stream, repeats));
      expanded_samples.push_back(
          measure_graph(expanded, start, stop, stream, repeats));
    }
  }
  HIP_CHECK(hipEventDestroy(start));
  HIP_CHECK(hipEventDestroy(stop));
  return {median(expanded_samples), median(compressed_samples)};
}

template <int TILE_TOKENS, int DLANES>
static void run_config(const int* d_blocks, int* d_expanded,
                       const half* d_keys, const half* d_values,
                       half* d_compressed_out, half* d_expanded_out,
                       const std::vector<int>& host_expanded, int topk,
                       int ratio, int page_size, int context, int dim,
                       int repeats, int trials, hipStream_t stream) {
  const int gather_blocks = (topk + TILE_TOKENS - 1) / TILE_TOKENS;
  const auto expanded_graph = capture([&] {
    expand_blocks<<<(topk + 255) / 256, 256, 0, stream>>>(
        d_blocks, d_expanded, topk, ratio);
    gather_kv<false, TILE_TOKENS, DLANES><<<gather_blocks, TILE_TOKENS * DLANES, 0, stream>>>(
        d_expanded, d_keys, d_values, d_expanded_out, topk, ratio,
        page_size, context, dim);
  }, stream);
  const auto compressed_graph = capture([&] {
    gather_kv<true, TILE_TOKENS, DLANES><<<gather_blocks, TILE_TOKENS * DLANES, 0, stream>>>(
        d_blocks, d_keys, d_values, d_compressed_out, topk, ratio,
        page_size, context, dim);
  }, stream);
  HIP_CHECK(hipGraphLaunch(expanded_graph.exec, stream));
  HIP_CHECK(hipGraphLaunch(compressed_graph.exec, stream));
  HIP_CHECK(hipStreamSynchronize(stream));

  const size_t output_elems = (size_t)topk * dim;
  std::vector<half> expanded_out(output_elems), compressed_out(output_elems);
  std::vector<int> actual_expanded(topk);
  HIP_CHECK(hipMemcpy(expanded_out.data(), d_expanded_out,
                      output_elems * sizeof(half), hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(compressed_out.data(), d_compressed_out,
                      output_elems * sizeof(half), hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(actual_expanded.data(), d_expanded,
                      (size_t)topk * sizeof(int), hipMemcpyDeviceToHost));
  size_t output_mismatches = 0, index_mismatches = 0;
  for (size_t i = 0; i < output_elems; ++i)
    output_mismatches += __half_as_ushort(expanded_out[i]) !=
                         __half_as_ushort(compressed_out[i]);
  for (int i = 0; i < topk; ++i)
    index_mismatches += actual_expanded[i] != host_expanded[i];

  const auto [expanded_us, compressed_us] = time_pair(
      expanded_graph.exec, compressed_graph.exec, stream, repeats, trials);
  std::printf("tile_tokens=%d dlanes=%d expanded=%.3f us compressed=%.3f us "
              "speedup=%.3fx output_mismatches=%zu index_mismatches=%zu\n",
              TILE_TOKENS, DLANES, expanded_us, compressed_us,
              expanded_us / compressed_us, output_mismatches, index_mismatches);
  HIP_CHECK(hipGraphExecDestroy(expanded_graph.exec));
  HIP_CHECK(hipGraphDestroy(expanded_graph.graph));
  HIP_CHECK(hipGraphExecDestroy(compressed_graph.exec));
  HIP_CHECK(hipGraphDestroy(compressed_graph.graph));
}

int main(int argc, char** argv) {
  const int context = argc > 1 ? std::atoi(argv[1]) : 131072;
  const int topk = argc > 2 ? std::atoi(argv[2]) : 8192;
  const int repeats = argc > 3 ? std::atoi(argv[3]) : 200;
  const int trials = argc > 4 ? std::atoi(argv[4]) : 9;
  constexpr int ratio = 4;
  constexpr int page_size = 64;
  constexpr int dim = 256;
  if (context <= 0 || topk <= 0 || topk > context || topk % ratio != 0 ||
      context % page_size != 0 || context % ratio != 0) {
    std::fprintf(stderr, "context/topk must be positive; topk divisible by %d, "
                         "context divisible by %d and %d\n", ratio, page_size, ratio);
    return 2;
  }
  HIP_CHECK(hipSetDevice(0));
  hipDeviceProp_t prop{};
  HIP_CHECK(hipGetDeviceProperties(&prop, 0));
  std::printf("device=%s arch=%s context=%d topk=%d ratio=%d dim=%d "
              "repeats=%d trials=%d\n", prop.name, prop.gcnArchName,
              context, topk, ratio, dim, repeats, trials);

  const int blocks_count = topk / ratio;
  const int pages = context / page_size;
  std::mt19937 rng(1179929430);
  std::vector<int> candidates(context / ratio);
  for (int i = 0; i < (int)candidates.size(); ++i) candidates[i] = i;
  std::shuffle(candidates.begin(), candidates.end(), rng);
  std::vector<int> host_blocks(candidates.begin(), candidates.begin() + blocks_count);
  std::vector<int> host_expanded(topk);
  for (int i = 0; i < topk; ++i)
    host_expanded[i] = host_blocks[i / ratio] * ratio + i % ratio;

  int *d_blocks = nullptr, *d_expanded = nullptr;
  half *d_keys = nullptr, *d_values = nullptr, *d_compressed_out = nullptr,
       *d_expanded_out = nullptr;
  const size_t cache_elems = (size_t)context * dim;
  const size_t output_elems = (size_t)topk * dim;
  HIP_CHECK(hipMalloc(&d_blocks, (size_t)blocks_count * sizeof(int)));
  HIP_CHECK(hipMalloc(&d_expanded, (size_t)topk * sizeof(int)));
  HIP_CHECK(hipMalloc(&d_keys, cache_elems * sizeof(half)));
  HIP_CHECK(hipMalloc(&d_values, cache_elems * sizeof(half)));
  HIP_CHECK(hipMalloc(&d_compressed_out, output_elems * sizeof(half)));
  HIP_CHECK(hipMalloc(&d_expanded_out, output_elems * sizeof(half)));
  HIP_CHECK(hipMemcpy(d_blocks, host_blocks.data(), (size_t)blocks_count * sizeof(int),
                      hipMemcpyHostToDevice));
  hipStream_t stream;
  HIP_CHECK(hipStreamCreate(&stream));
  const int fill_blocks = (int)((cache_elems + 255) / 256);
  fill_cache<<<fill_blocks, 256, 0, stream>>>(d_keys, cache_elems, 0x3a91U);
  fill_cache<<<fill_blocks, 256, 0, stream>>>(d_values, cache_elems, 0xc472U);
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(hipStreamSynchronize(stream));
  run_config<4, 64>(d_blocks, d_expanded, d_keys, d_values,
                    d_compressed_out, d_expanded_out, host_expanded, topk,
                    ratio, page_size, context, dim, repeats, trials, stream);
  run_config<8, 32>(d_blocks, d_expanded, d_keys, d_values,
                    d_compressed_out, d_expanded_out, host_expanded, topk,
                    ratio, page_size, context, dim, repeats, trials, stream);
  run_config<16, 16>(d_blocks, d_expanded, d_keys, d_values,
                     d_compressed_out, d_expanded_out, host_expanded, topk,
                     ratio, page_size, context, dim, repeats, trials, stream);
  HIP_CHECK(hipStreamDestroy(stream));
  HIP_CHECK(hipFree(d_blocks));
  HIP_CHECK(hipFree(d_expanded));
  HIP_CHECK(hipFree(d_keys));
  HIP_CHECK(hipFree(d_values));
  HIP_CHECK(hipFree(d_compressed_out));
  HIP_CHECK(hipFree(d_expanded_out));
  return 0;
}
