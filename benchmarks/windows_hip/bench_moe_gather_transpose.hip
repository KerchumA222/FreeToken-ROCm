#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using half = __half;

#define HIP_CHECK(call)                                                        \
  do {                                                                         \
    const hipError_t status = (call);                                          \
    if (status != hipSuccess) {                                                \
      std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__,               \
                   hipGetErrorString(status));                                 \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

__global__ void gather_reference(const half* x, const int* idx, half* tmp,
                                 int h, int cols, int rows, int64_t count) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const int expert = i / ((int64_t)cols * h);
  const int c = (i / h) % cols;
  const int hh = i % h;
  const int row = idx[expert * cols + c];
  tmp[i] = row < rows ? x[(int64_t)row * h + hh] : __float2half(0.0f);
}

__global__ void transpose_reference(const half* tmp, half* out,
                                    int h, int cols, int experts) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int64_t count = (int64_t)experts * h * cols;
  if (i >= count) return;
  const int expert = i / ((int64_t)h * cols);
  const int hh = (i / cols) % h;
  const int c = i % cols;
  out[i] = tmp[((int64_t)expert * cols + c) * h + hh];
}

template <int BLOCK_C, int BLOCK_H, int THREADS = 256>
__global__ void gather_transpose_tiled(const half* x, const int* idx, half* out,
                                       int h, int cols, int rows) {
  __shared__ half tile[BLOCK_H][BLOCK_C + 1];
  const int expert = blockIdx.z;
  const int c0 = blockIdx.x * BLOCK_C;
  const int h0 = blockIdx.y * BLOCK_H;
  const int64_t tile_items = (int64_t)BLOCK_C * BLOCK_H;

  for (int item = threadIdx.x; item < tile_items; item += THREADS) {
    const int lc = item / BLOCK_H;
    const int lh = item % BLOCK_H;
    const int c = c0 + lc;
    const int hh = h0 + lh;
    half value = __float2half(0.0f);
    if (c < cols && hh < h) {
      const int row = idx[expert * cols + c];
      if (row < rows) value = x[(int64_t)row * h + hh];
    }
    tile[lh][lc] = value;
  }
  __syncthreads();

  for (int item = threadIdx.x; item < tile_items; item += THREADS) {
    const int hh = h0 + item / BLOCK_C;
    const int c = c0 + item % BLOCK_C;
    if (hh < h && c < cols) {
      out[((int64_t)expert * h + hh) * cols + c] = tile[item / BLOCK_C][item % BLOCK_C];
    }
  }
}

template <int BLOCK_C, int BLOCK_H>
static void launch_candidate(const half* x, const int* idx, half* out,
                             int h, int cols, int rows, int experts,
                             hipStream_t stream) {
  const dim3 grid((cols + BLOCK_C - 1) / BLOCK_C,
                  (h + BLOCK_H - 1) / BLOCK_H, experts);
  hipLaunchKernelGGL((gather_transpose_tiled<BLOCK_C, BLOCK_H>), grid,
                     dim3(256), 0, stream, x, idx, out, h, cols, rows);
}

struct Tile { int c; int h; };

static void launch_tile(Tile tile, const half* x, const int* idx, half* out,
                        int h, int cols, int rows, int experts, hipStream_t stream) {
  if (tile.c == 8 && tile.h == 32) launch_candidate<8, 32>(x, idx, out, h, cols, rows, experts, stream);
  else if (tile.c == 16 && tile.h == 16) launch_candidate<16, 16>(x, idx, out, h, cols, rows, experts, stream);
  else if (tile.c == 16 && tile.h == 32) launch_candidate<16, 32>(x, idx, out, h, cols, rows, experts, stream);
  else if (tile.c == 16 && tile.h == 64) launch_candidate<16, 64>(x, idx, out, h, cols, rows, experts, stream);
  else if (tile.c == 32 && tile.h == 8) launch_candidate<32, 8>(x, idx, out, h, cols, rows, experts, stream);
  else if (tile.c == 32 && tile.h == 16) launch_candidate<32, 16>(x, idx, out, h, cols, rows, experts, stream);
  else if (tile.c == 32 && tile.h == 32) launch_candidate<32, 32>(x, idx, out, h, cols, rows, experts, stream);
  else if (tile.c == 32 && tile.h == 64) launch_candidate<32, 64>(x, idx, out, h, cols, rows, experts, stream);
  else if (tile.c == 64 && tile.h == 8) launch_candidate<64, 8>(x, idx, out, h, cols, rows, experts, stream);
  else if (tile.c == 64 && tile.h == 16) launch_candidate<64, 16>(x, idx, out, h, cols, rows, experts, stream);
  else if (tile.c == 64 && tile.h == 32) launch_candidate<64, 32>(x, idx, out, h, cols, rows, experts, stream);
  else if (tile.c == 64 && tile.h == 64) launch_candidate<64, 64>(x, idx, out, h, cols, rows, experts, stream);
}

static std::vector<float> time_graph(hipGraphExec_t graph, hipStream_t stream,
                                     int repeats, int trials, int kernels_per_graph) {
  hipEvent_t start, stop;
  HIP_CHECK(hipEventCreate(&start));
  HIP_CHECK(hipEventCreate(&stop));
  std::vector<float> samples;
  for (int trial = 0; trial < trials; ++trial) {
    HIP_CHECK(hipEventRecord(start, stream));
    for (int i = 0; i < repeats; ++i) HIP_CHECK(hipGraphLaunch(graph, stream));
    HIP_CHECK(hipEventRecord(stop, stream));
    HIP_CHECK(hipEventSynchronize(stop));
    float ms = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&ms, start, stop));
    samples.push_back(ms * 1000.0f / repeats / kernels_per_graph);
  }
  HIP_CHECK(hipEventDestroy(start));
  HIP_CHECK(hipEventDestroy(stop));
  std::sort(samples.begin(), samples.end());
  return samples;
}

int main(int argc, char** argv) {
  const int experts = argc > 1 ? std::atoi(argv[1]) : 8;
  const int h = argc > 2 ? std::atoi(argv[2]) : 2560;
  const int cols = argc > 3 ? std::atoi(argv[3]) : 512;
  const int repeats = argc > 4 ? std::atoi(argv[4]) : 50;
  const int trials = argc > 5 ? std::atoi(argv[5]) : 7;
  const int rows = std::max(cols * 4, 2048);
  if (experts <= 0 || h <= 0 || cols <= 0 || repeats <= 0 || trials <= 0) return 2;

  HIP_CHECK(hipSetDevice(0));
  hipDeviceProp_t props{};
  HIP_CHECK(hipGetDeviceProperties(&props, 0));
  hipStream_t stream;
  HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  std::mt19937 rng(13);
  std::uniform_int_distribution<int> row_dist(0, rows - 1);
  std::uniform_real_distribution<float> value_dist(-1.0f, 1.0f);
  std::vector<half> x_host((size_t)rows * h);
  std::vector<int> idx_host((size_t)experts * cols);
  for (auto& value : x_host) value = __float2half(value_dist(rng));
  for (auto& value : idx_host) value = row_dist(rng);

  half *x = nullptr, *tmp = nullptr, *reference = nullptr, *out = nullptr;
  int* idx = nullptr;
  const size_t output_items = (size_t)experts * h * cols;
  HIP_CHECK(hipMalloc(&x, x_host.size() * sizeof(half)));
  HIP_CHECK(hipMalloc(&idx, idx_host.size() * sizeof(int)));
  HIP_CHECK(hipMalloc(&tmp, output_items * sizeof(half)));
  HIP_CHECK(hipMalloc(&reference, output_items * sizeof(half)));
  HIP_CHECK(hipMalloc(&out, output_items * sizeof(half)));
  HIP_CHECK(hipMemcpy(x, x_host.data(), x_host.size() * sizeof(half), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(idx, idx_host.data(), idx_host.size() * sizeof(int), hipMemcpyHostToDevice));

  constexpr int graph_replays = 20;
  hipGraph_t ref_graph;
  hipGraphExec_t ref_graph_exec;
  HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
  for (int i = 0; i < graph_replays; ++i) {
    const int64_t total = (int64_t)experts * cols * h;
    gather_reference<<<(total + 255) / 256, 256, 0, stream>>>(
        x, idx, tmp, h, cols, rows, total);
    transpose_reference<<<(total + 255) / 256, 256, 0, stream>>>(tmp, reference, h, cols, experts);
  }
  HIP_CHECK(hipStreamEndCapture(stream, &ref_graph));
  HIP_CHECK(hipGraphInstantiate(&ref_graph_exec, ref_graph, nullptr, nullptr, 0));

  const Tile tiles[] = {{8, 32}, {16, 16}, {16, 32}, {16, 64},
                        {32, 8}, {32, 16}, {32, 32}, {32, 64},
                        {64, 8}, {64, 16}, {64, 32}, {64, 64}};
  std::printf("GPU: %s (%s), gather [experts=%d, rows=%d, hidden=%d, cols=%d]\n",
              props.name, props.gcnArchName, experts, rows, h, cols);
  for (const Tile tile : tiles) {
    hipGraph_t graph;
    hipGraphExec_t graph_exec;
    HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    for (int i = 0; i < graph_replays; ++i) {
      launch_tile(tile, x, idx, out, h, cols, rows, experts, stream);
    }
    HIP_CHECK(hipStreamEndCapture(stream, &graph));
    HIP_CHECK(hipGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
    HIP_CHECK(hipGraphLaunch(ref_graph_exec, stream));
    HIP_CHECK(hipGraphLaunch(graph_exec, stream));
    HIP_CHECK(hipStreamSynchronize(stream));
    std::vector<half> ref_host(output_items), out_host(output_items);
    HIP_CHECK(hipMemcpy(ref_host.data(), reference, output_items * sizeof(half), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(out_host.data(), out, output_items * sizeof(half), hipMemcpyDeviceToHost));
    int mismatches = 0;
    for (size_t i = 0; i < output_items; ++i) {
      mismatches += std::memcmp(&ref_host[i], &out_host[i], sizeof(half)) != 0;
    }
    if (mismatches) {
      std::fprintf(stderr, "correctness failed for BC=%d BH=%d: %d/%zu mismatches\n",
                   tile.c, tile.h, mismatches, output_items);
      return 1;
    }
    const auto samples = time_graph(graph_exec, stream, repeats, trials, graph_replays);
    const auto ref_samples = time_graph(ref_graph_exec, stream, repeats, trials, graph_replays);
    std::printf("BC=%d BH=%d fused_us=%.3f two_pass_us=%.3f speedup=%.3fx mismatches=0\n",
                tile.c, tile.h, samples[samples.size() / 2],
                ref_samples[ref_samples.size() / 2],
                ref_samples[ref_samples.size() / 2] / samples[samples.size() / 2]);
    HIP_CHECK(hipGraphExecDestroy(graph_exec));
    HIP_CHECK(hipGraphDestroy(graph));
  }

  HIP_CHECK(hipGraphExecDestroy(ref_graph_exec));
  HIP_CHECK(hipGraphDestroy(ref_graph));
  HIP_CHECK(hipFree(x));
  HIP_CHECK(hipFree(idx));
  HIP_CHECK(hipFree(tmp));
  HIP_CHECK(hipFree(reference));
  HIP_CHECK(hipFree(out));
  HIP_CHECK(hipStreamDestroy(stream));
  return 0;
}
