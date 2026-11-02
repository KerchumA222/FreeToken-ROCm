#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

__device__ __forceinline__ half silu_product(half gate_h, half up_h) {
  const float gate = __half2float(gate_h);
  const float up = __half2float(up_h);
  const float y = (gate / (1.0f + expf(-gate))) * up;
  return __float2half(y);
}

__global__ void silu_reference(const half* gu, half* tmp, int inter, int cols,
                               int64_t count) {
  const int64_t linear = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (linear >= count) return;
  const int i = linear / cols;
  const int c = linear % cols;
  const half* expert = gu + (int64_t)blockIdx.y * 2 * inter * cols;
  tmp[(int64_t)blockIdx.y * inter * cols + linear] =
      silu_product(expert[(int64_t)i * cols + c],
                   expert[(int64_t)(inter + i) * cols + c]);
}

__global__ void transpose_reference(const half* tmp, half* out, int inter,
                                    int cols, int experts) {
  const int64_t linear = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int64_t count = (int64_t)experts * inter * cols;
  if (linear >= count) return;
  const int expert = linear / ((int64_t)inter * cols);
  const int i = (linear / cols) % inter;
  const int c = linear % cols;
  out[((int64_t)expert * cols + c) * inter + i] = tmp[linear];
}

template <int BLOCK_C, int BLOCK_I, int THREADS = 256>
__global__ void silu_transpose_tiled(const half* gu, half* out, int inter,
                                     int cols) {
  __shared__ half tile[BLOCK_C][BLOCK_I + 1];
  const int expert = blockIdx.z;
  const int c0 = blockIdx.x * BLOCK_C;
  const int i0 = blockIdx.y * BLOCK_I;
  const int64_t count = (int64_t)BLOCK_C * BLOCK_I;
  const half* input = gu + (int64_t)expert * 2 * inter * cols;

  for (int item = threadIdx.x; item < count; item += THREADS) {
    const int i = item / BLOCK_C;
    const int c = item % BLOCK_C;
    const int global_i = i0 + i;
    const int global_c = c0 + c;
    half value = __float2half(0.0f);
    if (global_i < inter && global_c < cols) {
      value = silu_product(input[(int64_t)global_i * cols + global_c],
                           input[(int64_t)(inter + global_i) * cols + global_c]);
    }
    tile[c][i] = value;
  }
  __syncthreads();

  for (int item = threadIdx.x; item < count; item += THREADS) {
    const int c = item / BLOCK_I;
    const int i = item % BLOCK_I;
    const int global_c = c0 + c;
    const int global_i = i0 + i;
    if (global_c < cols && global_i < inter) {
      out[((int64_t)expert * cols + global_c) * inter + global_i] = tile[c][i];
    }
  }
}

template <int BLOCK_C, int BLOCK_I, bool OUTPUT_CONTIGUOUS, int THREADS = 256>
__global__ void silu_transpose_direct(const half* gu, half* out, int inter,
                                      int cols) {
  const int expert = blockIdx.z;
  const int c0 = blockIdx.x * BLOCK_C;
  const int i0 = blockIdx.y * BLOCK_I;
  const int64_t count = (int64_t)BLOCK_C * BLOCK_I;
  const half* input = gu + (int64_t)expert * 2 * inter * cols;
  for (int item = threadIdx.x; item < count; item += THREADS) {
    const int i = OUTPUT_CONTIGUOUS ? item % BLOCK_I : item / BLOCK_C;
    const int c = OUTPUT_CONTIGUOUS ? item / BLOCK_I : item % BLOCK_C;
    const int global_i = i0 + i;
    const int global_c = c0 + c;
    if (global_i < inter && global_c < cols) {
      const half result = silu_product(input[(int64_t)global_i * cols + global_c],
          input[(int64_t)(inter + global_i) * cols + global_c]);
      out[((int64_t)expert * cols + global_c) * inter + global_i] = result;
    }
  }
}

template <int BLOCK_C, int BLOCK_I, int THREADS>
static void launch_tile(const half* gu, half* out, int inter, int cols,
                        int experts, hipStream_t stream) {
  const dim3 grid((cols + BLOCK_C - 1) / BLOCK_C,
                  (inter + BLOCK_I - 1) / BLOCK_I, experts);
  hipLaunchKernelGGL((silu_transpose_tiled<BLOCK_C, BLOCK_I, THREADS>), grid,
                     dim3(THREADS), 0, stream, gu, out, inter, cols);
}

struct Tile { int c; int i; int threads; };

static void launch_tile(Tile tile, const half* gu, half* out, int inter,
                        int cols, int experts, hipStream_t stream) {
  if (tile.c == 16 && tile.i == 64 && tile.threads == 128) launch_tile<16, 64, 128>(gu, out, inter, cols, experts, stream);
  else if (tile.c == 16 && tile.i == 64 && tile.threads == 256) launch_tile<16, 64, 256>(gu, out, inter, cols, experts, stream);
  else if (tile.c == 16 && tile.i == 64 && tile.threads == 512) launch_tile<16, 64, 512>(gu, out, inter, cols, experts, stream);
  else if (tile.c == 32 && tile.i == 32 && tile.threads == 128) launch_tile<32, 32, 128>(gu, out, inter, cols, experts, stream);
  else if (tile.c == 32 && tile.i == 32 && tile.threads == 256) launch_tile<32, 32, 256>(gu, out, inter, cols, experts, stream);
  else if (tile.c == 32 && tile.i == 32 && tile.threads == 512) launch_tile<32, 32, 512>(gu, out, inter, cols, experts, stream);
  else if (tile.c == 32 && tile.i == 64 && tile.threads == 128) launch_tile<32, 64, 128>(gu, out, inter, cols, experts, stream);
  else if (tile.c == 32 && tile.i == 64 && tile.threads == 256) launch_tile<32, 64, 256>(gu, out, inter, cols, experts, stream);
  else if (tile.c == 32 && tile.i == 64 && tile.threads == 512) launch_tile<32, 64, 512>(gu, out, inter, cols, experts, stream);
  else if (tile.c == 64 && tile.i == 16 && tile.threads == 128) launch_tile<64, 16, 128>(gu, out, inter, cols, experts, stream);
  else if (tile.c == 64 && tile.i == 16 && tile.threads == 256) launch_tile<64, 16, 256>(gu, out, inter, cols, experts, stream);
  else if (tile.c == 64 && tile.i == 16 && tile.threads == 512) launch_tile<64, 16, 512>(gu, out, inter, cols, experts, stream);
  else if (tile.c == 64 && tile.i == 32 && tile.threads == 128) launch_tile<64, 32, 128>(gu, out, inter, cols, experts, stream);
  else if (tile.c == 64 && tile.i == 32 && tile.threads == 256) launch_tile<64, 32, 256>(gu, out, inter, cols, experts, stream);
  else if (tile.c == 64 && tile.i == 32 && tile.threads == 512) launch_tile<64, 32, 512>(gu, out, inter, cols, experts, stream);
  else if (tile.c == 64 && tile.i == 64 && tile.threads == 128) launch_tile<64, 64, 128>(gu, out, inter, cols, experts, stream);
  else if (tile.c == 64 && tile.i == 64 && tile.threads == 256) launch_tile<64, 64, 256>(gu, out, inter, cols, experts, stream);
  else if (tile.c == 64 && tile.i == 64 && tile.threads == 512) launch_tile<64, 64, 512>(gu, out, inter, cols, experts, stream);
}

template <int BLOCK_C, int BLOCK_I, bool OUTPUT_CONTIGUOUS, int THREADS>
static void launch_direct_order(const half* gu, half* out, int inter, int cols,
                                int experts, hipStream_t stream) {
  const dim3 grid((cols + BLOCK_C - 1) / BLOCK_C,
                  (inter + BLOCK_I - 1) / BLOCK_I, experts);
  hipLaunchKernelGGL((silu_transpose_direct<BLOCK_C, BLOCK_I, OUTPUT_CONTIGUOUS, THREADS>), grid,
                     dim3(THREADS), 0, stream, gu, out, inter, cols);
}

static void launch_direct(Tile tile, const half* gu, half* out, int inter,
                          int cols, int experts, hipStream_t stream,
                          bool output_contiguous) {
#define LAUNCH_DIRECT(BC, BI) do { \
  if (output_contiguous) launch_direct_order<BC, BI, true, 256>(gu, out, inter, cols, experts, stream); \
  else launch_direct_order<BC, BI, false, 256>(gu, out, inter, cols, experts, stream); \
} while (0)
  if (tile.c == 16 && tile.i == 64) LAUNCH_DIRECT(16, 64);
  else if (tile.c == 32 && tile.i == 32) LAUNCH_DIRECT(32, 32);
  else if (tile.c == 32 && tile.i == 64) LAUNCH_DIRECT(32, 64);
  else if (tile.c == 64 && tile.i == 16) LAUNCH_DIRECT(64, 16);
  else if (tile.c == 64 && tile.i == 32) LAUNCH_DIRECT(64, 32);
  else if (tile.c == 64 && tile.i == 64) LAUNCH_DIRECT(64, 64);
#undef LAUNCH_DIRECT
}

template <int THREADS>
static void launch_direct_64x16(const half* gu, half* out, int inter, int cols,
                                int experts, hipStream_t stream) {
  launch_direct_order<64, 16, true, THREADS>(gu, out, inter, cols, experts, stream);
}

static std::vector<float> time_graph(hipGraphExec_t graph, hipStream_t stream,
                                     int repeats, int trials,
                                     int kernels_per_graph) {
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
  const int inter = argc > 2 ? std::atoi(argv[2]) : 640;
  const int cols = argc > 3 ? std::atoi(argv[3]) : 512;
  const int repeats = argc > 4 ? std::atoi(argv[4]) : 50;
  const int trials = argc > 5 ? std::atoi(argv[5]) : 7;
  if (experts <= 0 || inter <= 0 || cols <= 0 || repeats <= 0 || trials <= 0) return 2;

  HIP_CHECK(hipSetDevice(0));
  hipDeviceProp_t props{};
  HIP_CHECK(hipGetDeviceProperties(&props, 0));
  hipStream_t stream;
  HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  std::mt19937 rng(37);
  std::uniform_real_distribution<float> values(-8.0f, 8.0f);
  const size_t input_items = (size_t)experts * 2 * inter * cols;
  const size_t output_items = (size_t)experts * inter * cols;
  std::vector<half> input_host(input_items);
  for (auto& value : input_host) value = __float2half(values(rng));

  half *gu = nullptr, *tmp = nullptr, *reference = nullptr, *out = nullptr;
  HIP_CHECK(hipMalloc(&gu, input_items * sizeof(half)));
  HIP_CHECK(hipMalloc(&tmp, output_items * sizeof(half)));
  HIP_CHECK(hipMalloc(&reference, output_items * sizeof(half)));
  HIP_CHECK(hipMalloc(&out, output_items * sizeof(half)));
  HIP_CHECK(hipMemcpy(gu, input_host.data(), input_items * sizeof(half), hipMemcpyHostToDevice));

  constexpr int graph_replays = 20;
  hipGraph_t ref_graph;
  hipGraphExec_t ref_graph_exec;
  HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
  for (int i = 0; i < graph_replays; ++i) {
    const int64_t count = (int64_t)inter * cols;
    silu_reference<<<dim3((count + 255) / 256, experts), 256, 0, stream>>>(gu, tmp, inter, cols, count);
    const int64_t total = (int64_t)experts * inter * cols;
    transpose_reference<<<(total + 255) / 256, 256, 0, stream>>>(tmp, reference, inter, cols, experts);
  }
  HIP_CHECK(hipStreamEndCapture(stream, &ref_graph));
  HIP_CHECK(hipGraphInstantiate(&ref_graph_exec, ref_graph, nullptr, nullptr, 0));

  const Tile tiles[] = {{16, 64, 128}, {16, 64, 256}, {16, 64, 512},
                        {32, 32, 128}, {32, 32, 256}, {32, 32, 512},
                        {32, 64, 128}, {32, 64, 256}, {32, 64, 512},
                        {64, 16, 128}, {64, 16, 256}, {64, 16, 512},
                        {64, 32, 128}, {64, 32, 256}, {64, 32, 512},
                        {64, 64, 128}, {64, 64, 256}, {64, 64, 512}};
  std::printf("GPU: %s (%s), SwiGLU [experts=%d, intermediate=%d, cols=%d]\n",
              props.name, props.gcnArchName, experts, inter, cols);
  for (const Tile tile : tiles) {
    hipGraph_t graph;
    hipGraphExec_t graph_exec;
    HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    for (int i = 0; i < graph_replays; ++i) {
      launch_tile(tile, gu, out, inter, cols, experts, stream);
    }
    HIP_CHECK(hipStreamEndCapture(stream, &graph));
    HIP_CHECK(hipGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
    HIP_CHECK(hipGraphLaunch(ref_graph_exec, stream));
    HIP_CHECK(hipGraphLaunch(graph_exec, stream));
    HIP_CHECK(hipStreamSynchronize(stream));
    std::vector<half> ref_host(output_items), out_host(output_items);
    HIP_CHECK(hipMemcpy(ref_host.data(), reference, output_items * sizeof(half), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(out_host.data(), out, output_items * sizeof(half), hipMemcpyDeviceToHost));
    size_t mismatches = 0;
    for (size_t i = 0; i < output_items; ++i) mismatches += ref_host[i] != out_host[i];
    if (mismatches) {
      std::fprintf(stderr, "correctness failed for BC=%d BI=%d: %zu/%zu mismatches\n",
                   tile.c, tile.i, mismatches, output_items);
      return 1;
    }
    const auto samples = time_graph(graph_exec, stream, repeats, trials, graph_replays);
    const auto ref_samples = time_graph(ref_graph_exec, stream, repeats, trials, graph_replays);
    std::printf("BC=%d BI=%d threads=%d fused_us=%.3f two_pass_us=%.3f speedup=%.3fx mismatches=0\n",
                tile.c, tile.i, tile.threads, samples[samples.size() / 2], ref_samples[ref_samples.size() / 2],
                ref_samples[ref_samples.size() / 2] / samples[samples.size() / 2]);
    HIP_CHECK(hipGraphExecDestroy(graph_exec));
    HIP_CHECK(hipGraphDestroy(graph));

    if (tile.threads == 256) {
    HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    for (int i = 0; i < graph_replays; ++i) launch_direct(tile, gu, out, inter, cols, experts, stream, false);
    HIP_CHECK(hipStreamEndCapture(stream, &graph));
    HIP_CHECK(hipGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
    HIP_CHECK(hipGraphLaunch(graph_exec, stream));
    HIP_CHECK(hipStreamSynchronize(stream));
    HIP_CHECK(hipMemcpy(out_host.data(), out, output_items * sizeof(half), hipMemcpyDeviceToHost));
    size_t direct_mismatches = 0;
    for (size_t i = 0; i < output_items; ++i) direct_mismatches += ref_host[i] != out_host[i];
    if (direct_mismatches) {
      std::fprintf(stderr, "direct correctness failed for BC=%d BI=%d: %zu/%zu mismatches\n",
                   tile.c, tile.i, direct_mismatches, output_items);
      return 1;
    }
    const auto direct_samples = time_graph(graph_exec, stream, repeats, trials, graph_replays);
    std::printf("BC=%d BI=%d direct_us=%.3f direct_mismatches=0\n",
                tile.c, tile.i, direct_samples[direct_samples.size() / 2]);
    HIP_CHECK(hipGraphExecDestroy(graph_exec));
    HIP_CHECK(hipGraphDestroy(graph));

    HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    for (int i = 0; i < graph_replays; ++i) launch_direct(tile, gu, out, inter, cols, experts, stream, true);
    HIP_CHECK(hipStreamEndCapture(stream, &graph));
    HIP_CHECK(hipGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
    HIP_CHECK(hipGraphLaunch(graph_exec, stream));
    HIP_CHECK(hipStreamSynchronize(stream));
    HIP_CHECK(hipMemcpy(out_host.data(), out, output_items * sizeof(half), hipMemcpyDeviceToHost));
    size_t contiguous_mismatches = 0;
    for (size_t i = 0; i < output_items; ++i) contiguous_mismatches += ref_host[i] != out_host[i];
    if (contiguous_mismatches) {
      std::fprintf(stderr, "output-contiguous correctness failed for BC=%d BI=%d: %zu/%zu mismatches\n",
                   tile.c, tile.i, contiguous_mismatches, output_items);
      return 1;
    }
    const auto contiguous_samples = time_graph(graph_exec, stream, repeats, trials, graph_replays);
    std::printf("BC=%d BI=%d direct_output_contiguous_us=%.3f mismatches=0\n",
                tile.c, tile.i, contiguous_samples[contiguous_samples.size() / 2]);
    HIP_CHECK(hipGraphExecDestroy(graph_exec));
    HIP_CHECK(hipGraphDestroy(graph));

    if (tile.c == 64 && tile.i == 16) {
      for (const int threads : {128, 512}) {
        HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
        for (int i = 0; i < graph_replays; ++i) {
          if (threads == 128) launch_direct_64x16<128>(gu, out, inter, cols, experts, stream);
          else launch_direct_64x16<512>(gu, out, inter, cols, experts, stream);
        }
        HIP_CHECK(hipStreamEndCapture(stream, &graph));
        HIP_CHECK(hipGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
        HIP_CHECK(hipGraphLaunch(graph_exec, stream));
        HIP_CHECK(hipStreamSynchronize(stream));
        HIP_CHECK(hipMemcpy(out_host.data(), out, output_items * sizeof(half), hipMemcpyDeviceToHost));
        size_t thread_mismatches = 0;
        for (size_t i = 0; i < output_items; ++i) thread_mismatches += ref_host[i] != out_host[i];
        if (thread_mismatches) {
          std::fprintf(stderr, "output tile thread correctness failed for %d threads: %zu/%zu mismatches\n",
                       threads, thread_mismatches, output_items);
          return 1;
        }
        const auto thread_samples = time_graph(graph_exec, stream, repeats, trials, graph_replays);
        std::printf("output-contiguous BC=64 BI=16 threads=%d time_us=%.3f mismatches=0\n",
                    threads, thread_samples[thread_samples.size() / 2]);
        HIP_CHECK(hipGraphExecDestroy(graph_exec));
        HIP_CHECK(hipGraphDestroy(graph));
      }
    }
    }
  }
  HIP_CHECK(hipGraphExecDestroy(ref_graph_exec));
  HIP_CHECK(hipGraphDestroy(ref_graph));
  HIP_CHECK(hipFree(gu));
  HIP_CHECK(hipFree(tmp));
  HIP_CHECK(hipFree(reference));
  HIP_CHECK(hipFree(out));
  HIP_CHECK(hipStreamDestroy(stream));
  return 0;
}
