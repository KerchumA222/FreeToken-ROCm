#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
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

template <int BLOCK>
__global__ void hc_gate_mix(const half* x, const half* gate, half* out,
                            int rows, int hc_dim, int hc_count) {
  const int row = blockIdx.x;
  const int tile = blockIdx.y;
  const int col0 = tile * BLOCK;
  for (int i = threadIdx.x; i < BLOCK; i += blockDim.x) {
    const int col = col0 + i;
    if (col < hc_dim) {
      float acc = 0.0f;
      for (int stream = 0; stream < hc_count; ++stream) {
        const int index = row * hc_dim * hc_count + stream * hc_dim + col;
        const float g = __half2float(gate[index]);
        const float xv = __half2float(x[index]);
        acc += (1.0f / (1.0f + expf(-g))) * xv;
      }
      out[row * hc_dim + col] = __float2half(acc / hc_count);
    }
  }
}

static float median(std::vector<float> values) {
  std::sort(values.begin(), values.end());
  return values[values.size() / 2];
}

template <int BLOCK>
static void run_config(const half* x, const half* gate, half* out, int rows,
                       int hc_dim, int hc_count, int warps, int repeats,
                       const std::vector<half>& expected) {
  const dim3 grid(rows, (hc_dim + BLOCK - 1) / BLOCK);
  const int threads = warps * 64;
  hc_gate_mix<BLOCK><<<grid, threads>>>(x, gate, out, rows, hc_dim, hc_count);
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(hipDeviceSynchronize());
  std::vector<half> actual(expected.size());
  HIP_CHECK(hipMemcpy(actual.data(), out, actual.size() * sizeof(half),
                      hipMemcpyDeviceToHost));
  size_t mismatch = 0;
  for (size_t i = 0; i < actual.size(); ++i)
    mismatch += __half_as_ushort(actual[i]) != __half_as_ushort(expected[i]);

  hipEvent_t start, stop;
  HIP_CHECK(hipEventCreate(&start));
  HIP_CHECK(hipEventCreate(&stop));
  std::vector<float> samples;
  for (int trial = 0; trial < 11; ++trial) {
    HIP_CHECK(hipEventRecord(start));
    for (int i = 0; i < repeats; ++i)
      hc_gate_mix<BLOCK><<<grid, threads>>>(x, gate, out, rows, hc_dim, hc_count);
    HIP_CHECK(hipEventRecord(stop));
    HIP_CHECK(hipEventSynchronize(stop));
    float ms = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&ms, start, stop));
    samples.push_back(ms * 1000.0f / repeats);
  }
  std::printf("  BLOCK=%d warps=%d threads=%d median=%.3f us exact_mismatches=%zu\n",
              BLOCK, warps, threads, median(samples), mismatch);
  HIP_CHECK(hipEventDestroy(start));
  HIP_CHECK(hipEventDestroy(stop));
}

int main(int argc, char** argv) {
  const int rows = argc > 1 ? std::atoi(argv[1]) : 1;
  const int repeats = argc > 2 ? std::atoi(argv[2]) : 500;
  constexpr int hc_dim = 2560;
  constexpr int hc_count = 4;
  HIP_CHECK(hipSetDevice(0));
  hipDeviceProp_t prop{};
  HIP_CHECK(hipGetDeviceProperties(&prop, 0));
  std::printf("device=%s rows=%d hidden=%d hc=%d repeats=%d\n",
              prop.name, rows, hc_dim, hc_count, repeats);

  std::mt19937 rng(301 + rows);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<half> hx((size_t)rows * hc_dim * hc_count);
  std::vector<half> hg(hx.size());
  std::vector<half> expected((size_t)rows * hc_dim);
  for (size_t i = 0; i < hx.size(); ++i) {
    hx[i] = __float2half(dist(rng));
    hg[i] = __float2half(dist(rng));
  }

  half *dx, *dg, *dout;
  HIP_CHECK(hipMalloc(&dx, hx.size() * sizeof(half)));
  HIP_CHECK(hipMalloc(&dg, hg.size() * sizeof(half)));
  HIP_CHECK(hipMalloc(&dout, expected.size() * sizeof(half)));
  HIP_CHECK(hipMemcpy(dx, hx.data(), hx.size() * sizeof(half), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dg, hg.data(), hg.size() * sizeof(half), hipMemcpyHostToDevice));
  hc_gate_mix<512><<<dim3(rows, (hc_dim + 511) / 512), 256>>>(
      dx, dg, dout, rows, hc_dim, hc_count);
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipMemcpy(expected.data(), dout, expected.size() * sizeof(half),
                      hipMemcpyDeviceToHost));
  run_config<32>(dx, dg, dout, rows, hc_dim, hc_count, 1, repeats, expected);
  run_config<64>(dx, dg, dout, rows, hc_dim, hc_count, 1, repeats, expected);
  run_config<64>(dx, dg, dout, rows, hc_dim, hc_count, 2, repeats, expected);
  run_config<128>(dx, dg, dout, rows, hc_dim, hc_count, 1, repeats, expected);
  run_config<128>(dx, dg, dout, rows, hc_dim, hc_count, 2, repeats, expected);
  run_config<256>(dx, dg, dout, rows, hc_dim, hc_count, 2, repeats, expected);
  run_config<256>(dx, dg, dout, rows, hc_dim, hc_count, 4, repeats, expected);
  run_config<512>(dx, dg, dout, rows, hc_dim, hc_count, 4, repeats, expected);
  HIP_CHECK(hipFree(dx));
  HIP_CHECK(hipFree(dg));
  HIP_CHECK(hipFree(dout));
  return 0;
}
