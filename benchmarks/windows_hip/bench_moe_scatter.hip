#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

#define HIP_CHECK(call) do { \
  hipError_t status = (call); \
  if (status != hipSuccess) { \
    std::fprintf(stderr, "%s failed: %s\n", #call, hipGetErrorString(status)); \
    std::exit(1); \
  } \
} while (0)

__global__ void scatter_kernel(const float* y, const int* tok, const float* w,
                               float* out, int hidden, int cols, int block_c,
                               int block_h) {
  const int expert = blockIdx.x;
  const int c0 = blockIdx.y * block_c;
  const int h0 = blockIdx.z * block_h;
  const int tid = threadIdx.x;
  const int nthreads = blockDim.x;
  const int tile = block_c * block_h;
  for (int i = tid; i < tile; i += nthreads) {
    const int c = c0 + i % block_c;
    const int h = h0 + i / block_c;
    if (c < cols && h < hidden) {
      const int route = expert * cols + c;
      const float weight = w[route];
      atomicAdd(out + (size_t)tok[route] * hidden + h,
                y[(size_t)(expert * hidden + h) * cols + c] * weight);
    }
  }
}

static float median_ms(const std::vector<float>& v) {
  std::vector<float> x = v;
  std::sort(x.begin(), x.end());
  return x[x.size() / 2];
}

int main(int argc, char** argv) {
  const int experts = argc > 1 ? std::atoi(argv[1]) : 8;
  const int hidden = argc > 2 ? std::atoi(argv[2]) : 2560;
  const int cols = argc > 3 ? std::atoi(argv[3]) : 128;
  const int tokens = argc > 4 ? std::atoi(argv[4]) : 2048;
  const int repeats = argc > 5 ? std::atoi(argv[5]) : 200;
  HIP_CHECK(hipSetDevice(0));
  hipDeviceProp_t prop{};
  HIP_CHECK(hipGetDeviceProperties(&prop, 0));
  std::printf("device=%s experts=%d hidden=%d cols=%d tokens=%d\n",
              prop.name, experts, hidden, cols, tokens);

  std::mt19937 rng(42);
  std::uniform_real_distribution<float> value(-1.0f, 1.0f);
  std::uniform_int_distribution<int> route(0, tokens - 1);
  const size_t y_count = (size_t)experts * hidden * cols;
  const size_t out_count = (size_t)tokens * hidden;
  std::vector<float> hy(y_count), hw((size_t)experts * cols);
  std::vector<int> ht((size_t)experts * cols);
  for (auto& x : hy) x = value(rng);
  for (auto& x : hw) x = 1.0f / experts;
  for (auto& x : ht) x = route(rng);

  float *dy, *dw, *dref, *dtest;
  int* dt;
  HIP_CHECK(hipMalloc(&dy, y_count * sizeof(float)));
  HIP_CHECK(hipMalloc(&dw, hw.size() * sizeof(float)));
  HIP_CHECK(hipMalloc(&dt, ht.size() * sizeof(int)));
  HIP_CHECK(hipMalloc(&dref, out_count * sizeof(float)));
  HIP_CHECK(hipMalloc(&dtest, out_count * sizeof(float)));
  HIP_CHECK(hipMemcpy(dy, hy.data(), y_count * sizeof(float), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dw, hw.data(), hw.size() * sizeof(float), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dt, ht.data(), ht.size() * sizeof(int), hipMemcpyHostToDevice));

  hipEvent_t start, stop;
  HIP_CHECK(hipEventCreate(&start));
  HIP_CHECK(hipEventCreate(&stop));
  const int candidates[][3] = {{64, 64, 256}, {16, 256, 256}, {32, 256, 256},
                               {16, 256, 512}, {32, 256, 512}, {32, 64, 256},
                               {32, 128, 256}, {64, 128, 256}, {128, 128, 256},
                               {64, 256, 256}, {128, 256, 256},
                               {32, 128, 512}, {64, 128, 512}, {64, 256, 512}};
  std::vector<float> reference(out_count), output(out_count);
  for (const auto& cfg : candidates) {
    const int bc = cfg[0], bh = cfg[1], threads = cfg[2];
    const dim3 grid(experts, (cols + bc - 1) / bc, (hidden + bh - 1) / bh);
    const dim3 block(threads);
    HIP_CHECK(hipMemset(dref, 0, out_count * sizeof(float)));
    scatter_kernel<<<grid, block>>>(dy, dt, dw, dref, hidden, cols, bc, bh);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(output.data(), dref, out_count * sizeof(float), hipMemcpyDeviceToHost));
    if (bc == 64 && bh == 64 && threads == 256) reference = output;
    else {
      float max_err = 0.0f;
      for (size_t i = 0; i < out_count; ++i)
        max_err = std::max(max_err, std::abs(output[i] - reference[i]));
      std::printf("  candidate max_abs_diff=%.7g\n", max_err);
    }

    std::vector<float> samples;
    for (int trial = 0; trial < 9; ++trial) {
      HIP_CHECK(hipMemset(dtest, 0, out_count * sizeof(float)));
      HIP_CHECK(hipEventRecord(start));
      for (int i = 0; i < repeats; ++i)
        scatter_kernel<<<grid, block>>>(dy, dt, dw, dtest, hidden, cols, bc, bh);
      HIP_CHECK(hipEventRecord(stop));
      HIP_CHECK(hipEventSynchronize(stop));
      float ms = 0.0f;
      HIP_CHECK(hipEventElapsedTime(&ms, start, stop));
      samples.push_back(ms / repeats);
    }
    std::printf("BC=%d BH=%d threads=%d median=%.4f us\n",
                bc, bh, threads, median_ms(samples) * 1000.0f);
  }
  HIP_CHECK(hipFree(dy)); HIP_CHECK(hipFree(dw)); HIP_CHECK(hipFree(dt));
  HIP_CHECK(hipFree(dref)); HIP_CHECK(hipFree(dtest));
  HIP_CHECK(hipEventDestroy(start)); HIP_CHECK(hipEventDestroy(stop));
  return 0;
}
