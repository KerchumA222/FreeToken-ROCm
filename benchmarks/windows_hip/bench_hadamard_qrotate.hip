#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

#define HIP_CHECK(call)                                                        \
  do {                                                                         \
    const hipError_t status = (call);                                          \
    if (status != hipSuccess) {                                                \
      std::cerr << "HIP error: " << hipGetErrorString(status) << " at "       \
                << __FILE__ << ':' << __LINE__ << '\n';                        \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

#define ROCBLAS_CHECK(call)                                                    \
  do {                                                                         \
    const rocblas_status status = (call);                                      \
    if (status != rocblas_status_success) {                                    \
      std::cerr << "rocBLAS error " << static_cast<int>(status) << " at "     \
                << __FILE__ << ':' << __LINE__ << '\n';                        \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

constexpr int D = 256;

__global__ void fwht_rotate(const half* q, const float* signs, half* out, int rows) {
  const int row = blockIdx.x;
  const int d = threadIdx.x;
  __shared__ float values[D];
  values[d] = __half2float(q[row * D + d]);
  __syncthreads();
  for (int stride = 1; stride < D; stride <<= 1) {
    const float own = values[d];
    const float pair = values[d ^ stride];
    __syncthreads();
    values[d] = (d & stride) == 0 ? own + pair : pair - own;
    __syncthreads();
  }
  out[row * D + d] = __float2half(values[d] * signs[d]);
}

// The first six FWHT stages pair lanes within an AMD wave. Keep those values
// in registers and use XOR shuffles; only the final two stages need LDS.
__global__ void fwht_rotate_wave(const half* q, const float* signs, half* out, int rows) {
  const int row = blockIdx.x;
  const int d = threadIdx.x;
  const int wave = warpSize;
  __shared__ float values[D];
  float x = __half2float(q[row * D + d]);
  for (int stride = 1; stride < wave; stride <<= 1) {
    const float pair = __shfl_xor_sync(~0ull, x, stride, wave);
    x = (d & stride) == 0 ? x + pair : pair - x;
  }
  values[d] = x;
  __syncthreads();
  for (int stride = wave; stride < D; stride <<= 1) {
    const float pair = values[d ^ stride];
    x = (d & stride) == 0 ? x + pair : pair - x;
    if (stride * 2 < D) {
      __syncthreads();
      values[d] = x;
      __syncthreads();
    }
  }
  out[row * D + d] = __float2half(x * signs[d]);
}

__global__ void half_to_float(const half* input, float* output, size_t count) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) output[i] = __half2float(input[i]);
}

__global__ void float_to_half(const float* input, half* output, size_t count) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) output[i] = __float2half(input[i]);
}

template <typename Fn>
float measure(Fn&& fn, int repeats, int trials) {
  hipEvent_t start, stop;
  HIP_CHECK(hipEventCreate(&start));
  HIP_CHECK(hipEventCreate(&stop));
  std::vector<float> times;
  for (int trial = 0; trial < trials; ++trial) {
    for (int i = 0; i < 5; ++i) fn();
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipEventRecord(start));
    for (int i = 0; i < repeats; ++i) fn();
    HIP_CHECK(hipEventRecord(stop));
    HIP_CHECK(hipEventSynchronize(stop));
    float elapsed = 0;
    HIP_CHECK(hipEventElapsedTime(&elapsed, start, stop));
    times.push_back(elapsed / repeats);
  }
  HIP_CHECK(hipEventDestroy(start));
  HIP_CHECK(hipEventDestroy(stop));
  std::sort(times.begin(), times.end());
  return times[times.size() / 2];
}

int main(int argc, char** argv) {
  const int repeats = argc > 1 ? std::stoi(argv[1]) : 100;
  const int trials = argc > 2 ? std::stoi(argv[2]) : 9;
  hipDeviceProp_t properties{};
  HIP_CHECK(hipGetDeviceProperties(&properties, 0));
  std::cout << "GPU: " << properties.name << " (" << properties.gcnArchName << ")\n";

  rocblas_handle handle;
  ROCBLAS_CHECK(rocblas_create_handle(&handle));
  const float alpha = 1.0f;
  const float beta = 0.0f;
  const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(D));
  std::mt19937 rng(1179929430);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::vector<float> signs(D);
  std::vector<float> rotation(D * D);
  std::vector<float> hadamard(D * D, 1.0f);
  for (int width = 1; width < D; width <<= 1) {
    for (int row = 0; row < width; ++row) {
      for (int col = 0; col < width; ++col) {
        hadamard[row * D + col + width] = hadamard[row * D + col];
        hadamard[(row + width) * D + col] = hadamard[row * D + col];
        hadamard[(row + width) * D + col + width] = -hadamard[row * D + col];
      }
    }
  }
  for (int row = 0; row < D; ++row) {
    signs[row] = (rng() & 1) ? inv_sqrt_d : -inv_sqrt_d;
    for (int col = 0; col < D; ++col)
      rotation[row * D + col] = signs[row] * hadamard[row * D + col];
  }

  float* d_signs = nullptr;
  float* d_rotation = nullptr;
  HIP_CHECK(hipMalloc(&d_signs, D * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_rotation, D * D * sizeof(float)));
  HIP_CHECK(hipMemcpy(d_signs, signs.data(), D * sizeof(float), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_rotation, rotation.data(), D * D * sizeof(float), hipMemcpyHostToDevice));

  for (int rows : {512 * 24, 8192 * 24}) {
    const size_t count = static_cast<size_t>(rows) * D;
    std::vector<half> host_q(count);
    for (half& value : host_q) value = __float2half(normal(rng));
    half *d_q = nullptr, *d_fwht = nullptr, *d_dense = nullptr;
    float *d_qf = nullptr, *d_outf = nullptr;
    HIP_CHECK(hipMalloc(&d_q, count * sizeof(half)));
    HIP_CHECK(hipMalloc(&d_fwht, count * sizeof(half)));
    HIP_CHECK(hipMalloc(&d_dense, count * sizeof(half)));
    HIP_CHECK(hipMalloc(&d_qf, count * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_outf, count * sizeof(float)));
    HIP_CHECK(hipMemcpy(d_q, host_q.data(), count * sizeof(half), hipMemcpyHostToDevice));

    auto run_fwht = [&] {
      hipLaunchKernelGGL(fwht_rotate, dim3(rows), dim3(D), 0, 0,
                         d_q, d_signs, d_fwht, rows);
    };
    auto run_fwht_wave = [&] {
      hipLaunchKernelGGL(fwht_rotate_wave, dim3(rows), dim3(D), 0, 0,
                         d_q, d_signs, d_fwht, rows);
    };
    auto run_dense = [&] {
      const int blocks = static_cast<int>((count + 255) / 256);
      hipLaunchKernelGGL(half_to_float, dim3(blocks), dim3(256), 0, 0, d_q, d_qf, count);
      ROCBLAS_CHECK(rocblas_sgemm(handle, rocblas_operation_transpose,
                                  rocblas_operation_none, D, rows, D, &alpha,
                                  d_rotation, D, d_qf, D, &beta, d_outf, D));
      hipLaunchKernelGGL(float_to_half, dim3(blocks), dim3(256), 0, 0,
                         d_outf, d_dense, count);
    };

    run_fwht();
    run_dense();
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<half> host_fwht(count), host_dense(count);
    HIP_CHECK(hipMemcpy(host_fwht.data(), d_fwht, count * sizeof(half), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(host_dense.data(), d_dense, count * sizeof(half), hipMemcpyDeviceToHost));
    float max_abs = 0;
    for (size_t i = 0; i < count; ++i)
      max_abs = std::max(max_abs, std::abs(__half2float(host_fwht[i]) - __half2float(host_dense[i])));

    run_fwht_wave();
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<half> host_fwht_wave(count);
    HIP_CHECK(hipMemcpy(host_fwht_wave.data(), d_fwht, count * sizeof(half), hipMemcpyDeviceToHost));
    float wave_max_abs = 0;
    size_t wave_mismatches = 0;
    for (size_t i = 0; i < count; ++i) {
      const float delta = std::abs(__half2float(host_fwht_wave[i]) - __half2float(host_fwht[i]));
      wave_max_abs = std::max(wave_max_abs, delta);
      wave_mismatches += delta != 0.0f;
    }

    const float fwht_ms = measure(run_fwht, repeats, trials);
    const float fwht_wave_ms = measure(run_fwht_wave, repeats, trials);
    const float dense_ms = measure(run_dense, repeats, trials);
    std::cout << "rows=" << rows << " dense_ms=" << dense_ms << " fwht_ms=" << fwht_ms
              << " fwht_wave_ms=" << fwht_wave_ms
              << " wave_speedup=" << fwht_ms / fwht_wave_ms
              << " dense_speedup=" << dense_ms / fwht_wave_ms
              << " max_abs=" << max_abs << " wave_max_abs=" << wave_max_abs
              << " wave_mismatches=" << wave_mismatches << '\n';

    HIP_CHECK(hipFree(d_q));
    HIP_CHECK(hipFree(d_fwht));
    HIP_CHECK(hipFree(d_dense));
    HIP_CHECK(hipFree(d_qf));
    HIP_CHECK(hipFree(d_outf));
  }
  HIP_CHECK(hipFree(d_signs));
  HIP_CHECK(hipFree(d_rotation));
  ROCBLAS_CHECK(rocblas_destroy_handle(handle));
  return 0;
}
