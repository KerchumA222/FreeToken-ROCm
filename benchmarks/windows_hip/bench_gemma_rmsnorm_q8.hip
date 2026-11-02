#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <tuple>
#include <utility>
#include <vector>

#define HIP_CHECK(call) do {                                                   \
  const hipError_t status = (call);                                            \
  if (status != hipSuccess) {                                                  \
    std::fprintf(stderr, "%s failed: %s\n", #call, hipGetErrorString(status)); \
    std::exit(1);                                                               \
  }                                                                             \
} while (0)

constexpr int HIDDEN = 2560;
constexpr int Q8_BLOCK = 32;
constexpr int Q8_BLOCKS = HIDDEN / Q8_BLOCK;
constexpr int THREADS = 256;

__global__ void gemma_norm(const half* x, const half* weight, half* y, int rows) {
  const int row = blockIdx.x;
  __shared__ float sums[THREADS];
  float sum = 0.0f;
  for (int col = threadIdx.x; col < HIDDEN; col += THREADS) {
    const float v = __half2float(x[row * HIDDEN + col]);
    sum += v * v;
  }
  sums[threadIdx.x] = sum;
  __syncthreads();
  for (int step = THREADS / 2; step; step >>= 1) {
    if (threadIdx.x < step) sums[threadIdx.x] += sums[threadIdx.x + step];
    __syncthreads();
  }
  const float inv = rsqrtf(sums[0] / HIDDEN + 1.0e-6f);
  for (int col = threadIdx.x; col < HIDDEN; col += THREADS) {
    const float scale = __half2float(weight[col]) + 1.0f;
    y[row * HIDDEN + col] = __float2half_rn(__half2float(x[row * HIDDEN + col]) * inv * scale);
  }
}

__global__ void quantize_q8_1(const half* y, unsigned char* q, int rows) {
  const int row = blockIdx.x;
  const int first_block = blockIdx.y * 2;
  const int lane = threadIdx.x & 31;
  const int group = threadIdx.x >> 5;
  const int qblock = first_block + group;
  const int col = qblock * Q8_BLOCK + lane;
  const float value = qblock < Q8_BLOCKS ? __half2float(y[row * HIDDEN + col]) : 0.0f;
  float amax = fabsf(value);
  float total = value;
  for (int delta = 16; delta; delta >>= 1) {
    amax = fmaxf(amax, __shfl_xor(amax, delta, 32));
    total += __shfl_xor(total, delta, 32);
  }
  const float d = amax / 127.0f;
  const float quant = amax == 0.0f ? 0.0f : roundf(value / d);
  if (qblock < Q8_BLOCKS) {
    unsigned char* block = q + row * Q8_BLOCKS * 36 + qblock * 36;
    if (lane == 0) {
      *reinterpret_cast<half*>(block) = __float2half_rn(d);
      *reinterpret_cast<half*>(block + 2) = __float2half_rn(total);
    }
    reinterpret_cast<signed char*>(block + 4)[lane] = static_cast<signed char>(quant);
  }
}

__global__ void gemma_norm_q8(const half* x, const half* weight, half* y,
                              unsigned char* q, int rows) {
  const int row = blockIdx.x;
  __shared__ float sums[THREADS];
  float sum = 0.0f;
  for (int col = threadIdx.x; col < HIDDEN; col += THREADS) {
    const float v = __half2float(x[row * HIDDEN + col]);
    sum += v * v;
  }
  sums[threadIdx.x] = sum;
  __syncthreads();
  for (int step = THREADS / 2; step; step >>= 1) {
    if (threadIdx.x < step) sums[threadIdx.x] += sums[threadIdx.x + step];
    __syncthreads();
  }
  const float inv = rsqrtf(sums[0] / HIDDEN + 1.0e-6f);

  const int lane64 = threadIdx.x & 63;
  const int lane = lane64 & 31;
  const int group = threadIdx.x >> 6;
  for (int base = 0; base < Q8_BLOCKS; base += THREADS / 32) {
    const int qblock = base + group * 2 + lane64 / 32;
    const int item = lane;
    const int col = qblock * Q8_BLOCK + item;
    const float scale = __half2float(weight[col]) + 1.0f;
    const half rounded_y = __float2half_rn(__half2float(x[row * HIDDEN + col]) * inv * scale);
    const float value = __half2float(rounded_y);
    y[row * HIDDEN + col] = rounded_y;
    float amax = fabsf(value);
    float total = value;
    for (int delta = 16; delta; delta >>= 1) {
      amax = fmaxf(amax, __shfl_xor(amax, delta, 32));
      total += __shfl_xor(total, delta, 32);
    }
    const float d = amax / 127.0f;
    const float quant = amax == 0.0f ? 0.0f : roundf(value / d);
    unsigned char* block = q + row * Q8_BLOCKS * 36 + qblock * 36;
    if (lane == 0) {
      *reinterpret_cast<half*>(block) = __float2half_rn(d);
      *reinterpret_cast<half*>(block + 2) = __float2half_rn(total);
    }
    reinterpret_cast<signed char*>(block + 4)[item] = static_cast<signed char>(quant);
  }
}

template <int BLOCK_THREADS>
__global__ void gemma_norm_q8_block(const half* x, const half* weight, half* y,
                                    unsigned char* q, int rows) {
  const int row = blockIdx.x;
  const int qblock = blockIdx.y;
  __shared__ float sums[BLOCK_THREADS];
  float sum = 0.0f;
  for (int col = threadIdx.x; col < HIDDEN; col += BLOCK_THREADS) {
    const float v = __half2float(x[row * HIDDEN + col]);
    sum += v * v;
  }
  sums[threadIdx.x] = sum;
  __syncthreads();
  for (int step = BLOCK_THREADS / 2; step; step >>= 1) {
    if (threadIdx.x < step) sums[threadIdx.x] += sums[threadIdx.x + step];
    __syncthreads();
  }
  const float inv = rsqrtf(sums[0] / HIDDEN + 1.0e-6f);
  if (threadIdx.x < Q8_BLOCK) {
    const int col = qblock * Q8_BLOCK + threadIdx.x;
    const float scale = __half2float(weight[col]) + 1.0f;
    const half rounded_y = __float2half_rn(__half2float(x[row * HIDDEN + col]) * inv * scale);
    const float value = __half2float(rounded_y);
    y[row * HIDDEN + col] = rounded_y;
    float amax = fabsf(value);
    float total = value;
    for (int delta = 16; delta; delta >>= 1) {
      amax = fmaxf(amax, __shfl_xor(amax, delta, 32));
      total += __shfl_xor(total, delta, 32);
    }
    const float d = amax / 127.0f;
    const float quant = amax == 0.0f ? 0.0f : roundf(value / d);
    unsigned char* block = q + row * Q8_BLOCKS * 36 + qblock * 36;
    if (threadIdx.x == 0) {
      *reinterpret_cast<half*>(block) = __float2half_rn(d);
      *reinterpret_cast<half*>(block + 2) = __float2half_rn(total);
    }
    reinterpret_cast<signed char*>(block + 4)[threadIdx.x] = static_cast<signed char>(quant);
  }
}

__global__ void gemma_add_norm_q8(const half* x, const half* residual,
                                  half* residual_out,
                                  const half* weight, half* y,
                                  unsigned char* q, int rows) {
  const int row = blockIdx.x;
  __shared__ float sums[THREADS];
  __shared__ half normalized[HIDDEN];
  float sum = 0.0f;
  for (int col = threadIdx.x; col < HIDDEN; col += THREADS) {
    const float z = __half2float(x[row * HIDDEN + col])
                  + __half2float(residual[row * HIDDEN + col]);
    sum += z * z;
  }
  sums[threadIdx.x] = sum;
  __syncthreads();
  for (int step = THREADS / 2; step; step >>= 1) {
    if (threadIdx.x < step) sums[threadIdx.x] += sums[threadIdx.x + step];
    __syncthreads();
  }
  const float inv = rsqrtf(sums[0] / HIDDEN + 1.0e-6f);
  for (int col = threadIdx.x; col < HIDDEN; col += THREADS) {
    const float z = __half2float(x[row * HIDDEN + col])
                  + __half2float(residual[row * HIDDEN + col]);
    residual_out[row * HIDDEN + col] = __float2half_rn(z);
    const float scale = __half2float(weight[col]) + 1.0f;
    const half rounded_y = __float2half_rn(z * inv * scale);
    y[row * HIDDEN + col] = rounded_y;
    normalized[col] = rounded_y;
  }
  __syncthreads();
  const int lane64 = threadIdx.x & 63;
  const int lane = lane64 & 31;
  const int group = threadIdx.x >> 6;
  for (int base = 0; base < Q8_BLOCKS; base += THREADS / 32) {
    const int qblock = base + group * 2 + lane64 / 32;
    if (qblock < Q8_BLOCKS) {
      const float value = __half2float(normalized[qblock * Q8_BLOCK + lane]);
      float amax = fabsf(value);
      float total = value;
      for (int delta = 16; delta; delta >>= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, delta, 32));
        total += __shfl_xor(total, delta, 32);
      }
      const float d = amax / 127.0f;
      const float quant = amax == 0.0f ? 0.0f : roundf(value / d);
      unsigned char* block = q + row * Q8_BLOCKS * 36 + qblock * 36;
      if (lane == 0) {
        *reinterpret_cast<half*>(block) = __float2half_rn(d);
        *reinterpret_cast<half*>(block + 2) = __float2half_rn(total);
      }
      reinterpret_cast<signed char*>(block + 4)[lane] = static_cast<signed char>(quant);
    }
  }
}

template <int BLOCK_THREADS>
__global__ void gemma_add_norm_q8_block(const half* x, const half* residual,
                                        half* residual_out,
                                        const half* weight, half* y,
                                        unsigned char* q, int rows) {
  const int row = blockIdx.x;
  const int qblock = blockIdx.y;
  __shared__ float sums[BLOCK_THREADS];
  float sum = 0.0f;
  for (int col = threadIdx.x; col < HIDDEN; col += BLOCK_THREADS) {
    const float z = __half2float(x[row * HIDDEN + col])
                  + __half2float(residual[row * HIDDEN + col]);
    sum += z * z;
  }
  sums[threadIdx.x] = sum;
  __syncthreads();
  for (int step = BLOCK_THREADS / 2; step; step >>= 1) {
    if (threadIdx.x < step) sums[threadIdx.x] += sums[threadIdx.x + step];
    __syncthreads();
  }
  const float inv = rsqrtf(sums[0] / HIDDEN + 1.0e-6f);
  if (threadIdx.x < Q8_BLOCK) {
    const int col = qblock * Q8_BLOCK + threadIdx.x;
    const float z = __half2float(x[row * HIDDEN + col])
                  + __half2float(residual[row * HIDDEN + col]);
    residual_out[row * HIDDEN + col] = __float2half_rn(z);
    const float scale = __half2float(weight[col]) + 1.0f;
    const half rounded_y = __float2half_rn(z * inv * scale);
    const float value = __half2float(rounded_y);
    y[row * HIDDEN + col] = rounded_y;
    float amax = fabsf(value);
    float total = value;
    for (int delta = 16; delta; delta >>= 1) {
      amax = fmaxf(amax, __shfl_xor(amax, delta, 32));
      total += __shfl_xor(total, delta, 32);
    }
    const float d = amax / 127.0f;
    const float quant = amax == 0.0f ? 0.0f : roundf(value / d);
    unsigned char* block = q + row * Q8_BLOCKS * 36 + qblock * 36;
    if (threadIdx.x == 0) {
      *reinterpret_cast<half*>(block) = __float2half_rn(d);
      *reinterpret_cast<half*>(block + 2) = __float2half_rn(total);
    }
    reinterpret_cast<signed char*>(block + 4)[threadIdx.x] = static_cast<signed char>(quant);
  }
}

template <int BLOCK_THREADS, int BLOCKS_PER_CTA>
__global__ void gemma_add_norm_q8_block_group(
    const half* x, const half* residual, half* residual_out,
    const half* weight, half* y, unsigned char* q, int rows) {
  const int row = blockIdx.x;
  const int first_qblock = blockIdx.y * BLOCKS_PER_CTA;
  __shared__ float sums[BLOCK_THREADS];
  float sum = 0.0f;
  for (int col = threadIdx.x; col < HIDDEN; col += BLOCK_THREADS) {
    const float z = __half2float(x[row * HIDDEN + col])
                  + __half2float(residual[row * HIDDEN + col]);
    sum += z * z;
  }
  sums[threadIdx.x] = sum;
  __syncthreads();
  for (int step = BLOCK_THREADS / 2; step; step >>= 1) {
    if (threadIdx.x < step) sums[threadIdx.x] += sums[threadIdx.x + step];
    __syncthreads();
  }
  const float inv = rsqrtf(sums[0] / HIDDEN + 1.0e-6f);
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x & 31;
  for (int group = warp; group < BLOCKS_PER_CTA;
       group += BLOCK_THREADS / 32) {
    const int qblock = first_qblock + group;
    if (qblock < Q8_BLOCKS) {
      const int col = qblock * Q8_BLOCK + lane;
      const float z = __half2float(x[row * HIDDEN + col])
                    + __half2float(residual[row * HIDDEN + col]);
      residual_out[row * HIDDEN + col] = __float2half_rn(z);
      const float scale = __half2float(weight[col]) + 1.0f;
      const half rounded_y = __float2half_rn(z * inv * scale);
      const float value = __half2float(rounded_y);
      y[row * HIDDEN + col] = rounded_y;
      float amax = fabsf(value);
      float total = value;
      for (int delta = 16; delta; delta >>= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, delta, 32));
        total += __shfl_xor(total, delta, 32);
      }
      const float d = amax / 127.0f;
      const float quant = amax == 0.0f ? 0.0f : roundf(value / d);
      unsigned char* block = q + row * Q8_BLOCKS * 36 + qblock * 36;
      if (lane == 0) {
        *reinterpret_cast<half*>(block) = __float2half_rn(d);
        *reinterpret_cast<half*>(block + 2) = __float2half_rn(total);
      }
      reinterpret_cast<signed char*>(block + 4)[lane] = static_cast<signed char>(quant);
    }
  }
}

static float median(std::vector<float> values) {
  std::sort(values.begin(), values.end());
  return values[values.size() / 2];
}

template <typename Launch>
static float time_graph(Launch launch, int repeats, int trials) {
  hipGraph_t graph;
  hipGraphExec_t executable;
  hipStream_t stream;
  HIP_CHECK(hipStreamCreate(&stream));
  HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
  for (int i = 0; i < repeats; ++i) launch(stream);
  HIP_CHECK(hipStreamEndCapture(stream, &graph));
  HIP_CHECK(hipGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
  hipEvent_t start, stop;
  HIP_CHECK(hipEventCreate(&start));
  HIP_CHECK(hipEventCreate(&stop));
  std::vector<float> samples;
  for (int t = 0; t < trials; ++t) {
    HIP_CHECK(hipEventRecord(start, stream));
    HIP_CHECK(hipGraphLaunch(executable, stream));
    HIP_CHECK(hipEventRecord(stop, stream));
    HIP_CHECK(hipEventSynchronize(stop));
    float ms = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&ms, start, stop));
    samples.push_back(ms * 1000.0f / repeats);
  }
  HIP_CHECK(hipEventDestroy(start));
  HIP_CHECK(hipEventDestroy(stop));
  HIP_CHECK(hipGraphExecDestroy(executable));
  HIP_CHECK(hipGraphDestroy(graph));
  HIP_CHECK(hipStreamDestroy(stream));
  return median(samples);
}

template <int BLOCK_THREADS>
static std::pair<size_t, size_t> check_block_config(
    const half* x, const half* weight, half* y, unsigned char* q, int rows,
    const std::vector<half>& expected_y, const std::vector<unsigned char>& expected_q) {
  hipLaunchKernelGGL(gemma_norm_q8_block<BLOCK_THREADS>, dim3(rows, Q8_BLOCKS),
                     dim3(BLOCK_THREADS), 0, 0, x, weight, y, q, rows);
  HIP_CHECK(hipDeviceSynchronize());
  std::vector<half> actual_y(expected_y.size());
  std::vector<unsigned char> actual_q(expected_q.size());
  HIP_CHECK(hipMemcpy(actual_y.data(), y, actual_y.size() * sizeof(half), hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(actual_q.data(), q, actual_q.size(), hipMemcpyDeviceToHost));
  size_t y_mismatches = 0, q_mismatches = 0;
  for (size_t i = 0; i < actual_y.size(); ++i)
    y_mismatches += __half_as_ushort(actual_y[i]) != __half_as_ushort(expected_y[i]);
  for (size_t i = 0; i < actual_q.size(); ++i) q_mismatches += actual_q[i] != expected_q[i];
  return {y_mismatches, q_mismatches};
}

template <int BLOCK_THREADS>
static std::tuple<size_t, size_t, size_t> check_add_block_config(
    const half* x, const half* residual, half* residual_out, const half* weight,
    half* y, unsigned char* q, int rows,
    const std::vector<half>& expected_y,
    const std::vector<half>& expected_residual,
    const std::vector<unsigned char>& expected_q) {
  hipLaunchKernelGGL(gemma_add_norm_q8_block<BLOCK_THREADS>,
                     dim3(rows, Q8_BLOCKS), dim3(BLOCK_THREADS), 0, 0,
                     x, residual, residual_out, weight, y, q, rows);
  HIP_CHECK(hipDeviceSynchronize());
  std::vector<half> actual_y(expected_y.size()), actual_residual(expected_residual.size());
  std::vector<unsigned char> actual_q(expected_q.size());
  HIP_CHECK(hipMemcpy(actual_y.data(), y, actual_y.size() * sizeof(half), hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(actual_residual.data(), residual_out,
                      actual_residual.size() * sizeof(half), hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(actual_q.data(), q, actual_q.size(), hipMemcpyDeviceToHost));
  size_t y_mismatches = 0, residual_mismatches = 0, q_mismatches = 0;
  for (size_t i = 0; i < actual_y.size(); ++i) {
    y_mismatches += __half_as_ushort(actual_y[i]) != __half_as_ushort(expected_y[i]);
    residual_mismatches += __half_as_ushort(actual_residual[i])
                         != __half_as_ushort(expected_residual[i]);
  }
  for (size_t i = 0; i < actual_q.size(); ++i)
    q_mismatches += actual_q[i] != expected_q[i];
  return {y_mismatches, residual_mismatches, q_mismatches};
}

template <int BLOCK_THREADS, int BLOCKS_PER_CTA>
static std::tuple<size_t, size_t, size_t> check_add_group_config(
    const half* x, const half* residual, half* residual_out, const half* weight,
    half* y, unsigned char* q, int rows,
    const std::vector<half>& expected_y,
    const std::vector<half>& expected_residual,
    const std::vector<unsigned char>& expected_q) {
  const int grid_qblocks = (Q8_BLOCKS + BLOCKS_PER_CTA - 1) / BLOCKS_PER_CTA;
  hipLaunchKernelGGL((gemma_add_norm_q8_block_group<BLOCK_THREADS, BLOCKS_PER_CTA>),
                     dim3(rows, grid_qblocks), dim3(BLOCK_THREADS), 0, 0,
                     x, residual, residual_out, weight, y, q, rows);
  HIP_CHECK(hipDeviceSynchronize());
  std::vector<half> actual_y(expected_y.size()), actual_residual(expected_residual.size());
  std::vector<unsigned char> actual_q(expected_q.size());
  HIP_CHECK(hipMemcpy(actual_y.data(), y, actual_y.size() * sizeof(half), hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(actual_residual.data(), residual_out,
                      actual_residual.size() * sizeof(half), hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(actual_q.data(), q, actual_q.size(), hipMemcpyDeviceToHost));
  size_t y_mismatches = 0, residual_mismatches = 0, q_mismatches = 0;
  for (size_t i = 0; i < actual_y.size(); ++i) {
    y_mismatches += __half_as_ushort(actual_y[i]) != __half_as_ushort(expected_y[i]);
    residual_mismatches += __half_as_ushort(actual_residual[i])
                         != __half_as_ushort(expected_residual[i]);
  }
  for (size_t i = 0; i < actual_q.size(); ++i)
    q_mismatches += actual_q[i] != expected_q[i];
  return {y_mismatches, residual_mismatches, q_mismatches};
}

int main(int argc, char** argv) {
  const int rows = argc > 1 ? std::atoi(argv[1]) : 1;
  const int repeats = argc > 2 ? std::atoi(argv[2]) : 1000;
  const int trials = argc > 3 ? std::atoi(argv[3]) : 9;
  HIP_CHECK(hipSetDevice(0));
  hipDeviceProp_t prop{};
  HIP_CHECK(hipGetDeviceProperties(&prop, 0));
  std::printf("device=%s rows=%d hidden=%d repeats=%d trials=%d\n",
              prop.name, rows, HIDDEN, repeats, trials);
  std::mt19937 rng(20261006 + rows);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  std::vector<half> hx((size_t)rows * HIDDEN), hr((size_t)rows * HIDDEN), hw(HIDDEN);
  for (auto& v : hx) v = __float2half(dist(rng));
  for (auto& v : hr) v = __float2half(dist(rng));
  for (auto& v : hw) v = __float2half(dist(rng));
  std::vector<half> hy((size_t)rows * HIDDEN), fused_y(hy.size());
  std::vector<unsigned char> hq((size_t)rows * Q8_BLOCKS * 36), fused_q(hq.size());
  std::vector<half> add_y(hy.size()), add_residual(hr.size()), add_block_y(hy.size());
  std::vector<half> add_block_residual(hr.size());
  std::vector<unsigned char> add_q(hq.size()), add_block_q(hq.size());
  half *dx, *dw, *dy, *dfy, *dby;
  unsigned char *dq, *dfq, *dbq;
  half *dr, *dar, *dab_r, *dab_y, *da_y;
  unsigned char *daq, *dab_q;
  HIP_CHECK(hipMalloc(&dx, hx.size() * sizeof(half)));
  HIP_CHECK(hipMalloc(&dw, hw.size() * sizeof(half)));
  HIP_CHECK(hipMalloc(&dy, hy.size() * sizeof(half)));
  HIP_CHECK(hipMalloc(&dfy, fused_y.size() * sizeof(half)));
  HIP_CHECK(hipMalloc(&dq, hq.size()));
  HIP_CHECK(hipMalloc(&dfq, fused_q.size()));
  HIP_CHECK(hipMalloc(&dby, fused_y.size() * sizeof(half)));
  HIP_CHECK(hipMalloc(&dbq, fused_q.size()));
  HIP_CHECK(hipMalloc(&dr, hr.size() * sizeof(half)));
  HIP_CHECK(hipMalloc(&dar, add_residual.size() * sizeof(half)));
  HIP_CHECK(hipMalloc(&dab_r, add_block_residual.size() * sizeof(half)));
  HIP_CHECK(hipMalloc(&dab_y, add_block_y.size() * sizeof(half)));
  HIP_CHECK(hipMalloc(&da_y, add_y.size() * sizeof(half)));
  HIP_CHECK(hipMalloc(&daq, add_q.size()));
  HIP_CHECK(hipMalloc(&dab_q, add_block_q.size()));
  HIP_CHECK(hipMemcpy(dx, hx.data(), hx.size() * sizeof(half), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dr, hr.data(), hr.size() * sizeof(half), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dw, hw.data(), hw.size() * sizeof(half), hipMemcpyHostToDevice));

  gemma_norm<<<rows, THREADS>>>(dx, dw, dy, rows);
  quantize_q8_1<<<dim3(rows, Q8_BLOCKS / 2), 64>>>(dy, dq, rows);
  gemma_norm_q8<<<rows, THREADS>>>(dx, dw, dfy, dfq, rows);
  gemma_norm_q8_block<256><<<dim3(rows, Q8_BLOCKS), 256>>>(dx, dw, dby, dbq, rows);
  gemma_add_norm_q8<<<rows, THREADS>>>(dx, dr, dar, dw, da_y, daq, rows);
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipMemcpy(hy.data(), dy, hy.size() * sizeof(half), hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(hq.data(), dq, hq.size(), hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(fused_y.data(), dfy, fused_y.size() * sizeof(half), hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(fused_q.data(), dfq, fused_q.size(), hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(add_y.data(), da_y, add_y.size() * sizeof(half), hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(add_residual.data(), dar,
                      add_residual.size() * sizeof(half), hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(add_q.data(), daq, add_q.size(), hipMemcpyDeviceToHost));
  size_t y_mismatches = 0, q_mismatches = 0;
  for (size_t i = 0; i < hy.size(); ++i)
    y_mismatches += __half_as_ushort(hy[i]) != __half_as_ushort(fused_y[i]);
  for (size_t i = 0; i < hq.size(); ++i) q_mismatches += hq[i] != fused_q[i];
  const auto exact64 = check_block_config<64>(dx, dw, dby, dbq, rows, hy, hq);
  const auto exact128 = check_block_config<128>(dx, dw, dby, dbq, rows, hy, hq);
  const auto exact256 = check_block_config<256>(dx, dw, dby, dbq, rows, hy, hq);
  const auto exact512 = check_block_config<512>(dx, dw, dby, dbq, rows, hy, hq);

  const float separate_us = time_graph([&](hipStream_t stream) {
    hipLaunchKernelGGL(gemma_norm, dim3(rows), dim3(THREADS), 0, stream, dx, dw, dy, rows);
    hipLaunchKernelGGL(quantize_q8_1, dim3(rows, Q8_BLOCKS / 2), dim3(64), 0, stream, dy, dq, rows);
  }, repeats, trials);
  const float fused_us = time_graph([&](hipStream_t stream) {
    hipLaunchKernelGGL(gemma_norm_q8, dim3(rows), dim3(THREADS), 0, stream, dx, dw, dfy, dfq, rows);
  }, repeats, trials);
  const float block64_us = time_graph([&](hipStream_t stream) {
    hipLaunchKernelGGL(gemma_norm_q8_block<64>, dim3(rows, Q8_BLOCKS), dim3(64), 0,
                       stream, dx, dw, dby, dbq, rows);
  }, repeats, trials);
  const float block128_us = time_graph([&](hipStream_t stream) {
    hipLaunchKernelGGL(gemma_norm_q8_block<128>, dim3(rows, Q8_BLOCKS), dim3(128), 0,
                       stream, dx, dw, dby, dbq, rows);
  }, repeats, trials);
  const float block256_us = time_graph([&](hipStream_t stream) {
    hipLaunchKernelGGL(gemma_norm_q8_block<256>, dim3(rows, Q8_BLOCKS), dim3(256), 0,
                       stream, dx, dw, dby, dbq, rows);
  }, repeats, trials);
  const float block512_us = time_graph([&](hipStream_t stream) {
    hipLaunchKernelGGL(gemma_norm_q8_block<512>, dim3(rows, Q8_BLOCKS), dim3(512), 0,
                       stream, dx, dw, dby, dbq, rows);
  }, repeats, trials);
  const auto selected_exact = rows == 1 ? exact512 : exact256;
  std::printf("separate=%.3f us row_fused=%.3f us block_fused[64/128/256/512]=%.3f/%.3f/%.3f/%.3f us "
              "speedups=%.3fx/%.3fx/%.3fx/%.3fx row_exact=%zu/%zu block_exact[64/128/256/512]=%zu/%zu,%zu/%zu,%zu/%zu,%zu/%zu selected_exact=%zu/%zu\n",
              separate_us, fused_us, block64_us, block128_us, block256_us, block512_us,
              separate_us / block64_us, separate_us / block128_us,
              separate_us / block256_us, separate_us / block512_us,
              y_mismatches, q_mismatches,
              exact64.first, exact64.second, exact128.first, exact128.second,
              exact256.first, exact256.second, exact512.first, exact512.second,
              selected_exact.first, selected_exact.second);

  const auto add64 = check_add_block_config<64>(
      dx, dr, dab_r, dw, dab_y, dab_q, rows, add_y, add_residual, add_q);
  const auto add128 = check_add_block_config<128>(
      dx, dr, dab_r, dw, dab_y, dab_q, rows, add_y, add_residual, add_q);
  const auto add256 = check_add_block_config<256>(
      dx, dr, dab_r, dw, dab_y, dab_q, rows, add_y, add_residual, add_q);
  const auto add512 = check_add_block_config<512>(
      dx, dr, dab_r, dw, dab_y, dab_q, rows, add_y, add_residual, add_q);
  const float add_row_us = time_graph([&](hipStream_t stream) {
    hipLaunchKernelGGL(gemma_add_norm_q8, dim3(rows), dim3(THREADS), 0, stream,
                       dx, dr, dar, dw, da_y, daq, rows);
  }, repeats, trials);
  const float add64_us = time_graph([&](hipStream_t stream) {
    hipLaunchKernelGGL(gemma_add_norm_q8_block<64>, dim3(rows, Q8_BLOCKS), dim3(64), 0,
                       stream, dx, dr, dab_r, dw, dab_y, dab_q, rows);
  }, repeats, trials);
  const float add128_us = time_graph([&](hipStream_t stream) {
    hipLaunchKernelGGL(gemma_add_norm_q8_block<128>, dim3(rows, Q8_BLOCKS), dim3(128), 0,
                       stream, dx, dr, dab_r, dw, dab_y, dab_q, rows);
  }, repeats, trials);
  const float add256_us = time_graph([&](hipStream_t stream) {
    hipLaunchKernelGGL(gemma_add_norm_q8_block<256>, dim3(rows, Q8_BLOCKS), dim3(256), 0,
                       stream, dx, dr, dab_r, dw, dab_y, dab_q, rows);
  }, repeats, trials);
  const float add512_us = time_graph([&](hipStream_t stream) {
    hipLaunchKernelGGL(gemma_add_norm_q8_block<512>, dim3(rows, Q8_BLOCKS), dim3(512), 0,
                       stream, dx, dr, dab_r, dw, dab_y, dab_q, rows);
  }, repeats, trials);
  const auto add128x2 = check_add_group_config<128, 2>(
      dx, dr, dab_r, dw, dab_y, dab_q, rows, add_y, add_residual, add_q);
  const auto add256x2 = check_add_group_config<256, 2>(
      dx, dr, dab_r, dw, dab_y, dab_q, rows, add_y, add_residual, add_q);
  const auto add256x4 = check_add_group_config<256, 4>(
      dx, dr, dab_r, dw, dab_y, dab_q, rows, add_y, add_residual, add_q);
  const auto add256x8 = check_add_group_config<256, 8>(
      dx, dr, dab_r, dw, dab_y, dab_q, rows, add_y, add_residual, add_q);
  const auto add64x4 = check_add_group_config<64, 4>(
      dx, dr, dab_r, dw, dab_y, dab_q, rows, add_y, add_residual, add_q);
  const auto add128x4 = check_add_group_config<128, 4>(
      dx, dr, dab_r, dw, dab_y, dab_q, rows, add_y, add_residual, add_q);
  const auto add512x4 = check_add_group_config<512, 4>(
      dx, dr, dab_r, dw, dab_y, dab_q, rows, add_y, add_residual, add_q);
  const float add128x2_us = time_graph([&](hipStream_t stream) {
    hipLaunchKernelGGL((gemma_add_norm_q8_block_group<128, 2>),
                       dim3(rows, Q8_BLOCKS / 2), dim3(128), 0, stream,
                       dx, dr, dab_r, dw, dab_y, dab_q, rows);
  }, repeats, trials);
  const float add256x2_us = time_graph([&](hipStream_t stream) {
    hipLaunchKernelGGL((gemma_add_norm_q8_block_group<256, 2>),
                       dim3(rows, Q8_BLOCKS / 2), dim3(256), 0, stream,
                       dx, dr, dab_r, dw, dab_y, dab_q, rows);
  }, repeats, trials);
  const float add256x4_us = time_graph([&](hipStream_t stream) {
    hipLaunchKernelGGL((gemma_add_norm_q8_block_group<256, 4>),
                       dim3(rows, Q8_BLOCKS / 4), dim3(256), 0, stream,
                       dx, dr, dab_r, dw, dab_y, dab_q, rows);
  }, repeats, trials);
  const float add256x8_us = time_graph([&](hipStream_t stream) {
    hipLaunchKernelGGL((gemma_add_norm_q8_block_group<256, 8>),
                       dim3(rows, Q8_BLOCKS / 8), dim3(256), 0, stream,
                       dx, dr, dab_r, dw, dab_y, dab_q, rows);
  }, repeats, trials);
  const float add64x4_us = time_graph([&](hipStream_t stream) {
    hipLaunchKernelGGL((gemma_add_norm_q8_block_group<64, 4>),
                       dim3(rows, Q8_BLOCKS / 4), dim3(64), 0, stream,
                       dx, dr, dab_r, dw, dab_y, dab_q, rows);
  }, repeats, trials);
  const float add128x4_us = time_graph([&](hipStream_t stream) {
    hipLaunchKernelGGL((gemma_add_norm_q8_block_group<128, 4>),
                       dim3(rows, Q8_BLOCKS / 4), dim3(128), 0, stream,
                       dx, dr, dab_r, dw, dab_y, dab_q, rows);
  }, repeats, trials);
  const float add512x4_us = time_graph([&](hipStream_t stream) {
    hipLaunchKernelGGL((gemma_add_norm_q8_block_group<512, 4>),
                       dim3(rows, Q8_BLOCKS / 4), dim3(512), 0, stream,
                       dx, dr, dab_r, dw, dab_y, dab_q, rows);
  }, repeats, trials);
  const auto add_exact = [](const auto& result) {
    return std::get<0>(result) == 0 && std::get<1>(result) == 0 && std::get<2>(result) == 0;
  };
  const auto& add_selected = rows <= 2 ? add512 : (rows == 4 ? add512x4 : add256);
  const bool add_selected_exact = add_exact(add_selected);
  std::printf("add+norm+q8 row=%.3f us block[64/128/256/512]=%.3f/%.3f/%.3f/%.3f us "
              "speedups=%.3fx/%.3fx/%.3fx/%.3fx mismatches[y/r/q]=%zu/%zu/%zu,%zu/%zu/%zu,%zu/%zu/%zu,%zu/%zu/%zu selected[%s]=%s\n",
              add_row_us, add64_us, add128_us, add256_us, add512_us,
              add_row_us / add64_us, add_row_us / add128_us,
              add_row_us / add256_us, add_row_us / add512_us,
              std::get<0>(add64), std::get<1>(add64), std::get<2>(add64),
              std::get<0>(add128), std::get<1>(add128), std::get<2>(add128),
              std::get<0>(add256), std::get<1>(add256), std::get<2>(add256),
              std::get<0>(add512), std::get<1>(add512), std::get<2>(add512),
              rows <= 2 ? "512" : (rows == 4 ? "512x4" : "256"),
              add_selected_exact ? "exact" : "mismatch");
  std::printf("grouped[128x2/256x2/64x4/128x4/256x4/512x4/256x8]=%.3f/%.3f/%.3f/%.3f/%.3f/%.3f/%.3f us speedup_vs_row=%.3fx/%.3fx/%.3fx/%.3fx/%.3fx/%.3fx/%.3fx "
              "mismatches[y/r/q]=%zu/%zu/%zu,%zu/%zu/%zu,%zu/%zu/%zu,%zu/%zu/%zu,%zu/%zu/%zu,%zu/%zu/%zu,%zu/%zu/%zu\n",
              add128x2_us, add256x2_us, add64x4_us, add128x4_us,
              add256x4_us, add512x4_us, add256x8_us,
              add_row_us / add128x2_us, add_row_us / add256x2_us,
              add_row_us / add64x4_us, add_row_us / add128x4_us,
              add_row_us / add256x4_us, add_row_us / add512x4_us,
              add_row_us / add256x8_us,
              std::get<0>(add128x2), std::get<1>(add128x2), std::get<2>(add128x2),
              std::get<0>(add256x2), std::get<1>(add256x2), std::get<2>(add256x2),
              std::get<0>(add64x4), std::get<1>(add64x4), std::get<2>(add64x4),
              std::get<0>(add128x4), std::get<1>(add128x4), std::get<2>(add128x4),
              std::get<0>(add256x4), std::get<1>(add256x4), std::get<2>(add256x4),
              std::get<0>(add512x4), std::get<1>(add512x4), std::get<2>(add512x4),
              std::get<0>(add256x8), std::get<1>(add256x8), std::get<2>(add256x8));
  HIP_CHECK(hipFree(dx)); HIP_CHECK(hipFree(dw)); HIP_CHECK(hipFree(dy));
  HIP_CHECK(hipFree(dfy)); HIP_CHECK(hipFree(dq)); HIP_CHECK(hipFree(dfq));
  HIP_CHECK(hipFree(dby)); HIP_CHECK(hipFree(dbq));
  HIP_CHECK(hipFree(dr)); HIP_CHECK(hipFree(dar)); HIP_CHECK(hipFree(dab_r));
  HIP_CHECK(hipFree(dab_y)); HIP_CHECK(hipFree(da_y));
  HIP_CHECK(hipFree(daq)); HIP_CHECK(hipFree(dab_q));
  return y_mismatches || q_mismatches || selected_exact.first || selected_exact.second
      || !add_selected_exact
      || !add_exact(add256x8)
      ? 2 : 0;
}
