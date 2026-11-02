#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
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

constexpr int kDim = 2560;
constexpr int kHc = 4;
constexpr int kQ8Block = 32;
constexpr int kQ8Blocks = kDim / kQ8Block;
constexpr int kQ8Bytes = 36;

__device__ __forceinline__ float injection_weight(const half* inj, int row,
                                                   int stream) {
  const float x = __half2float(inj[row * kHc + stream]) / kHc;
  return 2.0f / (1.0f + expf(-x));
}

template <int THREADS>
__device__ __forceinline__ float block_reduce_sum(float value,
                                                   float (&scratch)[THREADS]) {
  scratch[threadIdx.x] = value;
  __syncthreads();
  for (int stride = THREADS / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride)
      scratch[threadIdx.x] += scratch[threadIdx.x + stride];
    __syncthreads();
  }
  return scratch[0];
}

template <int THREADS>
__global__ void hc_combine(const half* residual, const half* block,
                           const half* injection, half* combined,
                           int rows) {
  const int row = blockIdx.x;
  const int stream = blockIdx.y;
  const size_t base = (size_t)row * kDim * kHc + (size_t)stream * kDim;
  const float gate = injection_weight(injection, row, stream);
  for (int d = threadIdx.x; d < kDim; d += THREADS) {
    const float r = __half2float(residual[base + d]);
    const float b = __half2float(block[(size_t)row * kDim + d]);
    combined[base + d] = __float2half(r + b * gate);
  }
}

template <int THREADS>
__global__ void hc_rmsnorm(const half* combined, const half* weight,
                           half* normalized, uint8_t* q8, int rows, float eps) {
  const int row = blockIdx.x;
  const int stream = blockIdx.y;
  const size_t base = (size_t)row * kDim * kHc + (size_t)stream * kDim;
  float sum_sq = 0.0f;
  for (int d = threadIdx.x; d < kDim; d += THREADS) {
    const float x = __half2float(combined[base + d]);
    sum_sq += x * x;
  }
  __shared__ float reduction[THREADS];
  const float total = block_reduce_sum<THREADS>(sum_sq, reduction);
  const float rrms = rsqrtf(total / kDim + eps);
  __shared__ half normalized_shared[kDim];
  for (int d = threadIdx.x; d < kDim; d += THREADS) {
    const float x = __half2float(combined[base + d]);
    const float w = __half2float(weight[d]);
    float y = x * rrms;
    y += y * w;
    const half yh = __float2half(y);
    normalized[base + d] = yh;
    normalized_shared[d] = yh;
  }
  __syncthreads();
  constexpr int WARPS = THREADS / 32;
  for (int qb = threadIdx.x / 32; qb < kQ8Blocks; qb += WARPS) {
    const int lane = threadIdx.x & 31;
    const float x = __half2float(normalized_shared[qb * 32 + lane]);
    float amax = fabsf(x);
    float sum = x;
    for (int offset = 16; offset > 0; offset >>= 1) {
      amax = fmaxf(amax, __shfl_down_sync(~0ull, amax, offset));
      sum += __shfl_down_sync(~0ull, sum, offset);
    }
    const float delta = __shfl_sync(~0ull, amax, 0) / 127.0f;
    const float total = __shfl_sync(~0ull, sum, 0);
    const size_t out = (size_t)row * kHc * kQ8Blocks * kQ8Bytes
                     + (size_t)(stream * kQ8Blocks + qb) * kQ8Bytes;
    if (lane == 0) {
      *reinterpret_cast<half*>(q8 + out) = __float2half(delta);
      *reinterpret_cast<half*>(q8 + out + 2) = __float2half(total);
    }
    int quant = delta == 0.0f ? 0 : (int)roundf(x / delta);
    quant = max(-127, min(127, quant));
    reinterpret_cast<int8_t*>(q8 + out + 4)[lane] = (int8_t)quant;
  }
}

template <int THREADS>
__global__ void hc_combine_norm(const half* residual, const half* block,
                                const half* injection, const half* weight,
                                half* combined, half* normalized, uint8_t* q8,
                                int rows, float eps) {
  const int row = blockIdx.x;
  const int stream = blockIdx.y;
  const size_t base = (size_t)row * kDim * kHc + (size_t)stream * kDim;
  const float gate = injection_weight(injection, row, stream);
  __shared__ half combined_shared[kDim];
  float sum_sq = 0.0f;
  for (int d = threadIdx.x; d < kDim; d += THREADS) {
    const float r = __half2float(residual[base + d]);
    const float b = __half2float(block[(size_t)row * kDim + d]);
    const half xh = __float2half(r + b * gate);
    combined[base + d] = xh;
    combined_shared[d] = xh;
    const float x = __half2float(xh);
    sum_sq += x * x;
  }
  __shared__ float reduction[THREADS];
  const float total = block_reduce_sum<THREADS>(sum_sq, reduction);
  const float rrms = rsqrtf(total / kDim + eps);
  __shared__ half normalized_shared[kDim];
  for (int d = threadIdx.x; d < kDim; d += THREADS) {
    const float x = __half2float(combined_shared[d]);
    const float w = __half2float(weight[d]);
    float y = x * rrms;
    y += y * w;
    const half yh = __float2half(y);
    normalized[base + d] = yh;
    normalized_shared[d] = yh;
  }
  __syncthreads();

  constexpr int WARPS = THREADS / 32;
  for (int qb = threadIdx.x / 32; qb < kQ8Blocks; qb += WARPS) {
    const int lane = threadIdx.x & 31;
    const float x = __half2float(normalized_shared[qb * 32 + lane]);
    float amax = fabsf(x);
    float qsum = x;
    for (int offset = 16; offset > 0; offset >>= 1) {
      amax = fmaxf(amax, __shfl_down_sync(~0ull, amax, offset));
      qsum += __shfl_down_sync(~0ull, qsum, offset);
    }
    const float delta = __shfl_sync(~0ull, amax, 0) / 127.0f;
    const float qtotal = __shfl_sync(~0ull, qsum, 0);
    const size_t out = (size_t)row * kHc * kQ8Blocks * kQ8Bytes
                     + (size_t)(stream * kQ8Blocks + qb) * kQ8Bytes;
    if (lane == 0) {
      *reinterpret_cast<half*>(q8 + out) = __float2half(delta);
      *reinterpret_cast<half*>(q8 + out + 2) = __float2half(qtotal);
    }
    int quant = delta == 0.0f ? 0 : (int)roundf(x / delta);
    quant = max(-127, min(127, quant));
    reinterpret_cast<int8_t*>(q8 + out + 4)[lane] = (int8_t)quant;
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

static std::tuple<float, float, float, float, float> measure_pair(
    hipGraphExec_t baseline, hipGraphExec_t fused, hipStream_t stream,
    int repeats, int trials) {
  hipEvent_t start, stop;
  HIP_CHECK(hipEventCreate(&start));
  HIP_CHECK(hipEventCreate(&stop));
  std::vector<float> baseline_times, fused_times;
  std::vector<float> paired_speedups;
  for (int i = 0; i < 5; ++i) {
    HIP_CHECK(hipGraphLaunch(baseline, stream));
    HIP_CHECK(hipGraphLaunch(fused, stream));
  }
  HIP_CHECK(hipStreamSynchronize(stream));
  for (int trial = 0; trial < trials; ++trial) {
    if ((trial & 1) == 0) {
      const float baseline_us = measure(baseline, start, stop, stream, repeats);
      const float fused_us = measure(fused, start, stop, stream, repeats);
      baseline_times.push_back(baseline_us);
      fused_times.push_back(fused_us);
      paired_speedups.push_back(baseline_us / fused_us);
    } else {
      const float fused_us = measure(fused, start, stop, stream, repeats);
      const float baseline_us = measure(baseline, start, stop, stream, repeats);
      fused_times.push_back(fused_us);
      baseline_times.push_back(baseline_us);
      paired_speedups.push_back(baseline_us / fused_us);
    }
  }
  HIP_CHECK(hipEventDestroy(start));
  HIP_CHECK(hipEventDestroy(stop));
  const auto [min_speedup, max_speedup] = std::minmax_element(
      paired_speedups.begin(), paired_speedups.end());
  return {median(baseline_times), median(fused_times), median(paired_speedups),
          *min_speedup, *max_speedup};
}

template <int THREADS>
static void run_case(int rows, int repeats, int trials,
                     const std::vector<half>& host_res,
                     const std::vector<half>& host_block,
                     const std::vector<half>& host_inj,
                     const std::vector<half>& host_weight) {
  const size_t elem_count = (size_t)rows * kDim * kHc;
  const size_t q8_stride = (size_t)kHc * kQ8Blocks * kQ8Bytes;
  const size_t q8_count = (size_t)rows * q8_stride;
  half *d_res = nullptr, *d_block = nullptr, *d_inj = nullptr, *d_weight = nullptr;
  half *d_combined_base = nullptr, *d_norm_base = nullptr;
  half *d_combined_fused = nullptr, *d_norm_fused = nullptr;
  uint8_t *d_q8_base = nullptr, *d_q8_fused = nullptr;
  HIP_CHECK(hipMalloc(&d_res, elem_count * sizeof(half)));
  HIP_CHECK(hipMalloc(&d_block, (size_t)rows * kDim * sizeof(half)));
  HIP_CHECK(hipMalloc(&d_inj, (size_t)rows * kHc * sizeof(half)));
  HIP_CHECK(hipMalloc(&d_weight, kDim * sizeof(half)));
  HIP_CHECK(hipMalloc(&d_combined_base, elem_count * sizeof(half)));
  HIP_CHECK(hipMalloc(&d_norm_base, elem_count * sizeof(half)));
  HIP_CHECK(hipMalloc(&d_combined_fused, elem_count * sizeof(half)));
  HIP_CHECK(hipMalloc(&d_norm_fused, elem_count * sizeof(half)));
  HIP_CHECK(hipMalloc(&d_q8_base, q8_count));
  HIP_CHECK(hipMalloc(&d_q8_fused, q8_count));
  HIP_CHECK(hipMemcpy(d_res, host_res.data(), elem_count * sizeof(half), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_block, host_block.data(), (size_t)rows * kDim * sizeof(half), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_inj, host_inj.data(), (size_t)rows * kHc * sizeof(half), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_weight, host_weight.data(), kDim * sizeof(half), hipMemcpyHostToDevice));

  hipStream_t stream;
  HIP_CHECK(hipStreamCreate(&stream));
  constexpr float eps = 1.0e-6f;
  const dim3 grid(rows, kHc);
  const auto baseline = capture([&] {
    hipLaunchKernelGGL((hc_combine<THREADS>), grid, dim3(THREADS), 0, stream,
                       d_res, d_block, d_inj, d_combined_base, rows);
    hipLaunchKernelGGL((hc_rmsnorm<THREADS>), grid, dim3(THREADS), 0, stream,
                       d_combined_base, d_weight, d_norm_base, d_q8_base, rows, eps);
  }, stream);
  const auto fused = capture([&] {
    hipLaunchKernelGGL((hc_combine_norm<THREADS>), grid, dim3(THREADS), 0, stream,
                       d_res, d_block, d_inj, d_weight, d_combined_fused,
                       d_norm_fused, d_q8_fused, rows, eps);
  }, stream);
  HIP_CHECK(hipGraphLaunch(baseline.exec, stream));
  HIP_CHECK(hipGraphLaunch(fused.exec, stream));
  HIP_CHECK(hipStreamSynchronize(stream));

  std::vector<half> combined_base(elem_count), combined_fused(elem_count);
  std::vector<half> norm_base(elem_count), norm_fused(elem_count);
  std::vector<uint8_t> q8_base(q8_count), q8_fused(q8_count);
  HIP_CHECK(hipMemcpy(combined_base.data(), d_combined_base, elem_count * sizeof(half), hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(combined_fused.data(), d_combined_fused, elem_count * sizeof(half), hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(norm_base.data(), d_norm_base, elem_count * sizeof(half), hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(norm_fused.data(), d_norm_fused, elem_count * sizeof(half), hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(q8_base.data(), d_q8_base, q8_count, hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(q8_fused.data(), d_q8_fused, q8_count, hipMemcpyDeviceToHost));
  size_t combined_mismatches = 0, norm_mismatches = 0, q8_mismatches = 0;
  float max_norm_error = 0.0f;
  for (size_t i = 0; i < elem_count; ++i) {
    combined_mismatches += __half_as_ushort(combined_base[i]) != __half_as_ushort(combined_fused[i]);
    const float delta = std::abs(__half2float(norm_base[i]) - __half2float(norm_fused[i]));
    max_norm_error = std::max(max_norm_error, delta);
    norm_mismatches += delta != 0.0f;
  }
  for (size_t i = 0; i < q8_count; ++i) q8_mismatches += q8_base[i] != q8_fused[i];
  const auto [base_us, fused_us, paired_speedup, min_speedup, max_speedup] = measure_pair(
      baseline.exec, fused.exec, stream, repeats, trials);
  std::printf("rows=%d threads=%d separate=%.3f us fused=%.3f us speedup=%.3fx "
              "paired_speedup=%.3fx[%.3f,%.3f] combined_bitdiff=%zu "
              "norm_diff=%zu norm_max=%g q8_byte_diff=%zu\n",
              rows, THREADS, base_us, fused_us, base_us / fused_us,
              paired_speedup, min_speedup, max_speedup,
              combined_mismatches, norm_mismatches, max_norm_error, q8_mismatches);

  HIP_CHECK(hipGraphExecDestroy(baseline.exec));
  HIP_CHECK(hipGraphDestroy(baseline.graph));
  HIP_CHECK(hipGraphExecDestroy(fused.exec));
  HIP_CHECK(hipGraphDestroy(fused.graph));
  HIP_CHECK(hipStreamDestroy(stream));
  HIP_CHECK(hipFree(d_res));
  HIP_CHECK(hipFree(d_block));
  HIP_CHECK(hipFree(d_inj));
  HIP_CHECK(hipFree(d_weight));
  HIP_CHECK(hipFree(d_combined_base));
  HIP_CHECK(hipFree(d_norm_base));
  HIP_CHECK(hipFree(d_combined_fused));
  HIP_CHECK(hipFree(d_norm_fused));
  HIP_CHECK(hipFree(d_q8_base));
  HIP_CHECK(hipFree(d_q8_fused));
}

int main(int argc, char** argv) {
  const int rows = argc > 1 ? std::atoi(argv[1]) : 1;
  const int repeats = argc > 2 ? std::atoi(argv[2]) : 500;
  const int trials = argc > 3 ? std::atoi(argv[3]) : 11;
  if (rows <= 0) return 2;
  hipDeviceProp_t prop{};
  HIP_CHECK(hipGetDeviceProperties(&prop, 0));
  std::printf("device=%s arch=%s rows=%d hidden=%d hc=%d repeats=%d trials=%d\n",
              prop.name, prop.gcnArchName, rows, kDim, kHc, repeats, trials);
  std::mt19937 rng(384028);
  std::normal_distribution<float> normal(0.0f, 0.5f);
  std::vector<half> residual((size_t)rows * kDim * kHc);
  std::vector<half> block((size_t)rows * kDim);
  std::vector<half> injection((size_t)rows * kHc);
  std::vector<half> weight(kDim);
  for (half& x : residual) x = __float2half(normal(rng));
  for (half& x : block) x = __float2half(normal(rng));
  for (half& x : injection) x = __float2half(normal(rng));
  for (half& x : weight) x = __float2half(normal(rng) * 0.1f);

  run_case<64>(rows, repeats, trials, residual, block, injection, weight);
  run_case<128>(rows, repeats, trials, residual, block, injection, weight);
  run_case<256>(rows, repeats, trials, residual, block, injection, weight);
  run_case<512>(rows, repeats, trials, residual, block, injection, weight);
  return 0;
}
