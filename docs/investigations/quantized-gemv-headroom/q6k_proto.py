"""Prototype: a Q6_K GEMV that decodes each weight once and applies it to every token row, against ggml's vector kernel."""
import hashlib, importlib.util, sys
from pathlib import Path
import torch
from torch.utils.cpp_extension import load_inline
from freetoken.fusion import tune
from freetoken.kernel import ggml
from freetoken.kernel.utils import _pin_tvm_ffi_arch_ctx, _rocm_link_flags
from freetoken.layers.quantization.ggml_types import pad_rows, row_bytes

THREADS = int(sys.argv[1]) if len(sys.argv) > 1 else 64
CUDA = r'''
#include <hip/hip_runtime.h>
#include <cstdint>
static __device__ __forceinline__ int ld32(const uint8_t* p) { int v; __builtin_memcpy(&v, p, 4); return v; }
static __device__ __forceinline__ int vsub4(int a, int b) {
    const unsigned H = 0x80808080u;
    return (int)((((unsigned)a | H) - ((unsigned)b & ~H)) ^ (((unsigned)a ^ ~(unsigned)b) & H));
}
// Q6_K weights against q8_1 activations, as ggml's vec_dot_q6_K_q8_1, but each weight word is unpacked once and then applied to
// every token row.
template <int M>
__global__ void q6k_gemv(const uint8_t* __restrict__ w, const uint8_t* __restrict__ xq, _Float16* __restrict__ y, int N, int K, int xq_stride) {
    const int n = blockIdx.x;
    const int iqs = threadIdx.x & 31;
    const int part = threadIdx.x >> 5, parts = blockDim.x >> 5;
    const int nb = K / 256;
    const uint8_t* row = w + (size_t)n * nb * 210;
    const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
    const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
    const int vh_shift = 2 * ((iqs % 16) / 8);
    float s[M];
    for (int m = 0; m < M; ++m) s[m] = 0.f;
    for (int kbx = part; kbx < nb; kbx += parts) {
        const uint8_t* b = row + kbx * 210;
        const int vl = ld32(b + 4 * iqs);
        const int vh = ld32(b + 128 + 4 * (8 * (iqs / 16) + iqs % 8)) >> vh_shift;
        const int8_t* sc = (const int8_t*)(b + 192 + scale_offset);
        _Float16 dh; __builtin_memcpy(&dh, b + 208, 2);
        const float d = (float)dh;
        const int v0 = vsub4((vl & 0x0F0F0F0F) | ((vh << 4) & 0x30303030), 0x20202020);
        const int v1 = vsub4(((vl >> 4) & 0x0F0F0F0F) | (((vh >> 4) << 4) & 0x30303030), 0x20202020);
        const float f0 = d * sc[0], f1 = d * sc[4];
        const int kby = kbx * 8 + bq8_offset;
        for (int m = 0; m < M; ++m) {
            const uint8_t* q = xq + (size_t)m * xq_stride + (size_t)kby * 36;
            _Float16 d0, d1; __builtin_memcpy(&d0, q, 2); __builtin_memcpy(&d1, q + 72, 2);
            const int u0 = ld32(q + 4 + 4 * (iqs % 8)), u1 = ld32(q + 72 + 4 + 4 * (iqs % 8));
            s[m] += f0 * (float)d0 * (float)__builtin_amdgcn_sdot4(v0, u0, 0, false) + f1 * (float)d1 * (float)__builtin_amdgcn_sdot4(v1, u1, 0, false);
        }
    }
    __shared__ float sh[M][256];
    for (int m = 0; m < M; ++m) sh[m][threadIdx.x] = s[m];
    __syncthreads();
    for (int step = blockDim.x >> 1; step; step >>= 1) {
        if (threadIdx.x < step)
            for (int m = 0; m < M; ++m) sh[m][threadIdx.x] += sh[m][threadIdx.x + step];
        __syncthreads();
    }
    if (threadIdx.x == 0)
        for (int m = 0; m < M; ++m) y[(size_t)m * N + n] = (_Float16)sh[m][0];
}
void launch(const void* w, const void* x, void* y, int N, int K, int M, int xq_stride, int threads, void* stream) {
    auto st = static_cast<hipStream_t>(stream);
    auto W = static_cast<const uint8_t*>(w); auto X = static_cast<const uint8_t*>(x); auto Y = static_cast<_Float16*>(y);
    if (M == 1) { q6k_gemv<1><<<N, threads, 0, st>>>(W, X, Y, N, K, xq_stride); }
    else if (M == 2) { q6k_gemv<2><<<N, threads, 0, st>>>(W, X, Y, N, K, xq_stride); }
    else if (M == 3) { q6k_gemv<3><<<N, threads, 0, st>>>(W, X, Y, N, K, xq_stride); }
    else { q6k_gemv<4><<<N, threads, 0, st>>>(W, X, Y, N, K, xq_stride); }
}
'''
HOST = r'''
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
void launch(const void* w, const void* x, void* y, int N, int K, int M, int xq_stride, int threads, void* stream);
void run(torch::Tensor w, torch::Tensor xq, torch::Tensor y, int K, int threads) {
    c10::cuda::CUDAGuard guard(xq.device());
    launch(w.data_ptr(), xq.data_ptr(), y.data_ptr(), y.size(1), K, xq.size(0), xq.size(1), threads,
           reinterpret_cast<void*>(c10::cuda::getCurrentCUDAStream().stream()));
}
'''
arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
sdk = importlib.util.find_spec("_rocm_sdk_core")
inc = [str(Path(p) / "include") for p in sdk.submodule_search_locations]
with _pin_tvm_ffi_arch_ctx([arch], "PYTORCH_ROCM_ARCH"):
    mod = load_inline("ft_q6k_proto_" + hashlib.sha256((CUDA + HOST).encode()).hexdigest()[:12], cpp_sources=HOST, cuda_sources=CUDA,
                      functions=["run"], extra_include_paths=inc, extra_ldflags=_rocm_link_flags(),
                      extra_cuda_cflags=["-O3", f"--offload-arch={arch}"], with_cuda=True, no_implicit_headers=True)
T, COPIES = 14, 12
torch.manual_seed(0)
for name, (n, k) in {"attn_qkv 2560->10240": (10240, 2560), "ssm_out 6144->2560": (2560, 6144), "attn_gate 2560->6144": (6144, 2560),
                     "shexp 2560->640": (640, 2560)}.items():
    rb = row_bytes(T, k)
    ws = []
    for _ in range(COPIES):
        w = torch.randint(0, 256, (n + pad_rows(T, k), rb), dtype=torch.uint8, device="cuda")
        blocks = w[:n].view(n, k // 256, 210)
        blocks[..., 208:210] = torch.full((n, k // 256, 1), 0.001, dtype=torch.float16, device="cuda").view(torch.uint8)
        w[n:] = 0
        ws.append(w)
    dense = ggml.dequantize(ws[0][:n].contiguous(), T, k, torch.float32)
    for rows in (1, 2, 4):
        x = torch.randn(rows, k, device="cuda", dtype=torch.float16)
        xq = ggml.quantize_q8_1(x)
        outs = [torch.empty(rows, n, device="cuda", dtype=torch.float16) for _ in ws]
        want = x.float() @ dense.t()
        lib = ggml.mul_mat(ws[0][:n], T, x, xq=xq).float()
        line = f"{name:22s} rows={rows}: "
        lib_us = tune.time_us(lambda: [ggml.mul_mat(w[:n], T, x, out=o, xq=xq) for w, o in zip(ws, outs)]) / COPIES
        line += f"ggml {lib_us:6.1f} us (rel err {float((lib - want).norm() / want.norm()):.1e})"
        for threads in (32, 64, 128, 256):
            mod.run(ws[0], xq, outs[0], k, threads)
            same = float((outs[0].float() == lib).float().mean())
            us = tune.time_us(lambda: [mod.run(w, xq, o, k, threads) for w, o in zip(ws, outs)]) / COPIES
            line += f" | {threads}t {us:6.1f} us {lib_us / us:.2f}x (same {same:.4f})"
        print(line, flush=True)
