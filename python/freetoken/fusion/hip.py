"""Experimental native packed GEMV lowering with pointwise prologues and epilogues.

The generated kernel uses vendored ggml dequantizers and reuses each decoded
weight across up to four token rows. Unsupported graphs retain another backend.
Compilation is explicit and must finish before graph capture or serving.
The optional multi-row schedule prepares the rounded activation in a separate
HIP launch; single-row calls retain the inline prologue.
"""

from dataclasses import dataclass
import hashlib
import importlib.util
import math
from pathlib import Path

import torch

from .compile import Unsupported, partition
from .ir import IQ4_NL_VALUES, ROWS, WEIGHT_BYTES, Graph

_CPP = {"f16": "at::Half", "bf16": "at::BFloat16", "f32": "float"}
_TORCH = {"f16": torch.float16, "bf16": torch.bfloat16, "f32": torch.float32}


@dataclass
class _NativeKernel:
    warp_size: int = 32
    native: bool = True
    block_threads: int = 128


@dataclass
class HipGraph:
    graph: Graph
    module: object
    source: str
    inputs: list
    plan: object
    key: str
    built: list
    arch: str

    def __call__(self, tensors, configs=None):
        values = [tensors[n.attr['name']] for n in self.inputs]
        rows = next(t.shape[0] for n, t in zip(self.inputs, values) if ROWS in n.axes)
        if not 1 <= rows <= 4:
            raise Unsupported("native packed GEMV supports one to four rows")
        device = values[0].device
        if torch.cuda.get_device_properties(device).gcnArchName.split(':')[0] != self.arch:
            raise Unsupported("native GEMV must be compiled for the input GPU architecture")
        for n, t in zip(self.inputs, values):
            count = math.prod(self.graph.sizes[a] for a in n.axes if a != ROWS)
            if n.dtype in WEIGHT_BYTES:
                count = count // 32 * WEIGHT_BYTES[n.dtype]
            expected = (rows, count) if ROWS in n.axes else (t.shape[0], count // t.shape[0]) if t.ndim == 2 else (count,)
            if (not t.is_cuda or t.device != device or not t.is_contiguous() or tuple(t.shape) != expected
                    or t.dtype != (torch.uint8 if n.dtype in WEIGHT_BYTES else _TORCH[n.dtype])):
                raise ValueError(f"invalid native GEMV input {n.attr['name']}")
        return {next(iter(self.graph.outputs)): self.module.run(*values)}


def compile_hip(g: Graph, *, lanes: int = 32, outputs_per_block: int = 4, columns_per_lane: int = 4, global_activation: bool = False) -> HipGraph:
    """Compile one packed contraction plus supported pure pointwise work."""
    if not torch.version.hip:
        raise Unsupported("native packed backend requires ROCm")
    if lanes not in (16, 32, 64) or outputs_per_block not in (1, 2, 4, 8):
        raise Unsupported("native schedule needs 16/32/64 lanes and 1/2/4/8 outputs per block")
    if lanes > torch.cuda.get_device_properties(torch.cuda.current_device()).warp_size:
        raise Unsupported("native subgroup cannot span hardware waves")
    if columns_per_lane not in (1, 2, 4, 8):
        raise Unsupported("native column reuse needs 1/2/4/8 columns per lane")
    live = g.live()
    contracts = [n for n in live if n.op == "contract"]
    if len(contracts) != 1 or len(g.outputs) != 1:
        raise Unsupported("native packed lowering needs one contraction and one output")
    c, out = contracts[0], next(iter(g.outputs.values()))
    x, w = c.args
    if (w.dtype not in WEIGHT_BYTES or len(c.attr['over']) != 1 or len(w.axes) != 2
            or c.axes != (ROWS, w.axes[0]) or x.axes != (ROWS, w.axes[1]) or out.axes != c.axes
            or out.dtype not in _CPP):
        raise Unsupported("native packed lowering needs [rows,k] by [n,k]")
    kaxis, naxis = w.axes[1], w.axes[0]
    K, N = g.sizes[kaxis], g.sizes[naxis]
    inputs = [n for n in live if n.op == 'input']
    names = {n.id: f'p{i}' for i, n in enumerate(inputs)}

    def expr(n, index, acc=None):
        if n is c:
            if acc is None:
                raise Unsupported("recursive contraction")
            return acc
        if n.op == 'input':
            if n.dtype not in _CPP:
                raise Unsupported("packed data may only be the contraction weight")
            terms = []
            for i, axis in enumerate(n.axes):
                if axis not in index:
                    raise Unsupported(f"unbound native axis {axis}")
                stride = math.prod(g.sizes[a] for a in n.axes[i+1:])
                terms.append(f'({index[axis]}) * {stride}')
            return f'float({names[n.id]}[{" + ".join(terms) or "0"}])'
        if n.op == 'const':
            value = n.attr['value']
            if not math.isfinite(value):
                raise Unsupported("native constants must be finite")
            return f'{float(value)!r}f'
        if n.op == 'cast':
            return f'float({_CPP[n.dtype]}({expr(n.args[0], index, acc)}))'
        if n.op == 'slice':
            mapped = dict(index)
            mapped[n.attr['axis']] = f"({index[n.attr['new_axis']]}) + {n.attr['start']}"
            return expr(n.args[0], mapped, acc)
        if n.op == 'permute':
            return expr(n.args[0], index, acc)
        if n.op != 'pw':
            raise Unsupported(f"native packed backend does not lower {n.op}")
        a = [expr(v, index, acc) for v in n.args]
        fn = n.attr['fn']
        if fn in ('add', 'sub', 'mul', 'div'):
            return f'({a[0]} {dict(add="+", sub="-", mul="*", div="/")[fn]} {a[1]})'
        if fn == 'neg':
            return f'(-{a[0]})'
        if fn == 'sigmoid':
            return f'(1.0f / (1.0f + expf(-{a[0]})))'
        if fn == 'silu':
            return f'({a[0]} / (1.0f + expf(-{a[0]})))'
        if fn == 'gelu':
            return f'(0.5f * {a[0]} * (1.0f + erff(0.7071067811865476f * {a[0]})))'
        if fn == 'gelu_tanh':
            return f'(0.5f * {a[0]} * (1.0f + tanhf(0.7978845608028654f * ({a[0]} + 0.044715f * {a[0]} * {a[0]} * {a[0]}))))'
        if fn in ('exp', 'tanh', 'sqrt', 'abs', 'log', 'rsqrt'):
            return f'{dict(exp="expf", tanh="tanhf", sqrt="sqrtf", abs="fabsf", log="logf", rsqrt="rsqrtf")[fn]}({a[0]})'
        raise Unsupported(f"native pointwise operation {fn}")

    pair = w.dtype != 'q8_0'
    k0 = 'ib * 32 + lane' if pair else 'ib * 32 + 2 * lane'
    k1 = 'k0 + 16' if pair else 'k0 + 1'
    pro0 = expr(x, {ROWS: 'm', kaxis: 'k0', naxis: 'n'})
    pro1 = expr(x, {ROWS: 'm', kaxis: 'k1', naxis: 'n'})
    epi = expr(out, {ROWS: 'm', naxis: 'n'}, 'sums[m][c]')
    params = ', '.join(f'const {"uint8_t" if n.dtype in WEIGHT_BYTES else _CPP[n.dtype]}* {names[n.id]}' for n in inputs)
    tensor_params = ', '.join(f'torch::Tensor {names[n.id]}' for n in inputs)
    row_name = names[next(n.id for n in inputs if ROWS in n.axes)]
    output_type = _CPP[out.dtype]
    opaque_params = ', '.join(f'const void* a{i}' for i in range(len(inputs)))
    typed_args = ', '.join(f'static_cast<const {"uint8_t" if n.dtype in WEIGHT_BYTES else _CPP[n.dtype]}*>(a{i})' for i, n in enumerate(inputs))
    dequant_name = w.dtype + ("_q" if w.dtype == "iq4_nl" else "")
    source = f'''
#include "dequantize.cuh"
namespace at {{ using Half = half; using BFloat16 = __hip_bfloat16; }}
__global__ void prepare_activation({params}, {_CPP[x.dtype]}* activation, int M) {{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < M * {K}) {{
        int m = idx / {K}, k0 = idx % {K}, n = 0;
        activation[idx] = {_CPP[x.dtype]}({pro0});
    }}
}}
template<int M>
__global__ void generated({params}, {output_type}* y, const {_CPP[x.dtype]}* global_act) {{
    constexpr int C = M == 1 || (M == 2 && {str(global_activation).lower()}) ? 1 : {columns_per_lane};
    const int lane_id = threadIdx.x % {lanes};
    const int nbase = (blockIdx.x * {outputs_per_block} + threadIdx.x / {lanes}) * C;
    constexpr bool GLOBAL = M > 1 && {str(global_activation).lower()};
    if (nbase >= {N}) return;
    float sums[M][C] = {{}};
    for (int i = lane_id; i < {K // 2}; i += {lanes}) {{
        int ib = i / 16, lane = i % 16;
        int k0 = {k0}, k1 = {k1};
        const int n = nbase;
        float a[M], b[M];
        #pragma unroll
        for (int m = 0; m < M; ++m) {{
            if constexpr (GLOBAL) {{
                a[m] = float(global_act[m * {K} + k0]);
                b[m] = float(global_act[m * {K} + k1]);
            }} else {{
                a[m] = {pro0};
                b[m] = {pro1};
            }}
        }}
        #pragma unroll
        for (int c = 0; c < C; ++c) {{
            const int n = nbase + c;
            if (n < {N}) {{
                float2 weight;
                dequantize_{dequant_name}({names[w.id]}, n * {K // 32} + ib, {"lane" if pair else "2 * lane"}, weight);
                #pragma unroll
                for (int m = 0; m < M; ++m) {{
                    sums[m][c] = fmaf(a[m], weight.x, sums[m][c]);
                    sums[m][c] = fmaf(b[m], weight.y, sums[m][c]);
                }}
            }}
        }}
    }}
    #pragma unroll
    for (int step = {lanes // 2}; step; step /= 2) {{
        #pragma unroll
        for (int m = 0; m < M; ++m)
            #pragma unroll
            for (int c = 0; c < C; ++c) sums[m][c] += __shfl_down(sums[m][c], step, {lanes});
    }}
    if (lane_id == 0) {{
        #pragma unroll
        for (int c = 0; c < C; ++c) {{
            const int n = nbase + c;
            if (n < {N}) {{
                #pragma unroll
                for (int m = 0; m < M; ++m) y[m * {N} + n] = {output_type}({epi});
            }}
        }}
    }}
}}

void launch({opaque_params}, void* y, void* activation, int M, void* stream) {{
    if ({str(global_activation).lower()} && M > 1)
        prepare_activation<<<(M * {K} + 255) / 256, 256, 0, static_cast<hipStream_t>(stream)>>>({typed_args}, static_cast<{_CPP[x.dtype]}*>(activation), M);
    switch(M) {{
{chr(10).join(f'    case {m}: generated<{m}><<<{(N + outputs_per_block * (1 if m == 1 or (m == 2 and global_activation) else columns_per_lane) - 1) // (outputs_per_block * (1 if m == 1 or (m == 2 and global_activation) else columns_per_lane))}, {lanes * outputs_per_block}, 0, static_cast<hipStream_t>(stream)>>>({typed_args}, static_cast<{output_type}*>(y), static_cast<const {_CPP[x.dtype]}*>(activation)); break;' for m in range(1,5))}
    }}
}}

'''
    host = f'''
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
void launch({opaque_params}, void* y, void* activation, int M, void* stream);
torch::Tensor run({tensor_params}) {{
    c10::cuda::CUDAGuard guard({row_name}.device());
    auto y = torch::empty({{{row_name}.size(0), {N}}}, {row_name}.options().dtype({dict(f16='torch::kFloat16', bf16='torch::kBFloat16', f32='torch::kFloat32')[out.dtype]}));
    auto activation = torch::empty({{{row_name}.size(0) > 1 && {str(global_activation).lower()} ? {row_name}.size(0) * {K} : 0}}, {row_name}.options().dtype({dict(f16='torch::kFloat16', bf16='torch::kBFloat16', f32='torch::kFloat32')[x.dtype]}));
    launch({', '.join(names[n.id] + '.data_ptr()' for n in inputs)}, y.data_ptr(), activation.data_ptr(), {row_name}.size(0), reinterpret_cast<void*>(c10::cuda::getCurrentCUDAStream().stream()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}}
'''
    from torch.utils.cpp_extension import load_inline

    from freetoken.kernel import ggml
    from freetoken.kernel.utils import _pin_tvm_ffi_arch_ctx, _rocm_link_flags

    root = Path(ggml.__file__).resolve().parent / 'csrc/ggml'
    vendor = (root / 'ggml-cuda/dequantize.cuh').read_text()
    marker = f'static __device__ __forceinline__ void dequantize_{dequant_name}('
    begin = vendor.index(marker)
    body = vendor.index('{', begin)
    end, depth = body + 1, 1
    while depth:
        depth += (vendor[end] == '{') - (vendor[end] == '}')
        end += 1
    # Import just the block declarations and selected vendored dequantizer;
    # ggml's full CUDA header also pulls in unrelated BLAS development headers.
    declarations = (root / 'src/ggml-common.h').read_text()
    table = ""
    dequantizer = vendor[begin:end]
    if w.dtype == 'iq4_nl':
        # Constant byte packs avoid indexed device-memory loads for the codebook.
        packed = [sum((v & 255) << (8 * j) for j, v in enumerate(IQ4_NL_VALUES[i:i+4])) for i in range(0, 16, 4)]
        table = ("__device__ __forceinline__ int iq4_value(int i) {\n"
                 f"unsigned int bits = i < 4 ? {packed[0]}u : i < 8 ? {packed[1]}u : i < 12 ? {packed[2]}u : {packed[3]}u;\n"
                 "return int(int8_t(bits >> ((i & 3) * 8)));\n}\n")
        dequantizer = dequantizer.replace('kvalues_iq4nl[vui & 0xF]', 'iq4_value(vui & 0xF)').replace('kvalues_iq4nl[vui >> 4]', 'iq4_value(vui >> 4)')
    prefix = ('#undef __HIP_NO_HALF_CONVERSIONS__\n#undef __HIP_NO_HALF_OPERATORS__\n'
              '#include <hip/hip_runtime.h>\n#include <hip/hip_bf16.h>\n#include <cstring>\n'
              '#define GGML_COMMON_DECL_HIP\n' + declarations + '\n' + table + dequantizer)
    source = source.replace('#include "dequantize.cuh"', prefix)
    arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(':')[0]
    name = 'ft_native_' + hashlib.sha256((host + source + arch).encode()).hexdigest()[:16]
    sdk = importlib.util.find_spec('_rocm_sdk_core')
    includes = [str(Path(p) / 'include') for p in sdk.submodule_search_locations] if sdk and sdk.submodule_search_locations else []
    with _pin_tvm_ffi_arch_ctx([arch], 'PYTORCH_ROCM_ARCH'):
        module = load_inline(name, cpp_sources=host, cuda_sources=source, functions=['run'],
                             extra_include_paths=includes, extra_ldflags=_rocm_link_flags(),
                             extra_cuda_cflags=['-O3', '-DGGML_USE_HIP', f'--offload-arch={arch}'],
                             with_cuda=True, no_implicit_headers=True)
    warp_size = torch.cuda.get_device_properties(torch.cuda.current_device()).warp_size
    return HipGraph(g, module, source, inputs, partition(g), name, [_NativeKernel(warp_size, block_threads=lanes * outputs_per_block)], arch)
