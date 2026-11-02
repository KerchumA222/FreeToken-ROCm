"""A/B FreeToken's production QSA TurboQuant decode kernels on HIP.

This deliberately bypasses PyTorch and the model wrapper: it launches the exact
partial-attention and split-merge Triton kernels, with realistic Flash-Next shapes,
through Triton's HIPLauncher. Results are kernel-only, not model tokens/second.
"""

from __future__ import annotations

import argparse
import ctypes
import statistics

import numpy as np
from triton.backends.amd.driver import HIPLauncher, HIPUtils
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, compile

from freetoken.kernel.triton.turboquant import gaussian_centroids
from freetoken.kernel.triton.qsa.attend import (
    _qsa_merge_splitk_kernel,
    _qsa_sparse_paged_gqa_splitk_kernel,
)


HIP_MEMCPY_HOST_TO_DEVICE = 1
HIP_MEMCPY_DEVICE_TO_HOST = 2
ROWS, QUERY_HEADS, KV_HEADS, HEAD_DIM, PAGE_SIZE = 1, 24, 2, 256, 64
GROUP_SIZE = QUERY_HEADS // KV_HEADS
BLOCK_M, BLOCK_N, SPLITS = 16, 16, 64


class Hip:
    def __init__(self):
        self.lib = ctypes.CDLL("libamdhip64.so")
        self.utils = HIPUtils()
        for name, argtypes in {
            "hipInit": [ctypes.c_uint],
            "hipGetDeviceCount": [ctypes.POINTER(ctypes.c_int)],
            "hipSetDevice": [ctypes.c_int],
            "hipMalloc": [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t],
            "hipFree": [ctypes.c_void_p],
            "hipModuleUnload": [ctypes.c_void_p],
            "hipMemcpy": [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int],
            "hipStreamCreate": [ctypes.POINTER(ctypes.c_void_p)],
            "hipStreamDestroy": [ctypes.c_void_p],
            "hipStreamSynchronize": [ctypes.c_void_p],
            "hipStreamBeginCapture": [ctypes.c_void_p, ctypes.c_int],
            "hipStreamEndCapture": [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)],
            "hipGraphInstantiate": [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
                                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t],
            "hipGraphDestroy": [ctypes.c_void_p],
            "hipGraphExecDestroy": [ctypes.c_void_p],
            "hipGraphLaunch": [ctypes.c_void_p, ctypes.c_void_p],
            "hipEventCreate": [ctypes.POINTER(ctypes.c_void_p)],
            "hipEventDestroy": [ctypes.c_void_p],
            "hipEventRecord": [ctypes.c_void_p, ctypes.c_void_p],
            "hipEventSynchronize": [ctypes.c_void_p],
            "hipEventElapsedTime": [ctypes.POINTER(ctypes.c_float), ctypes.c_void_p,
                                    ctypes.c_void_p],
            "hipDeviceSynchronize": [],
        }.items():
            function = getattr(self.lib, name)
            function.argtypes = argtypes
            function.restype = ctypes.c_int
        self.check(self.lib.hipInit(0), "hipInit")
        count = ctypes.c_int()
        self.check(self.lib.hipGetDeviceCount(ctypes.byref(count)), "hipGetDeviceCount")
        if count.value < 1:
            raise RuntimeError("HIP found no devices")
        self.check(self.lib.hipSetDevice(0), "hipSetDevice")

    @staticmethod
    def check(status, operation):
        if status != 0:
            raise RuntimeError(f"{operation} failed with HIP status {status}")

    def alloc(self, nbytes):
        pointer = ctypes.c_void_p()
        self.check(self.lib.hipMalloc(ctypes.byref(pointer), nbytes), "hipMalloc")
        return pointer

    def copy_to(self, destination, source):
        self.check(self.lib.hipMemcpy(destination, ctypes.c_void_p(source.ctypes.data),
                                      source.nbytes, HIP_MEMCPY_HOST_TO_DEVICE), "H2D copy")

    def copy_from(self, destination, source):
        self.check(self.lib.hipMemcpy(ctypes.c_void_p(destination.ctypes.data), source,
                                      destination.nbytes, HIP_MEMCPY_DEVICE_TO_HOST), "D2H copy")

    def load(self, kernel):
        kernel._run = HIPLauncher(kernel.src, kernel.metadata)
        module, function, registers, spills, max_threads = self.utils.load_binary(
            kernel.name, kernel.kernel, kernel.metadata.shared, 0
        )
        kernel.function = function
        kernel.runtime_resources = (registers, spills, max_threads)
        return module

    def launch(self, kernel, grid, stream, arguments):
        kernel.run(*grid, stream, kernel.function, kernel.packed_metadata,
                   None, None, None, *arguments)

    def capture(self, stream, launches, repeats):
        graph, executable = ctypes.c_void_p(), ctypes.c_void_p()
        self.check(self.lib.hipStreamBeginCapture(stream, 0), "begin graph capture")
        for _ in range(repeats):
            for kernel, grid, arguments in launches:
                self.launch(kernel, grid, stream.value, arguments)
        self.check(self.lib.hipStreamEndCapture(stream, ctypes.byref(graph)), "end graph capture")
        self.check(self.lib.hipGraphInstantiate(ctypes.byref(executable), graph, None, None, 0),
                   "instantiate graph")
        return graph, executable


def compile_kernel(kernel, pointer_types, constants, warps, stages):
    constexpr_names = set(constants)
    signature = {}
    for name in kernel.arg_names:
        if name in constexpr_names:
            continue
        signature[name] = pointer_types.get(name, "i32")
    source = ASTSource(kernel, signature=signature, constexprs=constants)
    return compile(source, target=GPUTarget("hip", "gfx1100", 32),
                   options={"num_warps": warps, "num_stages": stages})


def pack_arguments(kernel, pointers, scalars, constants):
    constexpr_names = set(constants)
    return [pointers[name].value if name in pointers else int(scalars[name])
            for name in kernel.arg_names if name not in constexpr_names]


def build_inputs(hip, context, topk, seed):
    pages = (context + PAGE_SIZE - 1) // PAGE_SIZE
    if not 0 < topk <= context:
        raise ValueError("topk must be positive and no larger than context")
    rng = np.random.default_rng(seed)
    packed_shape = (pages, PAGE_SIZE, KV_HEADS, HEAD_DIM // 2)
    metadata_shape = (pages, PAGE_SIZE, KV_HEADS)
    host = {
        "q": (rng.standard_normal((ROWS, QUERY_HEADS, HEAD_DIM)) * 0.15).astype(np.float16),
        "k": rng.integers(0, 256, packed_shape, dtype=np.uint8),
        "v": rng.integers(0, 256, packed_shape, dtype=np.uint8),
        "knorm": rng.uniform(0.2, 1.0, metadata_shape).astype(np.float16),
        "vscale": rng.uniform(0.001, 0.02, metadata_shape).astype(np.float16),
        "vzero": rng.normal(0, 0.1, metadata_shape).astype(np.float16),
        "centroids": gaussian_centroids(HEAD_DIM)[0].numpy().copy(),
        "indices": rng.choice(context, topk, replace=False).astype(np.int32)[None, :],
        "positions": np.asarray([context - 1], dtype=np.int32),
        "seq_lens": np.asarray([context], dtype=np.int32),
        "table": np.arange(pages, dtype=np.int32)[None, :],
        "request": np.zeros(ROWS, dtype=np.int32),
    }
    device = {name: hip.alloc(value.nbytes) for name, value in host.items()}
    for name, value in host.items():
        hip.copy_to(device[name], value)
    device["partial"] = hip.alloc(SPLITS * ROWS * QUERY_HEADS * HEAD_DIM * 4)
    device["lse"] = hip.alloc(SPLITS * ROWS * QUERY_HEADS * 4)
    device["out"] = hip.alloc(ROWS * QUERY_HEADS * HEAD_DIM * 2)
    return host, device, pages


def cpu_qsa_reference(host):
    """Mirror expanded-index TurboQuant decode and split attention on the CPU."""
    q = host["q"]
    indices = host["indices"][0].astype(np.int64)
    page_width = host["table"].shape[1]
    logical_pages = np.maximum(indices, 0) // PAGE_SIZE
    offsets = np.maximum(indices, 0) % PAGE_SIZE
    safe_pages = np.minimum(logical_pages, page_width - 1)
    physical_pages = host["table"][0, safe_pages].astype(np.int64)
    valid = ((indices >= 0) & (logical_pages < page_width)
             & (physical_pages >= 0) & (physical_pages < host["k"].shape[0]))
    output = np.zeros(q.shape, dtype=np.float16)
    if not np.any(valid):
        return output

    physical_pages = physical_pages[valid]
    offsets = offsets[valid]
    centroid = host["centroids"].astype(np.float32)
    dim = np.arange(HEAD_DIM)
    byte_offsets = dim // 2
    shifts = (dim % 2) * 4
    softmax_scale_log2 = (HEAD_DIM ** -0.5) * np.float32(1.4426950408889634)
    for kv_head in range(KV_HEADS):
        packed_k = host["k"][physical_pages, offsets, kv_head, :]
        packed_v = host["v"][physical_pages, offsets, kv_head, :]
        key_codes = ((packed_k[:, byte_offsets] >> shifts[None, :]) & 15).astype(np.int64)
        value_codes = ((packed_v[:, byte_offsets] >> shifts[None, :]) & 15).astype(np.float32)
        key_scale = host["knorm"][physical_pages, offsets, kv_head].astype(np.float32)
        value_scale = host["vscale"][physical_pages, offsets, kv_head].astype(np.float32)
        value_zero = host["vzero"][physical_pages, offsets, kv_head].astype(np.float32)
        keys = (centroid[key_codes] * key_scale[:, None]).astype(np.float16)
        values = (value_codes * value_scale[:, None] + value_zero[:, None]).astype(np.float16)

        for head in range(kv_head * GROUP_SIZE, (kv_head + 1) * GROUP_SIZE):
            query = q[0, head].astype(np.float32)
            scores = (keys.astype(np.float32) @ query) * softmax_scale_log2
            scores -= np.max(scores)
            probabilities = np.exp2(scores).astype(np.float32)
            probabilities /= np.sum(probabilities, dtype=np.float32)
            probabilities = probabilities.astype(np.float16).astype(np.float32)
            output[0, head] = probabilities @ values.astype(np.float32)
    return output


def check_cpu_oracle_addressing():
    """Exercise page boundaries, page remapping, duplicate and invalid indices."""
    packed_shape = (2, PAGE_SIZE, KV_HEADS, HEAD_DIM // 2)
    metadata_shape = (2, PAGE_SIZE, KV_HEADS)
    packed_v = np.zeros(packed_shape, dtype=np.uint8)
    packed_v[1, 63, 0, :] = 0x33
    packed_v[0, 0, 0, :] = 0x99
    packed_v[1, 63, 1, :] = 0x55
    packed_v[0, 0, 1, :] = 0xDD
    host = {
        "q": np.zeros((ROWS, QUERY_HEADS, HEAD_DIM), dtype=np.float16),
        "k": np.zeros(packed_shape, dtype=np.uint8),
        "v": packed_v,
        "knorm": np.ones(metadata_shape, dtype=np.float16),
        "vscale": np.ones(metadata_shape, dtype=np.float16),
        "vzero": np.zeros(metadata_shape, dtype=np.float16),
        "centroids": gaussian_centroids(HEAD_DIM)[0].numpy().copy(),
        "indices": np.asarray([[63, 64, -1, 63]], dtype=np.int32),
        "table": np.asarray([[1, 0]], dtype=np.int32),
    }
    output = cpu_qsa_reference(host)
    expected = (5.0, 23.0 / 3.0)
    observed = (float(output[0, 0, 0]), float(output[0, GROUP_SIZE, 0]))
    if not np.allclose(observed, expected, rtol=5e-3, atol=5e-3):
        raise RuntimeError(f"CPU QSA oracle addressing check failed: {observed} != {expected}")
    return observed


def kernel_specs(pages, topk):
    num_tiles = (topk + BLOCK_N - 1) // BLOCK_N
    partial_constants = {
        "TOPK": topk,
        "TOPK_BLOCKS": topk,
        "COMPRESS_RATIO": 1,
        "COMPRESSED_BLOCKS": False,
        "PAGE_SIZE": PAGE_SIZE,
        "PAGE_TABLE_WIDTH": pages,
        "GROUP_SIZE": GROUP_SIZE,
        "HEAD_DIM": HEAD_DIM,
        "NUM_QUERY_HEADS": QUERY_HEADS,
        "NUM_SPLITS": SPLITS,
        "NUM_TILES": num_tiles,
        "BLOCK_M": BLOCK_M,
        "BLOCK_N": BLOCK_N,
        "TURBOQUANT": True,
        "KNORMS_ARE_SCALE": True,
    }
    pointer_types = {
        "q_ptr": "*fp16", "k_cache_ptr": "*u8", "v_cache_ptr": "*u8",
        "k_norm_ptr": "*fp16", "v_scale_ptr": "*fp16", "v_zero_ptr": "*fp16",
        "centroids_ptr": "*fp32", "indices_ptr": "*i32",
        "query_positions_ptr": "*i32", "seq_lens_ptr": "*i32",
        "block_table_ptr": "*i32", "token_to_req_ptr": "*i32",
        "partial_output_ptr": "*fp32", "partial_lse_ptr": "*fp32",
        "output_ptr": "*fp16",
    }
    merge_constants = {
        "HEAD_DIM": HEAD_DIM, "NUM_QUERY_HEADS": QUERY_HEADS,
        "NUM_SPLITS": SPLITS, "BLOCK_SPLITS": SPLITS,
    }
    merge_types = {"partial_output_ptr": "*fp32", "partial_lse_ptr": "*fp32",
                   "output_ptr": "*fp16"}
    return partial_constants, pointer_types, merge_constants, merge_types


def make_launches(hip, device, pages, topk, warps, stages):
    partial_constants, pointer_types, merge_constants, merge_types = kernel_specs(pages, topk)
    partial = compile_kernel(_qsa_sparse_paged_gqa_splitk_kernel, pointer_types,
                             partial_constants, warps, stages)
    merge = compile_kernel(_qsa_merge_splitk_kernel, merge_types, merge_constants, 2, 1)
    modules = [hip.load(partial), hip.load(merge)]

    pointers = {
        "q_ptr": device["q"], "k_cache_ptr": device["k"], "v_cache_ptr": device["v"],
        "k_norm_ptr": device["knorm"], "v_scale_ptr": device["vscale"],
        "v_zero_ptr": device["vzero"], "centroids_ptr": device["centroids"],
        "indices_ptr": device["indices"], "query_positions_ptr": device["positions"],
        "seq_lens_ptr": device["seq_lens"], "block_table_ptr": device["table"],
        "token_to_req_ptr": device["request"], "partial_output_ptr": device["partial"],
        "partial_lse_ptr": device["lse"], "output_ptr": device["out"],
    }
    scalars = {
        "stride_q_row": QUERY_HEADS * HEAD_DIM, "stride_q_head": HEAD_DIM,
        "stride_k_block": PAGE_SIZE * KV_HEADS * (HEAD_DIM // 2),
        "stride_k_token": KV_HEADS * (HEAD_DIM // 2), "stride_k_head": HEAD_DIM // 2,
        "stride_v_block": PAGE_SIZE * KV_HEADS * (HEAD_DIM // 2),
        "stride_v_token": KV_HEADS * (HEAD_DIM // 2), "stride_v_head": HEAD_DIM // 2,
        "stride_kn_block": PAGE_SIZE * KV_HEADS, "stride_kn_token": KV_HEADS,
        "stride_kn_head": 1, "stride_vs_block": PAGE_SIZE * KV_HEADS,
        "stride_vs_token": KV_HEADS, "stride_vs_head": 1,
        "stride_indices_row": topk, "stride_table_req": pages,
        "stride_output_row": QUERY_HEADS * HEAD_DIM, "stride_output_head": HEAD_DIM,
        "num_rows": ROWS, "num_cache_blocks": pages, "num_requests": ROWS,
    }
    partial_args = pack_arguments(_qsa_sparse_paged_gqa_splitk_kernel, pointers,
                                  scalars, partial_constants)
    merge_ptrs = {"partial_output_ptr": device["partial"],
                  "partial_lse_ptr": device["lse"], "output_ptr": device["out"]}
    merge_scalars = {"stride_output_row": QUERY_HEADS * HEAD_DIM,
                     "stride_output_head": HEAD_DIM, "num_rows": ROWS}
    merge_args = pack_arguments(_qsa_merge_splitk_kernel, merge_ptrs,
                                merge_scalars, merge_constants)
    return modules, [(partial, (ROWS, KV_HEADS, SPLITS), partial_args),
                     (merge, (ROWS, QUERY_HEADS, 1), merge_args)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contexts", type=int, nargs="+", default=[32768, 131072])
    parser.add_argument("--topk", type=int, default=8195,
                        help="expanded QSA selection width; default budget 8192 + ratio-4 tail")
    parser.add_argument("--repeats", type=int, default=150)
    parser.add_argument("--trials", type=int, default=9)
    parser.add_argument("--seed", type=int, default=20261006)
    parser.add_argument("--compile-only", action="store_true",
                        help="compile gfx1100 variants without initializing HIP")
    args = parser.parse_args()

    candidates = [("default-4w-2s", 4, 2), ("1stage-4w", 4, 1), ("1stage-2w", 2, 1)]
    if args.compile_only:
        oracle_values = check_cpu_oracle_addressing()
        print(f"CPU oracle addressing check: {oracle_values}")
        for context in args.contexts:
            pages = (context + PAGE_SIZE - 1) // PAGE_SIZE
            partial_constants, pointer_types, merge_constants, merge_types = kernel_specs(
                pages, args.topk
            )
            print(f"compile context={context} topk={args.topk} pages={pages}")
            for name, warps, stages in candidates:
                compiled = compile_kernel(_qsa_sparse_paged_gqa_splitk_kernel,
                                          pointer_types, partial_constants, warps, stages)
                HIPLauncher(compiled.src, compiled.metadata)
                packed = pack_arguments(
                    _qsa_sparse_paged_gqa_splitk_kernel,
                    {arg: ctypes.c_void_p(1) for arg in pointer_types},
                    {arg: 1 for arg in _qsa_sparse_paged_gqa_splitk_kernel.arg_names
                     if arg not in pointer_types and arg not in partial_constants},
                    partial_constants,
                )
                if len(packed) != len(compiled.src.signature):
                    raise RuntimeError("partial-kernel runtime argument count mismatch")
                metadata = compiled.metadata
                print(f"  {name}: warps={metadata.num_warps} stages={metadata.num_stages} "
                      f"shared={metadata.shared}B launcher=ok args={len(packed)}")
        _, _, merge_constants, merge_types = kernel_specs(1, args.topk)
        merge = compile_kernel(_qsa_merge_splitk_kernel, merge_types, merge_constants, 2, 1)
        HIPLauncher(merge.src, merge.metadata)
        merge_packed = pack_arguments(
            _qsa_merge_splitk_kernel,
            {arg: ctypes.c_void_p(1) for arg in merge_types},
            {arg: 1 for arg in _qsa_merge_splitk_kernel.arg_names
             if arg not in merge_types and arg not in merge_constants},
            merge_constants,
        )
        if len(merge_packed) != len(merge.src.signature):
            raise RuntimeError("merge-kernel runtime argument count mismatch")
        print(f"merge: warps={merge.metadata.num_warps} stages={merge.metadata.num_stages} "
              f"shared={merge.metadata.shared}B launcher=ok args={len(merge_packed)}")
        return

    hip = Hip()
    props = hip.utils.get_device_properties(0)
    if props["arch"] != "gfx1100":
        raise RuntimeError(f"expected gfx1100, found {props['arch']}")
    print(f"device={props['arch']} wave={props['warpSize']} topk={args.topk}")
    for context in args.contexts:
        host, device, pages = build_inputs(hip, context, args.topk, args.seed)
        modules, launches = {}, {}
        graphs, executables = [], []
        stream = ctypes.c_void_p()
        start, stop = ctypes.c_void_p(), ctypes.c_void_p()
        hip.check(hip.lib.hipStreamCreate(ctypes.byref(stream)), "hipStreamCreate")
        try:
            for name, warps, stages in candidates:
                module_pair, launch_pair = make_launches(
                    hip, device, pages, args.topk, warps, stages
                )
                modules[name], launches[name] = module_pair, launch_pair
                graph, executable = hip.capture(stream, launch_pair, args.repeats)
                graphs.append(graph)
                executables.append(executable)
            for executable in executables:
                for _ in range(3):
                    hip.check(hip.lib.hipGraphLaunch(executable, stream), "warmup graph")
            hip.check(hip.lib.hipStreamSynchronize(stream), "warmup sync")
            hip.check(hip.lib.hipGraphLaunch(executables[0], stream), "baseline reference graph")
            hip.check(hip.lib.hipStreamSynchronize(stream), "baseline reference sync")
            reference = np.empty((ROWS, QUERY_HEADS, HEAD_DIM), dtype=np.float16)
            hip.copy_from(reference, device["out"])
            if not np.isfinite(reference).all():
                raise RuntimeError("baseline produced non-finite output")
            oracle = cpu_qsa_reference(host)
            oracle_error = np.abs(reference.astype(np.float32) - oracle.astype(np.float32))
            oracle_close = np.allclose(reference, oracle, rtol=5e-3, atol=5e-3)
            print(f"  CPU oracle: max_abs={oracle_error.max():.6g}, "
                  f"rms={np.sqrt(np.mean(oracle_error**2)):.6g}, parity={oracle_close}")
            if not oracle_close:
                raise RuntimeError("default QSA kernel failed CPU oracle parity")
            hip.check(hip.lib.hipEventCreate(ctypes.byref(start)), "hipEventCreate start")
            hip.check(hip.lib.hipEventCreate(ctypes.byref(stop)), "hipEventCreate stop")
            results = {name: [] for name, _, _ in candidates}
            for trial in range(args.trials):
                order = range(len(candidates)) if trial % 2 == 0 else range(len(candidates)-1, -1, -1)
                for idx in order:
                    name = candidates[idx][0]
                    hip.check(hip.lib.hipEventRecord(start, stream), "record start")
                    hip.check(hip.lib.hipGraphLaunch(executables[idx], stream), "graph launch")
                    hip.check(hip.lib.hipEventRecord(stop, stream), "record stop")
                    hip.check(hip.lib.hipEventSynchronize(stop), "event sync")
                    elapsed_ms = ctypes.c_float()
                    hip.check(hip.lib.hipEventElapsedTime(ctypes.byref(elapsed_ms), start, stop),
                              "event elapsed")
                    results[name].append(elapsed_ms.value * 1000.0 / args.repeats)
            print(f"context={context} pages={pages}")
            medians = {name: statistics.median(samples) for name, samples in results.items()}
            for idx, (name, warps, stages) in enumerate(candidates):
                hip.check(hip.lib.hipGraphLaunch(executables[idx], stream), "parity graph")
                hip.check(hip.lib.hipStreamSynchronize(stream), "parity sync")
                output = np.empty_like(reference)
                hip.copy_from(output, device["out"])
                error = np.abs(output.astype(np.float32) - reference.astype(np.float32))
                speedup = medians[candidates[0][0]] / medians[name]
                close = np.allclose(output, reference, rtol=2e-3, atol=2e-3)
                print(f"  {name}: {medians[name]:.3f} us ({speedup:.3f}x), "
                      f"max_abs={error.max():.6g}, rms={np.sqrt(np.mean(error**2)):.6g}, "
                      f"finite={np.isfinite(output).all()}, parity={close}")
                if not np.isfinite(output).all() or not close:
                    raise RuntimeError(f"{name} failed output parity against default kernel")
            del host
        finally:
            if stop.value:
                hip.lib.hipEventDestroy(stop)
            if start.value:
                hip.lib.hipEventDestroy(start)
            for executable in executables:
                hip.lib.hipGraphExecDestroy(executable)
            for graph in graphs:
                hip.lib.hipGraphDestroy(graph)
            hip.lib.hipStreamDestroy(stream)
            for module_pair in modules.values():
                for module in module_pair:
                    hip.lib.hipModuleUnload(module)
            for pointer in device.values():
                hip.lib.hipFree(pointer)


if __name__ == "__main__":
    main()
