"""A/B FreeToken's grouped-MoE SwiGLU Triton layouts through HIPLauncher.

This uses raw HIP allocations because the WSL PyTorch build may be CPU-only.
Run from the repository root under WSL with ROCm and Triton installed.
"""

from __future__ import annotations

import argparse
import ctypes
import statistics

import numpy as np
from triton.backends.amd.driver import HIPLauncher, HIPUtils
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, compile

from freetoken.kernel.triton.moe_prefill import (
    _silu_mul_t_kernel,
    _silu_mul_t_store_kernel,
)


class Hip:
    H2D = 1
    D2H = 2

    def __init__(self):
        self.lib = ctypes.CDLL("libamdhip64.so")
        self.utils = HIPUtils()
        for name, types in {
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
            fn = getattr(self.lib, name)
            fn.argtypes = types
            fn.restype = ctypes.c_int
        self.check(self.lib.hipInit(0), "hipInit")
        count = ctypes.c_int()
        self.check(self.lib.hipGetDeviceCount(ctypes.byref(count)), "hipGetDeviceCount")
        if count.value < 1:
            raise RuntimeError("HIP found no devices")
        self.check(self.lib.hipSetDevice(0), "hipSetDevice")
        self.arch = self.utils.get_device_properties(0)["arch"]

    @staticmethod
    def check(status, operation):
        if status != 0:
            raise RuntimeError(f"{operation} failed with HIP status {status}")

    def alloc(self, size):
        ptr = ctypes.c_void_p()
        self.check(self.lib.hipMalloc(ctypes.byref(ptr), size), "hipMalloc")
        return ptr

    def copy(self, dst, src, kind, nbytes=None):
        src_ptr = ctypes.c_void_p(src.ctypes.data) if isinstance(src, np.ndarray) else src
        size = src.nbytes if isinstance(src, np.ndarray) else nbytes
        if size is None:
            raise ValueError("nbytes is required for device-to-host copies")
        self.check(self.lib.hipMemcpy(dst, src_ptr, size, kind), "hipMemcpy")

    def compile(self, kernel, bc, bi, warps):
        source = ASTSource(
            kernel,
            signature={"gu_ptr": "*fp16", "out_ptr": "*fp16", "inter": "i32", "cols": "i32"},
            constexprs={"BLOCK_C": bc, "BLOCK_I": bi},
        )
        compiled = compile(source, target=GPUTarget("hip", self.arch, 32),
                           options={"num_warps": warps, "num_stages": 1})
        compiled._run = HIPLauncher(compiled.src, compiled.metadata)
        module, function, regs, spills, max_threads = self.utils.load_binary(
            compiled.name, compiled.kernel, compiled.metadata.shared, 0)
        compiled.function = function
        compiled.runtime_resources = (regs, spills, max_threads)
        return module, compiled

    def launch(self, compiled, grid, args, stream):
        compiled.run(*grid, stream, compiled.function, compiled.packed_metadata,
                     None, None, None,
                     *(arg.value if isinstance(arg, ctypes.c_void_p) else arg for arg in args))

    def make_graph(self, compiled, grid, args, repeats, stream):
        graph, executable = ctypes.c_void_p(), ctypes.c_void_p()
        self.check(self.lib.hipStreamBeginCapture(stream, 0), "hipStreamBeginCapture")
        for _ in range(repeats):
            self.launch(compiled, grid, args, stream.value)
        self.check(self.lib.hipStreamEndCapture(stream, ctypes.byref(graph)), "hipStreamEndCapture")
        self.check(self.lib.hipGraphInstantiate(ctypes.byref(executable), graph,
                                               None, None, 0), "hipGraphInstantiate")
        return graph, executable


def graph_time(hip, graphs, stream, repeats, trials):
    start, stop = ctypes.c_void_p(), ctypes.c_void_p()
    hip.check(hip.lib.hipEventCreate(ctypes.byref(start)), "hipEventCreate")
    hip.check(hip.lib.hipEventCreate(ctypes.byref(stop)), "hipEventCreate")
    results = {name: [] for name in graphs}
    try:
        for _ in range(4):
            for executable in graphs.values():
                hip.check(hip.lib.hipGraphLaunch(executable, stream), "hipGraphLaunch")
        hip.check(hip.lib.hipStreamSynchronize(stream), "hipStreamSynchronize")
        for trial in range(trials):
            order = list(graphs)
            if trial & 1:
                order.reverse()
            for name in order:
                hip.check(hip.lib.hipEventRecord(start, stream), "hipEventRecord")
                hip.check(hip.lib.hipGraphLaunch(graphs[name], stream), "hipGraphLaunch")
                hip.check(hip.lib.hipEventRecord(stop, stream), "hipEventRecord")
                hip.check(hip.lib.hipEventSynchronize(stop), "hipEventSynchronize")
                elapsed = ctypes.c_float()
                hip.check(hip.lib.hipEventElapsedTime(ctypes.byref(elapsed), start, stop),
                          "hipEventElapsedTime")
                results[name].append(elapsed.value * 1000 / repeats)
        return {name: statistics.median(samples) for name, samples in results.items()}
    finally:
        hip.lib.hipEventDestroy(stop)
        hip.lib.hipEventDestroy(start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cols", type=int, nargs="+", default=[128, 256, 512, 1024])
    parser.add_argument("--repeats", type=int, default=300)
    parser.add_argument("--trials", type=int, default=9)
    args = parser.parse_args()
    hip = Hip()
    if hip.arch != "gfx1100":
        raise RuntimeError(f"expected gfx1100, found {hip.arch}")
    print(f"device={hip.arch}", flush=True)
    rng = np.random.default_rng(31)
    experts, inter = 8, 640
    stream = ctypes.c_void_p()
    hip.check(hip.lib.hipStreamCreate(ctypes.byref(stream)), "hipStreamCreate")
    modules, allocations, graph_handles = [], [], []
    try:
        for cols in args.cols:
            gu = rng.normal(size=(experts, 2 * inter, cols)).astype(np.float16)
            out_bytes = experts * cols * inter * np.dtype(np.float16).itemsize
            gu_dev, baseline_out, candidate_out = (hip.alloc(gu.nbytes), hip.alloc(out_bytes),
                                                    hip.alloc(out_bytes))
            allocations.extend((gu_dev, baseline_out, candidate_out))
            hip.copy(gu_dev, gu, Hip.H2D)
            baseline_mod, baseline = hip.compile(_silu_mul_t_kernel, 64, 64, 4)
            modules.append(baseline_mod)
            grid_baseline = (experts, (cols + 63) // 64, (inter + 63) // 64)
            baseline_args = (gu_dev, baseline_out, inter, cols)
            hip.launch(baseline, grid_baseline, baseline_args, stream.value)
            hip.check(hip.lib.hipDeviceSynchronize(), "hipDeviceSynchronize")
            base_host = np.empty((experts * cols, inter), dtype=np.float16)
            hip.copy(ctypes.c_void_p(base_host.ctypes.data), baseline_out, Hip.D2H, out_bytes)
            base_graph, base_exec = hip.make_graph(baseline, grid_baseline, baseline_args,
                                                   args.repeats, stream)
            graph_handles.extend((base_graph, base_exec))
            graphs = {"input-64x64": base_exec}
            for bc, bi in ((128, 32), (128, 64)):
                candidate_mod, candidate = hip.compile(_silu_mul_t_store_kernel, bc, bi, 4)
                modules.append(candidate_mod)
                grid_candidate = (experts, (cols + bc - 1) // bc,
                                  (inter + bi - 1) // bi)
                candidate_args = (gu_dev, candidate_out, inter, cols)
                hip.launch(candidate, grid_candidate, candidate_args, stream.value)
                hip.check(hip.lib.hipDeviceSynchronize(), "hipDeviceSynchronize")
                cand_host = np.empty((experts * cols, inter), dtype=np.float16)
                hip.copy(ctypes.c_void_p(cand_host.ctypes.data), candidate_out,
                         Hip.D2H, out_bytes)
                mismatches = int(np.count_nonzero(base_host != cand_host))
                if mismatches:
                    raise AssertionError(f"cols={cols} BC={bc} BI={bi}: "
                                         f"output mismatch count={mismatches}")
                graph, executable = hip.make_graph(candidate, grid_candidate, candidate_args,
                                                    args.repeats, stream)
                graph_handles.extend((graph, executable))
                graphs[f"output-{bc}x{bi}"] = executable
            times = graph_time(hip, graphs, stream, args.repeats, args.trials)
            baseline_us = times["input-64x64"]
            candidates = " ".join(
                f"{name}={times[name]:.3f}us/{baseline_us / times[name]:.3f}x"
                for name in graphs if name != "input-64x64")
            print(f"cols={cols} input-64x64={baseline_us:.3f} us {candidates} "
                  "exact_mismatches=0", flush=True)
    finally:
        for handle in graph_handles[1::2]:
            hip.lib.hipGraphExecDestroy(handle)
        for handle in graph_handles[0::2]:
            hip.lib.hipGraphDestroy(handle)
        for module in modules:
            hip.lib.hipModuleUnload(module)
        for allocation in allocations:
            hip.lib.hipFree(allocation)
        hip.lib.hipStreamDestroy(stream)


if __name__ == "__main__":
    main()
