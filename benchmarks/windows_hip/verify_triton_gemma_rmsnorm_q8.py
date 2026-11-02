"""Compile and compare Triton Gemma add/norm/Q8 kernels through Triton's HIP launcher.

This avoids requiring a ROCm-enabled PyTorch build; intended for Linux/WSL with ROCm.
"""

from __future__ import annotations

import argparse
import ctypes

import numpy as np
from triton.backends.amd.driver import HIPLauncher, HIPUtils
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, compile

from freetoken.kernel.triton.norm import (
    _gemma_fused_add_rmsnorm_q8_kernel,
    _gemma_fused_add_rmsnorm_q8_by_block_kernel,
)


HIDDEN = 2560
PADDED = 4096
Q8_STRIDE_BYTES = 2880
N_Q8_BLOCKS = HIDDEN // 32
HIP_MEMCPY_HOST_TO_DEVICE = 1
HIP_MEMCPY_DEVICE_TO_HOST = 2


class Hip:
    def __init__(self):
        self.lib = ctypes.CDLL("libamdhip64.so")
        self.utils = HIPUtils()
        self._bind("hipInit", [ctypes.c_uint])
        self._bind("hipGetDeviceCount", [ctypes.POINTER(ctypes.c_int)])
        self._bind("hipSetDevice", [ctypes.c_int])
        self._bind("hipMalloc", [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t])
        self._bind("hipFree", [ctypes.c_void_p])
        self._bind("hipModuleUnload", [ctypes.c_void_p])
        self._bind("hipMemcpy", [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int])
        self._bind("hipStreamCreate", [ctypes.POINTER(ctypes.c_void_p)])
        self._bind("hipStreamDestroy", [ctypes.c_void_p])
        self._bind("hipStreamSynchronize", [ctypes.c_void_p])
        self._bind("hipStreamBeginCapture", [ctypes.c_void_p, ctypes.c_int])
        self._bind("hipStreamEndCapture", [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)])
        self._bind(
            "hipGraphInstantiate",
            [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t],
        )
        self._bind("hipGraphDestroy", [ctypes.c_void_p])
        self._bind("hipGraphExecDestroy", [ctypes.c_void_p])
        self._bind("hipGraphLaunch", [ctypes.c_void_p, ctypes.c_void_p])
        self._bind("hipEventCreate", [ctypes.POINTER(ctypes.c_void_p)])
        self._bind("hipEventDestroy", [ctypes.c_void_p])
        self._bind("hipEventRecord", [ctypes.c_void_p, ctypes.c_void_p])
        self._bind("hipEventSynchronize", [ctypes.c_void_p])
        self._bind("hipEventElapsedTime", [ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_void_p])
        self._bind("hipDeviceSynchronize", [])
        self.check(self.lib.hipInit(0), "hipInit")
        count = ctypes.c_int()
        self.check(self.lib.hipGetDeviceCount(ctypes.byref(count)), "hipGetDeviceCount")
        if count.value < 1:
            raise RuntimeError("HIP found no devices")
        self.check(self.lib.hipSetDevice(0), "hipSetDevice")

    def _bind(self, name, argtypes):
        function = getattr(self.lib, name)
        function.argtypes = argtypes
        function.restype = ctypes.c_int

    @staticmethod
    def check(status, operation):
        if status != 0:
            raise RuntimeError(f"{operation} failed with HIP status {status}")

    def alloc(self, size):
        pointer = ctypes.c_void_p()
        self.check(self.lib.hipMalloc(ctypes.byref(pointer), size), "hipMalloc")
        return pointer

    def copy_to(self, destination, source):
        self.check(
            self.lib.hipMemcpy(
                destination,
                ctypes.c_void_p(source.ctypes.data),
                source.nbytes,
                HIP_MEMCPY_HOST_TO_DEVICE,
            ),
            "hipMemcpy H2D",
        )

    def copy_from(self, destination, source):
        self.check(
            self.lib.hipMemcpy(
                ctypes.c_void_p(destination.ctypes.data),
                source,
                destination.nbytes,
                HIP_MEMCPY_DEVICE_TO_HOST,
            ),
            "hipMemcpy D2H",
        )

    def load(self, kernel):
        kernel._run = HIPLauncher(kernel.src, kernel.metadata)
        module, function, n_regs, n_spills, max_threads = self.utils.load_binary(
            kernel.name, kernel.kernel, kernel.metadata.shared, 0
        )
        kernel.function = function
        kernel.runtime_resources = (n_regs, n_spills, max_threads)
        return module

    def launch(self, kernel, grid_x, grid_y, args, stream=0, synchronize=True):
        kernel.run(
            grid_x,
            grid_y,
            1,
            stream,
            kernel.function,
            kernel.packed_metadata,
            None,
            None,
            None,
            *(pointer.value for pointer in args),
        )
        if synchronize:
            self.check(self.lib.hipDeviceSynchronize(), "hipDeviceSynchronize")

    def time_graph_pair(self, arms, repeats, trials):
        stream = ctypes.c_void_p()
        start = ctypes.c_void_p()
        stop = ctypes.c_void_p()
        graphs = []
        executables = []
        self.check(self.lib.hipStreamCreate(ctypes.byref(stream)), "hipStreamCreate")
        try:
            for arm in arms:
                name, launches = arm[:2]
                graph = ctypes.c_void_p()
                executable = ctypes.c_void_p()
                self.check(self.lib.hipStreamBeginCapture(stream, 0), "hipStreamBeginCapture")
                for kernel, grid_x, grid_y, kernel_args in launches:
                    self.launch(kernel, grid_x, grid_y, kernel_args, stream=stream.value, synchronize=False)
                self.check(self.lib.hipStreamEndCapture(stream, ctypes.byref(graph)), "hipStreamEndCapture")
                self.check(
                    self.lib.hipGraphInstantiate(ctypes.byref(executable), graph, None, None, 0),
                    "hipGraphInstantiate",
                )
                graphs.append(graph)
                executables.append(executable)
            self.check(self.lib.hipEventCreate(ctypes.byref(start)), "hipEventCreate start")
            self.check(self.lib.hipEventCreate(ctypes.byref(stop)), "hipEventCreate stop")
            samples = {arm[0]: [] for arm in arms}
            for _ in range(5):
                for arm_idx, executable in enumerate(executables):
                    for destination, source in arms[arm_idx][2]:
                        self.copy_to(destination, source)
                    self.check(self.lib.hipGraphLaunch(executable, stream), "hipGraphLaunch warmup")
                self.check(self.lib.hipStreamSynchronize(stream), "hipStreamSynchronize warmup")
            for trial in range(trials):
                order = range(len(arms)) if trial % 2 == 0 else range(len(arms) - 1, -1, -1)
                for arm_idx in order:
                    for destination, source in arms[arm_idx][2]:
                        self.copy_to(destination, source)
                    self.check(self.lib.hipEventRecord(start, stream), "hipEventRecord start")
                    self.check(self.lib.hipGraphLaunch(executables[arm_idx], stream), "hipGraphLaunch")
                    self.check(self.lib.hipEventRecord(stop, stream), "hipEventRecord stop")
                    self.check(self.lib.hipEventSynchronize(stop), "hipEventSynchronize")
                    elapsed_ms = ctypes.c_float()
                    self.check(
                        self.lib.hipEventElapsedTime(ctypes.byref(elapsed_ms), start, stop),
                        "hipEventElapsedTime",
                    )
                    samples[arms[arm_idx][0]].append(elapsed_ms.value * 1000.0 / repeats)
            return {name: float(np.median(values)) for name, values in samples.items()}
        finally:
            if stop.value:
                self.lib.hipEventDestroy(stop)
            if start.value:
                self.lib.hipEventDestroy(start)
            for executable in executables:
                self.lib.hipGraphExecDestroy(executable)
            for graph in graphs:
                self.lib.hipGraphDestroy(graph)
            self.lib.hipStreamDestroy(stream)


def compile_kernel(kernel, signature, constexprs, warps):
    source = ASTSource(kernel.fn, signature=signature, constexprs=constexprs)
    return compile(
        source,
        target=GPUTarget("hip", "gfx1100", 32),
        options={"num_warps": warps, "num_stages": 1},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", default="1,2,3,4", help="comma-separated decode row counts")
    parser.add_argument("--blocks-per-cta", type=int, choices=(1, 2, 4, 8), nargs="+")
    parser.add_argument("--repeats", type=int, default=300)
    parser.add_argument("--trials", type=int, default=9)
    args = parser.parse_args()
    requested_rows = {int(rows.strip()) for rows in args.rows.split(",")}
    warp_configs = {1: 16, 2: 16, 3: 8, 4: 8}
    hip = Hip()
    properties = hip.utils.get_device_properties(0)
    if properties["arch"] != "gfx1100":
        raise RuntimeError(f"expected gfx1100, found {properties['arch']}")
    print(f"device={properties['arch']} wave={properties['warpSize']}")
    pointer_signature = {name: "*fp16" for name in ("OUT_X", "OUT_R", "X", "R", "W")}
    pointer_signature["Q"] = "*i8"
    production_signature = {name: pointer_signature[name] for name in ("X", "R", "Q", "W")}
    common_constants = {
        "eps": 1e-6,
        "H": HIDDEN,
        "STRIDE_Q": Q8_STRIDE_BYTES,
        "BLOCK": PADDED,
    }
    rng = np.random.default_rng(20261006)
    for rows in sorted(requested_rows):
        if rows not in warp_configs:
            raise ValueError(f"unsupported row count: {rows}")
        warps = warp_configs[rows]
        block_configs = args.blocks_per_cta or [4 if rows == 4 else 1]
        x = rng.normal(size=(rows, HIDDEN)).astype(np.float16)
        residual = rng.normal(size=(rows, HIDDEN)).astype(np.float16)
        weight = rng.normal(size=(HIDDEN,)).astype(np.float16)
        q8_nbytes = rows * Q8_STRIDE_BYTES
        x_dev, r_dev, w_dev = (
            hip.alloc(x.nbytes),
            hip.alloc(residual.nbytes),
            hip.alloc(weight.nbytes),
        )
        ref_x, ref_r, ref_q = hip.alloc(x.nbytes), hip.alloc(residual.nbytes), hip.alloc(q8_nbytes)
        out_x, out_r, out_q = hip.alloc(x.nbytes), hip.alloc(residual.nbytes), hip.alloc(q8_nbytes)
        prod_x, prod_r = hip.alloc(x.nbytes), hip.alloc(residual.nbytes)
        allocations = (x_dev, r_dev, w_dev, ref_x, ref_r, ref_q, out_x, out_r, out_q, prod_x, prod_r)
        ref_warps = 16 if rows <= 2 else 8
        prod_kernel = compile_kernel(
            _gemma_fused_add_rmsnorm_q8_kernel,
            production_signature,
            common_constants | {"N_BLOCKS": N_Q8_BLOCKS, "ENABLE_PDL": False},
            warps=ref_warps,
        )
        modules = [hip.load(prod_kernel)]
        try:
            hip.copy_to(x_dev, x)
            hip.copy_to(r_dev, residual)
            hip.copy_to(w_dev, weight)
            hip.copy_to(ref_x, x)
            hip.copy_to(ref_r, residual)
            hip.launch(prod_kernel, rows, 1, [ref_x, ref_r, ref_q, w_dev])

            ref_x_host = np.empty_like(x)
            ref_r_host = np.empty_like(residual)
            ref_q_host = np.empty((rows, Q8_STRIDE_BYTES), dtype=np.uint8)
            hip.copy_from(ref_x_host, ref_x)
            hip.copy_from(ref_r_host, ref_r)
            hip.copy_from(ref_q_host, ref_q)

            candidate_kernels = []
            for blocks_per_cta in block_configs:
                candidate_warps = (8, 16) if rows == 4 and blocks_per_cta > 1 else (warps,)
                for candidate_warp_count in candidate_warps:
                    candidate = compile_kernel(
                        _gemma_fused_add_rmsnorm_q8_by_block_kernel,
                        pointer_signature,
                        common_constants | {"Q8_BLOCKS_PER_CTA": blocks_per_cta},
                        warps=candidate_warp_count,
                    )
                    modules.append(hip.load(candidate))
                    candidate_kernels.append((blocks_per_cta, candidate_warp_count, candidate))
                    hip.launch(
                        candidate,
                        rows,
                        N_Q8_BLOCKS // blocks_per_cta,
                        [out_x, out_r, x_dev, r_dev, out_q, w_dev],
                    )
                    out_x_host = np.empty_like(x)
                    out_r_host = np.empty_like(residual)
                    out_q_host = np.empty_like(ref_q_host)
                    hip.copy_from(out_x_host, out_x)
                    hip.copy_from(out_r_host, out_r)
                    hip.copy_from(out_q_host, out_q)
                    np.testing.assert_allclose(out_x_host, ref_x_host, rtol=1e-3, atol=1e-3)
                    np.testing.assert_array_equal(out_r_host, ref_r_host)
                    np.testing.assert_array_equal(out_q_host, ref_q_host)
                    max_error = float(
                        np.max(np.abs(out_x_host.astype(np.float32) - ref_x_host.astype(np.float32)))
                    )
                    print(
                        f"rows={rows} warps={candidate_warp_count} "
                        f"q8_blocks_per_cta={blocks_per_cta}: normalized_max_abs={max_error:.6g}; "
                        f"residual/Q8 exact; regs/spills/LDS="
                        f"{candidate.runtime_resources[0]}/{candidate.runtime_resources[1]}/"
                        f"{candidate.metadata.shared}B"
                    )
            source_x = np.empty_like(x)
            source_r = np.empty_like(residual)
            hip.copy_from(source_x, x_dev)
            hip.copy_from(source_r, r_dev)
            np.testing.assert_array_equal(source_x, x)
            np.testing.assert_array_equal(source_r, residual)
            # Give each in-place production launch a fresh input slice, so the
            # graph measures kernels rather than input-reset copies.
            repeat_count = args.repeats
            tile_x = np.tile(x, (repeat_count, 1))
            tile_r = np.tile(residual, (repeat_count, 1))
            prod_inputs_x, prod_inputs_r = hip.alloc(tile_x.nbytes), hip.alloc(tile_r.nbytes)
            prod_outputs_q = hip.alloc(q8_nbytes)
            split_outputs_x, split_outputs_r, split_outputs_q = (
                hip.alloc(x.nbytes), hip.alloc(residual.nbytes), hip.alloc(q8_nbytes)
            )
            allocations += (
                prod_inputs_x, prod_inputs_r, prod_outputs_q,
                split_outputs_x, split_outputs_r, split_outputs_q,
            )
            hip.copy_to(prod_inputs_x, tile_x)
            hip.copy_to(prod_inputs_r, tile_r)

            def offset(pointer, byte_offset):
                return ctypes.c_void_p(pointer.value + byte_offset)

            prod_launches = []
            for repeat in range(repeat_count):
                row_offset = repeat * x.nbytes
                prod_launches.append((
                    prod_kernel, rows, 1,
                    [offset(prod_inputs_x, row_offset), offset(prod_inputs_r, row_offset),
                     prod_outputs_q, w_dev],
                ))
            arms = [
                ("production-row-fused", prod_launches,
                 [(prod_inputs_x, tile_x), (prod_inputs_r, tile_r)]),
            ]
            for blocks_per_cta, candidate_warp_count, candidate in candidate_kernels:
                split_launches = [(
                    candidate, rows, N_Q8_BLOCKS // blocks_per_cta,
                    [split_outputs_x, split_outputs_r, x_dev, r_dev, split_outputs_q, w_dev],
                ) for _ in range(repeat_count)]
                arms.append((
                    f"split-group{blocks_per_cta}-{candidate_warp_count}warps",
                    split_launches,
                    [],
                ))
            times = hip.time_graph_pair(arms, args.repeats, args.trials)
            print(
                f"rows={rows} interleaved Triton HIP graph latency: "
                + ", ".join(f"{name}={latency:.3f} us" for name, latency in times.items())
            )
        finally:
            hip.check(hip.lib.hipDeviceSynchronize(), "hipDeviceSynchronize")
            for module in reversed(modules):
                hip.check(hip.lib.hipModuleUnload(module), "hipModuleUnload")
            for pointer in allocations:
                hip.check(hip.lib.hipFree(pointer), "hipFree")


if __name__ == "__main__":
    main()
