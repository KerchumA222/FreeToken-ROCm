"""Bounded IQ3_XXS/IQ4_NL real-expert CPU/GPU comparison.

This is a standalone feasibility probe, not a FreeToken executor. It compares a
canonical dequantized CPU reference, an experimental Avalon CPU dot wrapper, and
FreeToken's packed GPU path for real experts and activations.
"""

from __future__ import annotations

import ctypes
from concurrent.futures import ThreadPoolExecutor
import os
import time

import numpy as np
import torch
from gguf.constants import GGMLQuantizationType
from gguf.quants import dequantize

from freetoken.models.gguf.dequant import row_bytes
from freetoken.models.gguf.reader import iter_gguf_tensors
from freetoken.models.qwen3_5_moe.gguf import expert_layer_types


MODEL = os.environ.get(
    "FT_HYBRID_PROBE_MODEL",
    os.path.expanduser(
        "~/models/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/IQ1_M/"
        "Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf"
    ),
)
LAYER = 0
EXPERTS = (17, 42, 129, 250)
NUM_EXPERTS = 256
HIDDEN, INTER, TOP_K = 2560, 640, 1
GU_ROW_BYTES = row_bytes(HIDDEN, 18)


layer_tensors = [
    t for t in iter_gguf_tensors(MODEL) if t.name.startswith(f"blk.{LAYER}.ffn_")
]


def load(suffix, ggml_type, cols, expert):
    pieces = []
    expert_rows = None
    expected_row_bytes = row_bytes(cols, ggml_type)
    prefix = f"blk.{LAYER}.{suffix}"
    for tensor in layer_tensors:
        if tensor.name != prefix:
            continue
        assert tensor.ggml_type == ggml_type, (tensor.name, tensor.ggml_type)
        assert tensor.row_bytes == expected_row_bytes, (
            tensor.name,
            tensor.row_bytes,
            expected_row_bytes,
        )
        assert tensor.rows % NUM_EXPERTS == 0
        this_expert_rows = tensor.rows // NUM_EXPERTS
        if expert_rows is None:
            expert_rows = this_expert_rows
        assert expert_rows == this_expert_rows
        lo = expert * this_expert_rows
        pieces.append(tensor._raw[lo : lo + this_expert_rows])
    assert pieces, prefix
    packed = np.concatenate(pieces, axis=0)
    dense = dequantize(packed, GGMLQuantizationType(ggml_type))
    return torch.from_numpy(np.asarray(dense).copy()).reshape(-1, cols), packed


def expert(x, gu, dn):
    gate, up = torch.nn.functional.linear(x, gu[:INTER]), torch.nn.functional.linear(
        x, gu[INTER:]
    )
    return torch.nn.functional.linear(torch.nn.functional.silu(gate) * up, dn)


def timed(fn, warmup=20, samples=100):
    for _ in range(warmup):
        fn()
    vals = []
    for _ in range(samples):
        t0 = time.perf_counter_ns()
        fn()
        vals.append((time.perf_counter_ns() - t0) / 1e3)
    return float(np.median(vals)), float(np.percentile(vals, 90))


types = expert_layer_types(MODEL)
assert types[LAYER] == (18, 20), (LAYER, types[LAYER])
assert HIDDEN % 256 == 0 and INTER % 32 == 0
print(f"pair={types[LAYER]} layer={LAYER} experts={EXPERTS} H={HIDDEN} I={INTER}")
gu_by_expert, dn_by_expert, gu_raw_by_expert, dn_raw_by_expert = {}, {}, {}, {}
for expert_id in EXPERTS:
    gate, gate_raw = load("ffn_gate_exps.weight", 18, HIDDEN, expert_id)
    up, up_raw = load("ffn_up_exps.weight", 18, HIDDEN, expert_id)
    dn, dn_raw = load("ffn_down_exps.weight", 20, INTER, expert_id)
    assert gate.shape == (INTER, HIDDEN), gate.shape
    assert up.shape == (INTER, HIDDEN), up.shape
    assert dn.shape == (HIDDEN, INTER), dn.shape
    gu_by_expert[expert_id] = torch.cat((gate, up), dim=0)
    dn_by_expert[expert_id] = dn
    gu_raw_by_expert[expert_id] = np.concatenate((gate_raw, up_raw), axis=0)
    dn_raw_by_expert[expert_id] = dn_raw

torch.set_num_interop_threads(1)
dev = torch.device("cuda")
cpu_results = {}
gpu_results = {}
errors = []
native_errors = []
native_gpu_errors = []
native_times = {}
gpu_cold_times = {}
native_pools = {n: ThreadPoolExecutor(max_workers=n) for n in (4, 8)}
native = ctypes.CDLL("/tmp/libhybrid_iq3_iq4_native.so")
native.hybrid_iq3_iq4_expert.argtypes = [
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.POINTER(ctypes.c_float),
]
native.hybrid_iq3_iq4_stages.argtypes = [
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
]
native.hybrid_iq3_block_dot.argtypes = [
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_uint8),
]
native.hybrid_iq3_row_dot.argtypes = [
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.POINTER(ctypes.c_float),
]


def native_expert(x, expert_ids, workers=1):
    x_np = np.ascontiguousarray(x.numpy(), dtype=np.float32)
    out = np.empty((x_np.shape[0], HIDDEN), dtype=np.float32)

    def run_row(i, expert_id):
        gu_raw = gu_raw_by_expert[expert_id]
        assert gu_raw.shape == (2 * INTER, GU_ROW_BYTES), gu_raw.shape
        native.hybrid_iq3_iq4_expert(
            1,
            x_np[i].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            gu_raw[:INTER].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            gu_raw[INTER:].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            dn_raw_by_expert[expert_id].ctypes.data_as(
                ctypes.POINTER(ctypes.c_uint8)
            ),
            out[i].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
    rows = list(enumerate(expert_ids))
    if workers == 1:
        for row in rows:
            run_row(*row)
    else:
        list(native_pools[workers].map(lambda row: run_row(*row), rows))
    return torch.from_numpy(out)


def native_stages(x, expert_id):
    x_np = np.ascontiguousarray(x.numpy(), dtype=np.float32)
    gu_raw = gu_raw_by_expert[expert_id]
    assert gu_raw.shape == (2 * INTER, GU_ROW_BYTES), gu_raw.shape
    gate = np.empty((x_np.shape[0], INTER), dtype=np.float32)
    up = np.empty_like(gate)
    activated = np.empty_like(gate)
    out = np.empty((x_np.shape[0], HIDDEN), dtype=np.float32)
    native.hybrid_iq3_iq4_stages(
        x_np.shape[0],
        x_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        gu_raw[:INTER].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        gu_raw[INTER:].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        dn_raw_by_expert[expert_id].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        gate.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        up.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        activated.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return tuple(torch.from_numpy(a) for a in (gate, up, activated, out))


def relative_rms(actual, reference):
    delta = actual.float() - reference.float()
    return float(
        delta.square().mean().sqrt()
        / (reference.float().square().mean().sqrt() + 1e-8)
    )


for name, case_x, expert_id in (
    ("zeros", torch.zeros(1, HIDDEN), EXPERTS[2]),
    ("edge_ramp", torch.linspace(-3.0, 3.0, HIDDEN).reshape(1, -1), EXPERTS[0]),
    ("edge_impulse", torch.zeros(1, HIDDEN), EXPERTS[1]),
):
    if name == "edge_impulse":
        case_x[0, 0] = 8.0
        case_x[0, 256] = -4.0
        case_x[0, -1] = 0.25
    case_y = native_expert(case_x, (expert_id,))
    ref_y = expert(case_x, gu_by_expert[expert_id], dn_by_expert[expert_id])
    assert torch.isfinite(case_x).all() and torch.isfinite(case_y).all()
    print(
        f"edge_case={name} expert={expert_id} rel_rms={relative_rms(case_y, ref_y):.6g} "
        f"native_absmax={float(case_y.abs().max()):.6g}"
    )
    assert relative_rms(case_y, ref_y) < 0.02
    if name == "zeros":
        assert torch.count_nonzero(case_y) == 0


for threads in (1, 4, 8):
    torch.set_num_threads(threads)
    for batch in (1, 4):
        torch.manual_seed(22031 + batch)
        x_cpu = torch.randn(batch, HIDDEN, dtype=torch.float32) * 0.5
        route_experts = EXPERTS[:batch]

        def dense_routes():
            return torch.cat(
                [
                    expert(x_cpu[i : i + 1], gu_by_expert[e], dn_by_expert[e])
                    for i, e in enumerate(route_experts)
                ],
                dim=0,
            )

        y_cpu = dense_routes()
        cpu_results[(threads, batch)] = timed(dense_routes)
        native_out = native_expert(x_cpu, route_experts, workers=threads)
        ndiff = native_out - y_cpu
        native_rms = ndiff.square().mean().sqrt() / (
            y_cpu.square().mean().sqrt() + 1e-8
        )
        native_errors.append((threads, batch, float(native_rms), float(ndiff.abs().max())))
        assert float(native_rms) < 0.025
        native_times[(threads, batch)] = timed(
            lambda: native_expert(x_cpu, route_experts, workers=threads)
        )
        if threads == 1:
            gate_native, up_native, act_native, down_native = native_stages(
                x_cpu[:1], route_experts[0]
            )
            block_results = np.empty(2, dtype=np.float32)
            q8_block = np.empty(292, dtype=np.uint8)
            native.hybrid_iq3_block_dot(
                np.ascontiguousarray(x_cpu[0, :256]).ctypes.data_as(
                    ctypes.POINTER(ctypes.c_float)
                ),
                gu_raw_by_expert[route_experts[0]][0].ctypes.data_as(
                    ctypes.POINTER(ctypes.c_uint8)
                ),
                block_results.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                q8_block.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            )
            print(
                "first_iq3_block raw,dispatch,generic,q8_d,q8_absmax:",
                gu_raw_by_expert[route_experts[0]][0, :8].tolist(),
                block_results.tolist(),
                float(np.frombuffer(q8_block[:4], dtype=np.float32)[0]),
                int(np.abs(q8_block[4:260].view(np.int8)).max()),
            )
            q8_d = np.frombuffer(q8_block[:4], dtype=np.float32)[0]
            q8_x = q8_block[4:260].view(np.int8).astype(np.float32) * q8_d
            packed_weight_block = gu_raw_by_expert[route_experts[0]][0, :98].reshape(1, 98)
            dequant_weight_block = dequantize(
                packed_weight_block, GGMLQuantizationType(18)
            ).reshape(-1)
            block_ref = float(np.dot(dequant_weight_block.astype(np.float32), q8_x))
            print(
                f"first_block_q8_ref dispatch={block_results[0]:.8g} "
                f"generic={block_results[1]:.8g} dequant_fp32={block_ref:.8g} "
                f"abs_error={abs(float(block_results[0]) - block_ref):.3g}"
            )
            assert abs(float(block_results[0]) - block_ref) < 1e-6
            gate_ref = torch.nn.functional.linear(
                x_cpu[:1], gu_by_expert[route_experts[0]][:INTER]
            )
            up_ref = torch.nn.functional.linear(
                x_cpu[:1], gu_by_expert[route_experts[0]][INTER:]
            )
            act_ref = torch.nn.functional.silu(gate_native) * up_native
            down_ref = torch.nn.functional.linear(
                act_native, dn_by_expert[route_experts[0]]
            )
            row_results = np.empty(2, dtype=np.float32)
            native.hybrid_iq3_row_dot(
                np.ascontiguousarray(x_cpu[0]).ctypes.data_as(
                    ctypes.POINTER(ctypes.c_float)
                ),
                gu_raw_by_expert[route_experts[0]][0].ctypes.data_as(
                    ctypes.POINTER(ctypes.c_uint8)
                ),
                row_results.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            print(
                "first_iq3_row dispatch,generic,stage,dequant:",
                row_results.tolist(),
                float(gate_native[0, 0]),
                float(gate_ref[0, 0]),
                "row_rms_native,ref:",
                float(gate_native.square().mean().sqrt()),
                float(gate_ref.square().mean().sqrt()),
            )
            stage_errors = []
            for stage_native, stage_ref in (
                (gate_native, gate_ref),
                (up_native, up_ref),
                (act_native, act_ref),
                (down_native, down_ref),
            ):
                delta = stage_native - stage_ref
                stage_errors.append(
                    (
                        float(stage_native.square().mean().sqrt()),
                        float(delta.square().mean().sqrt()),
                        float(stage_ref.square().mean().sqrt()),
                        float(delta.abs().max()),
                    )
                )
            for name, metrics in zip(("gate", "up", "silu", "down"), stage_errors):
                print(f"stage_{name} native_rms,delta_rms,ref_rms,max_abs={metrics}")
                if name == "silu":
                    assert metrics[3] < 1e-5
                else:
                    assert metrics[1] / (metrics[2] + 1e-8) < 0.02
            print(f"first_gate native/ref={gate_native[0, 0].item():.7g}/{gate_ref[0, 0].item():.7g}")
            print(f"first_up native/ref={up_native[0, 0].item():.7g}/{up_ref[0, 0].item():.7g}")

        if os.environ.get("FT_HYBRID_DIAG_ONLY"):
            continue

        # Compare the CPU dequant reference against the production packed GPU path,
        # then time packed-host-to-device transfer plus that same expert kernel.
        x_gpu = x_cpu.to(device=dev, dtype=torch.bfloat16)
        first_gpu_call = time.perf_counter_ns()
        from freetoken.moe.fused_q4_0 import fused_experts_gguf

        gu_host = torch.stack(
            [torch.from_numpy(gu_raw_by_expert[e].copy()) for e in route_experts]
        )
        dn_host = torch.stack(
            [torch.from_numpy(dn_raw_by_expert[e].copy()) for e in route_experts]
        )
        gu_host = gu_host.reshape(batch, 2 * INTER, -1)
        dn_host = dn_host.reshape(batch, HIDDEN, -1)
        gu_pin = torch.empty_like(gu_host, pin_memory=True)
        dn_pin = torch.empty_like(dn_host, pin_memory=True)
        gu_pin.copy_(gu_host)
        dn_pin.copy_(dn_host)
        gu_gpu_packed = torch.empty_like(gu_pin, device=dev)
        dn_gpu_packed = torch.empty_like(dn_pin, device=dev)
        ids = torch.arange(batch, device=dev, dtype=torch.int32).reshape(batch, TOP_K)
        weights = torch.ones((batch, TOP_K), device=dev, dtype=torch.float32)
        gu_gpu_packed.copy_(gu_pin)
        dn_gpu_packed.copy_(dn_pin)
        packed_ref = fused_experts_gguf(
            x_gpu,
            gu_gpu_packed,
            dn_gpu_packed,
            weights,
            ids,
            "silu",
            gate_up_type=18,
            down_type=20,
        ).float().cpu()
        torch.cuda.synchronize()
        gpu_cold_times.setdefault(
            batch, (time.perf_counter_ns() - first_gpu_call) / 1e3
        )
        if threads == 1 and batch == 1:
            for case_name, case_x, expert_id in (
                ("zeros", torch.zeros(1, HIDDEN), EXPERTS[2]),
                (
                    "edge_ramp",
                    torch.linspace(-3.0, 3.0, HIDDEN).reshape(1, -1),
                    EXPERTS[0],
                ),
                ("edge_impulse", torch.zeros(1, HIDDEN), EXPERTS[1]),
            ):
                if case_name == "edge_impulse":
                    case_x[0, 0] = 8.0
                    case_x[0, 256] = -4.0
                    case_x[0, -1] = 0.25
                gu_case = torch.from_numpy(
                    gu_raw_by_expert[expert_id].copy()
                ).reshape(1, 2 * INTER, -1)
                dn_case = torch.from_numpy(
                    dn_raw_by_expert[expert_id].copy()
                ).reshape(1, HIDDEN, -1)
                gu_case_pin = torch.empty_like(gu_case, pin_memory=True)
                dn_case_pin = torch.empty_like(dn_case, pin_memory=True)
                gu_case_pin.copy_(gu_case)
                dn_case_pin.copy_(dn_case)
                gu_case_gpu = torch.empty_like(gu_case_pin, device=dev)
                dn_case_gpu = torch.empty_like(dn_case_pin, device=dev)
                gu_case_gpu.copy_(gu_case_pin)
                dn_case_gpu.copy_(dn_case_pin)
                case_gpu = fused_experts_gguf(
                    case_x.to(device=dev, dtype=torch.bfloat16),
                    gu_case_gpu,
                    dn_case_gpu,
                    weights[:1],
                    ids[:1],
                    "silu",
                    gate_up_type=18,
                    down_type=20,
                ).float().cpu()
                torch.cuda.synchronize()
                case_native = native_expert(case_x, (expert_id,))
                case_rms = relative_rms(case_native, case_gpu)
                assert case_rms < 0.02
                print(
                    f"edge_gpu_case={case_name} expert={expert_id} "
                    f"native_vs_gpu_rel_rms={case_rms:.6g}"
                )
        diff = y_cpu - packed_ref
        rms = diff.square().mean().sqrt() / (packed_ref.square().mean().sqrt() + 1e-8)
        max_abs = diff.abs().max()
        errors.append((batch, float(rms), float(max_abs)))
        assert float(rms) < 0.02
        native_gpu_errors.append(
            (
                threads,
                batch,
                relative_rms(native_out, packed_ref),
                float((native_out - packed_ref).abs().max()),
            )
        )
        assert native_gpu_errors[-1][2] < 0.03

        def gpu_path():
            gu_gpu_packed.copy_(gu_pin, non_blocking=True)
            dn_gpu_packed.copy_(dn_pin, non_blocking=True)
            xdev = x_cpu.to(device=dev, dtype=torch.bfloat16)
            fused_experts_gguf(
                xdev,
                gu_gpu_packed,
                dn_gpu_packed,
                weights,
                ids,
                "silu",
                gate_up_type=18,
                down_type=20,
            )
            torch.cuda.synchronize()
        if threads == 1:
            gpu_results[batch] = timed(gpu_path)

for (workers, batch), (median, p90) in sorted(native_times.items()):
    print(f"CPU_NATIVE workers={workers} batch={batch} median_us={median:.3f} p90_us={p90:.3f}")
for batch, (median, p90) in sorted(gpu_results.items()):
    print(f"GPU_COPY_EXPERT batch={batch} median_us={median:.3f} p90_us={p90:.3f}")
for batch, first_us in sorted(gpu_cold_times.items()):
    print(f"GPU_FIRST_CALL batch={batch} us={first_us:.3f} excludes_device_init=True")
for workers, batch, rel, max_abs in native_errors:
    print(f"CPU_NATIVE_VS_DENSE workers={workers} batch={batch} rel_rms={rel:.6g} max_abs={max_abs:.6g}")
for batch, rel, max_abs in errors:
    print(f"GPU_VS_DENSE batch={batch} rel_rms={rel:.6g} max_abs={max_abs:.6g}")
for workers, batch, rel, max_abs in native_gpu_errors:
    print(f"CPU_NATIVE_VS_GPU workers={workers} batch={batch} rel_rms={rel:.6g} max_abs={max_abs:.6g}")
for pool in native_pools.values():
    pool.shutdown()
