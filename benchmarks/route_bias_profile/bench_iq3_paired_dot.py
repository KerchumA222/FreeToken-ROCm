"""Tensor-level A/B for the paired IQ3_XXS MoE dot on a CUDA/HIP device."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import pathlib
import statistics

import torch


def _load_kernel_module(source_root: pathlib.Path):
    module_path = source_root / "python/freetoken/kernel/gguf.py"
    spec = importlib.util.spec_from_file_location("freetoken_gguf_bench", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load GGUF kernel bindings from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _measure(fn, repeats: int, trials: int) -> list[float]:
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(repeats):
            output = fn()
    graph.replay()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(trials):
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000.0 / repeats)
    del output
    return samples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=pathlib.Path, required=True)
    parser.add_argument("--hidden", type=int, default=2560)
    parser.add_argument("--intermediate", type=int, default=640)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--trials", type=int, default=9)
    parser.add_argument("--seed", type=int, default=1179929430)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("this benchmark requires a CUDA or HIP GPU")
    if args.hidden % 256:
        raise ValueError("IQ3_XXS hidden size must be divisible by 256")

    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    experts = args.top_k
    rows = 2 * args.intermediate
    module = _load_kernel_module(args.source_root.resolve())
    kernels = module._module()

    packed = torch.randint(
        0,
        256,
        (experts, rows, args.hidden // 256, 98),
        dtype=torch.uint8,
        device=device,
    )
    d = torch.tensor([0.001], dtype=torch.float16, device=device).view(torch.uint8)
    packed[..., 0] = d[0]
    packed[..., 1] = d[1]
    packed = packed.reshape(experts, rows, -1)
    x = torch.randn((1, args.hidden), dtype=torch.float16, device=device)
    ids = torch.arange(args.top_k, dtype=torch.int32, device=device).view(1, -1)

    def fused():
        return kernels.ggml_moe_a8_vec_swiglu_iq3_xxs(
            x, packed, ids, args.top_k, rows, 1
        )

    def paired():
        return kernels.ggml_moe_a8_vec_swiglu_iq3_xxs_paired(
            x, packed, ids, args.top_k, rows, 1
        )

    baseline_output = fused()
    paired_output = paired()
    os.environ["FT_GGUF_IQ3_PAIRED_DOT"] = "1"
    module._use_paired_iq3_dot.cache_clear()
    dispatcher_uses_paired = module._use_paired_iq3_dot()
    dispatched_output = module.ggml_moe_a8_vec_swiglu_iq3_xxs(
        x, packed, ids, args.top_k, rows, 1
    )
    torch.cuda.synchronize()
    bit_mismatches = int(
        torch.count_nonzero(
            baseline_output.view(torch.int16) != paired_output.view(torch.int16)
        )
    )
    if bit_mismatches:
        max_error = float((baseline_output.float() - paired_output.float()).abs().max())
        raise AssertionError(
            f"paired output differs at {bit_mismatches} values; max abs error {max_error}"
        )
    dispatcher_mismatches = int(
        torch.count_nonzero(
            baseline_output.view(torch.int16) != dispatched_output.view(torch.int16)
        )
    )
    if dispatcher_mismatches:
        raise AssertionError(
            f"opt-in dispatcher differs from the baseline at {dispatcher_mismatches} values"
        )

    baseline_samples = _measure(fused, args.repeats, args.trials)
    paired_samples = _measure(paired, args.repeats, args.trials)
    arch = torch.cuda.get_device_properties(device).gcnArchName
    result = {
        "gpu": torch.cuda.get_device_name(device),
        "arch": arch,
        "backend": "hip" if torch.version.hip else "cuda",
        "shape": {
            "hidden": args.hidden,
            "intermediate": args.intermediate,
            "top_k": args.top_k,
        },
        "seed": args.seed,
        "paired_half_bit_mismatches": bit_mismatches,
        "dispatcher_uses_paired": dispatcher_uses_paired,
        "dispatcher_half_bit_mismatches": dispatcher_mismatches,
        "baseline_us": statistics.median(baseline_samples),
        "paired_us": statistics.median(paired_samples),
        "speedup": statistics.median(baseline_samples) / statistics.median(paired_samples),
        "baseline_samples_us": baseline_samples,
        "paired_samples_us": paired_samples,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
