"""Validate and time traced Qwen3 reference norms using real checkpoint weights."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

from freetoken.fusion import reference, tune
from freetoken.fusion.compile import KernelConfig, compile_graph
from freetoken.fusion.trace import TensorSpec, trace
from freetoken.kernel.triton.norm import rmsnorm
from freetoken.models.qwen3.fusion import activation_kernel, norm_kernel


@torch.inference_mode()
def dispatch_benchmark(args, config):
    baseline = None
    if args.baseline_compiler:
        spec = importlib.util.spec_from_file_location("freetoken.fusion._comparison_baseline", args.baseline_compiler)
        baseline = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = baseline
        spec.loader.exec_module(baseline)
    results = dict(device=torch.cuda.get_device_name(), torch=torch.__version__, checkpoint=str(args.checkpoint),
                   baseline_compiler=str(args.baseline_compiler), captured_calls=64, measurements=[])
    with safe_open(args.checkpoint / "model.safetensors", framework="pt", device="cpu") as weights:
        for name in ("model.layers.0.input_layernorm.weight", "model.layers.0.self_attn.q_norm.weight"):
            weight = weights.get_tensor(name)
            for dtype in (torch.float16, torch.bfloat16):
                module = Qwen3RMSNorm(weight.numel(), config["rms_norm_eps"]).to(device="cuda", dtype=dtype)
                module.weight.copy_(weight)
                graph = trace(module, sizes={"h": weight.numel()}, inputs={"hidden_states": TensorSpec(("m", "h"), dtype)},
                              parameters={"weight": TensorSpec(("h",), dtype)})
                compiled = compile_graph(graph)
                old = baseline.compile_graph(graph) if baseline else None
                if old is not None:
                    assert old.source == compiled.source, "dispatch comparison requires identical generated GPU source"
                for rows in (1, 4, 16):
                    feeds = [dict(hidden_states=torch.randn(rows, weight.numel(), device="cuda", dtype=dtype),
                                  weight=module.weight.clone()) for _ in range(8)]
                    configs = [KernelConfig(num_warps=4)]
                    calls = dict(generated=lambda f: compiled(f, configs),
                                 hand=lambda f: rmsnorm(f["hidden_states"], f["weight"], module.variance_epsilon))
                    if old is not None:
                        calls["before"] = lambda f: old(f, configs)
                    for feed in feeds:
                        reference.check(graph, compiled(feed, configs), feed, rtol=2e-3, atol=2e-3)
                        if old is not None:
                            reference.check(graph, old(feed, configs), feed, rtol=2e-3, atol=2e-3)
                    measured = dict(weight=name, dtype=str(dtype), rows=rows, eager_us={}, captured_us={})
                    for call in calls.values():
                        for i in range(32):
                            call(feeds[i % len(feeds)])
                    for pair in range(5):
                        for arm in (list(calls) if pair % 2 == 0 else list(reversed(calls))):
                            call = calls[arm]
                            torch.cuda.synchronize()
                            start = time.perf_counter()
                            for i in range(1000):
                                call(feeds[i % len(feeds)])
                            torch.cuda.synchronize()
                            measured["eager_us"].setdefault(arm, []).append((time.perf_counter() - start) * 1000)
                            captured = tune.time_us(lambda: [call(feeds[i % len(feeds)]) for i in range(64)]) / 64
                            measured["captured_us"].setdefault(arm, []).append(captured)
                    results["measurements"].append(measured)
                    args.json.write_text(json.dumps(results, indent=2) + "\n")
                    print(json.dumps(measured), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--dispatch", action="store_true", help="compare eager and batched captured norm calls without tuning")
    parser.add_argument("--baseline-compiler", type=Path, help="previous compile.py for an identical-source runtime A/B")
    args = parser.parse_args()
    config = json.loads((args.checkpoint / "config.json").read_text())
    torch.manual_seed(27)
    if args.dispatch:
        dispatch_benchmark(args, config)
        return
    if args.baseline_compiler:
        parser.error("--baseline-compiler requires --dispatch")
    results = []
    with safe_open(args.checkpoint / "model.safetensors", framework="pt", device="cpu") as weights:
        for name in ("model.layers.0.input_layernorm.weight", "model.layers.0.self_attn.q_norm.weight"):
            weight = weights.get_tensor(name)
            for dtype in (torch.float16, torch.bfloat16):
                module = Qwen3RMSNorm(weight.numel(), config["rms_norm_eps"]).to(device="cuda", dtype=dtype)
                with torch.no_grad():
                    module.weight.copy_(weight)
                graph = trace(module, sizes={"h": weight.numel()},
                              inputs={"hidden_states": TensorSpec(("m", "h"), dtype)},
                              parameters={"weight": TensorSpec(("h",), dtype)})
                compiled = compile_graph(graph)
                for rows in (1, 4, 16):
                    x = torch.randn(rows, weight.numel(), device="cuda", dtype=dtype)
                    feed = {"hidden_states": x, "weight": module.weight}
                    with torch.no_grad():
                        expected = module(x)
                        torch.testing.assert_close(reference.evaluate(graph, feed)["output"], expected, rtol=0, atol=0)
                        configs, generated_us = tune.tune_variant(compiled, [feed] * 16)
                        actual = compiled(feed, configs)["output"]
                        torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)
                        hand = rmsnorm(x, module.weight, module.variance_epsilon)
                        hand_us = tune.time_us(lambda: [rmsnorm(x, module.weight, module.variance_epsilon) for _ in range(16)]) / 16
                    result = dict(weight=name, dtype=str(dtype), rows=rows, generated_us=generated_us, hand_us=hand_us,
                                  generated_error=float((actual.float() - expected.float()).abs().max()),
                                  hand_error=float((hand.float() - expected.float()).abs().max()),
                                  configs=[vars(c) for c in configs])
                    results.append(result)
                    args.json.write_text(json.dumps(results, indent=2) + "\n")
                    print(json.dumps(result), flush=True)
    for rows in (1, 4):
        dtype = torch.float16
        hidden = config["hidden_size"]
        x, residual = [torch.randn(rows, hidden, device="cuda", dtype=dtype) for _ in range(2)]
        w = torch.ones(hidden, device="cuda", dtype=dtype)
        from freetoken.kernel.triton.norm import fused_add_rmsnorm
        from freetoken.kernel.triton.activation import silu_and_mul

        kernel = norm_kernel(hidden, config["rms_norm_eps"], dtype, True)
        feed = {"hidden_states": x, "residual": residual, "weight": w}
        cfg, us = tune.tune_variant(kernel, [feed] * 16)
        # Zeros keep the in-place baseline's data stable over repeated replays.
        x.zero_()
        residual.zero_()
        hand_us = tune.time_us(lambda: [fused_add_rmsnorm(x, residual, w, config["rms_norm_eps"]) for _ in range(16)]) / 16
        results.append(dict(region="residual_norm", rows=rows, generated_us=us, hand_us=hand_us,
                            configs=[vars(c) for c in cfg]))
        gu = torch.randn(rows, 2 * config["intermediate_size"], device="cuda", dtype=dtype)
        kernel = activation_kernel(gu.shape[1], dtype)
        cfg, us = tune.tune_variant(kernel, [{"gu": gu}] * 16)
        hand_us = tune.time_us(lambda: [silu_and_mul(gu) for _ in range(16)]) / 16
        results.append(dict(region="swiglu", rows=rows, generated_us=us, hand_us=hand_us,
                            configs=[vars(c) for c in cfg]))
        args.json.write_text(json.dumps(results, indent=2) + "\n")
        print(json.dumps(results[-2:]), flush=True)


if __name__ == "__main__":
    main()
