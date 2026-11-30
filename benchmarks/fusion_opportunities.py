"""Compare automatically recognized fusion regions with existing hand-tuned kernels."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from freetoken.fusion import reference, tune
from freetoken.fusion.analyze import opportunities
from freetoken.fusion.compile import KernelConfig, compile_graph
from freetoken.fusion.trace import TensorSpec, trace


def gate_formula(x, w):
    return (x.float() * w.float()).sum(-1, keepdim=True).sigmoid()


def shared_formula(x, w, routed, shared):
    gate = (x.float() * w.float()).sum(-1, keepdim=True).sigmoid()
    return (routed.float() + gate * shared.float()).to(x.dtype)


def clamped_formula(gu):
    gate, up = gu.float().chunk(2, -1)
    return (F.silu(gate.clamp(max=10.0)) * up.clamp(-10.0, 10.0)).to(gu.dtype)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--widths", type=int, nargs="+", default=[2560, 4096])
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--verify-only", action="store_true", help="recheck saved winning configurations without retuning")
    args = parser.parse_args()
    saved = json.loads(args.json.read_text()) if args.verify_only else []
    from freetoken.kernel.triton.moe_shared_gate import shared_gate_mul_add, shared_gate_sigmoid
    from freetoken.kernel.triton.activation import swiglu_clamp_and_mul
    from freetoken.kernel import ggml

    torch.manual_seed(65)
    results = []
    for width in args.widths:
        for rows in args.rows:
            dtype = torch.float16
            def tensor(*shape, scale=1.0):
                return torch.randn(*shape, device="cuda", dtype=dtype) * scale

            feed = dict(x=tensor(rows, width, scale=0.1), w=tensor(width, scale=0.1),
                        routed=tensor(rows, width), shared=tensor(rows, width))
            specs = {name: TensorSpec(("h",) if name == "w" else ("m", "h"), dtype) for name in feed}
            cases = [
                ("scalar_gate", gate_formula, {"x": feed["x"], "w": feed["w"]},
                 {name: specs[name] for name in ("x", "w")}, {"h": width},
                 lambda: shared_gate_sigmoid(feed["x"], feed["w"]), False, 1),
                ("gate_and_epilogue", shared_formula, feed, specs, {"h": width},
                 lambda: shared_gate_mul_add(feed["routed"], feed["shared"], shared_gate_sigmoid(feed["x"], feed["w"])), False, 2),
            ]
            gu = tensor(rows, 2 * width, scale=12.0)
            for quantized in (False, True):
                cases.append(("clamped_swiglu_q8" if quantized else "clamped_swiglu", clamped_formula,
                              {"gu": gu}, {"gu": TensorSpec(("m", "j"), dtype)}, {"j": 2 * width},
                              lambda q=quantized: ggml.quantize_q8_1(swiglu_clamp_and_mul(gu)) if q else swiglu_clamp_and_mul(gu),
                              quantized, 2 if quantized else 1))
            for name, formula, inputs, input_specs, sizes, hand, quantized, launches in cases:
                graph = trace(formula, sizes=sizes, inputs=input_specs)
                expected = formula(**inputs)
                torch.testing.assert_close(reference.evaluate(graph, inputs)["output"], expected.reshape(rows, -1), rtol=0, atol=0)
                if quantized:
                    graph.output_q8("xq", graph.outputs.pop("output"))
                kernel = compile_graph(graph)
                previous = next((r for r in saved if (r["case"], r["width"], r["rows"]) == (name, width, rows)), None)
                if args.verify_only:
                    assert previous is not None, (name, width, rows)
                    configs = [KernelConfig(**config) for config in previous["configs"]]
                    generated_us = previous["generated_us"]
                else:
                    configs, generated_us = tune.tune_variant(kernel, [inputs] * 16)
                actual = kernel(inputs, configs)
                reference.check(graph, actual, inputs, rtol=2e-3, atol=2e-3)
                baseline = hand()
                parity = {}
                if quantized:
                    worst, fraction = reference.q8_code_delta(actual["xq"], baseline)
                    assert worst <= 1 and fraction < .01, (worst, fraction)
                    actual_headers, hand_headers = [buffer.view(rows, -1, 36)[..., :4].contiguous().view(torch.float16)
                                                   for buffer in (actual["xq"], baseline)]
                    torch.testing.assert_close(actual_headers, hand_headers, rtol=2e-3, atol=2e-3)
                    parity = dict(max_code_delta=worst, changed_code_fraction=fraction,
                                  max_scale_delta=float((actual_headers[..., 0].float() - hand_headers[..., 0].float()).abs().max()),
                                  max_sum_delta=float((actual_headers[..., 1].float() - hand_headers[..., 1].float()).abs().max()))
                else:
                    torch.testing.assert_close(actual["output"], baseline.reshape(rows, -1), rtol=2e-3, atol=2e-3)
                hand_us = previous["hand_us"] if args.verify_only else tune.time_us(lambda: [hand() for _ in range(16)]) / 16
                record = dict(case=name, width=width, rows=rows, generated_us=generated_us, hand_us=hand_us,
                              speedup=hand_us / generated_us, hand_launches=launches, generated_launches=len(kernel.built),
                              opportunities=opportunities(graph), configs=[vars(config) for config in configs], parity=parity)
                results.append(record)
                args.json.write_text(json.dumps(results, indent=2) + "\n")
                print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
