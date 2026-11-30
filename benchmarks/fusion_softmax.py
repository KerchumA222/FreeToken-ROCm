"""Compare generated softmax-pooling and LayerNorm regions with hand-tuned kernels."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from freetoken.fusion import reference, tune
from freetoken.fusion.analyze import opportunities
from freetoken.fusion.compile import compile_graph
from freetoken.fusion.trace import TensorSpec, trace


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    from freetoken.kernel.triton.dsv4.compress import gated_pool
    from freetoken.kernel.triton.norm import rmsnorm
    from freetoken.kernel.fla.layernorm_gated import rms_norm_gated
    from freetoken.kernel import ggml

    torch.manual_seed(81)
    results = []

    def measure(name, graph, feed, expected, hand, quantized, metadata):
        torch.testing.assert_close(reference.evaluate(graph, feed)["output"], expected, rtol=2e-3, atol=2e-3)
        if quantized:
            graph.output_q8("xq", graph.outputs.pop("output"))
        kernel = compile_graph(graph)
        output_name = "xq" if quantized else "output"
        choice = tune.choose_with_fallback(kernel, [feed] * 16, lambda inputs: {output_name: hand(inputs)})
        configs, generated_us = choice.configs, choice.generated_us
        actual = kernel(feed, configs)
        reference.check(graph, actual, feed, rtol=2e-3, atol=2e-3)
        baseline = hand(feed)
        parity = {}
        if quantized:
            delta, fraction = reference.q8_code_delta(actual["xq"], baseline)
            assert delta <= 1 and fraction < .01, (delta, fraction)
            headers = [buffer.view(buffer.shape[0], -1, 36)[..., :4].contiguous().view(torch.float16)
                       for buffer in (actual["xq"], baseline)]
            torch.testing.assert_close(*headers, rtol=2e-3, atol=2e-3)
            parity = dict(code_delta=delta, changed_code_fraction=fraction)
        else:
            torch.testing.assert_close(actual["output"], baseline, rtol=2e-3, atol=2e-3)
        reference.check(graph, choice(feed), feed, rtol=2e-3, atol=2e-3)
        hand_us = choice.fallback_us
        result = dict(case=name, **metadata, generated_us=generated_us, hand_us=hand_us, speedup=hand_us/generated_us,
                      kernels=len(kernel.built), configs=[vars(c) for c in configs], parity=parity,
                      column_tiles=[b.outer_size for b in kernel.built],
                      opportunities=opportunities(graph), selected_backend=choice.backend)
        results.append(result)
        args.json.write_text(json.dumps(results, indent=2) + "\n")
        print(json.dumps(result), flush=True)

    for ratio in (4, 128):
        for rows in (1, 4):
            width = 512
            kv = torch.randn(rows, ratio, width, device="cuda")
            score = torch.randn_like(kv) * 5
            w = torch.randn(width, device="cuda", dtype=torch.float16) * .1 + 1
            for norm, quantized in ((False, False), (True, False), (True, True)):
                def formula(kv, score, w):
                    pooled = (kv * score.softmax(1)).sum(1).half()
                    if norm:
                        x = pooled.float()
                        return (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * w.float()).half()
                    return pooled

                def hand(inputs):
                    y = gated_pool(inputs["kv"].view(rows, ratio, width), inputs["score"].view(rows, ratio, width), torch.float16).view(rows, width)
                    if norm:
                        y = rmsnorm(y, inputs["w"], 1e-6)
                    return ggml.quantize_q8_1(y) if quantized else y

                graph = trace(formula, sizes={"r": ratio, "d": width}, inputs={
                    "kv": TensorSpec(("m", "r", "d"), torch.float32),
                    "score": TensorSpec(("m", "r", "d"), torch.float32),
                    "w": TensorSpec(("d",), torch.float16)})
                feed = {"kv": kv.flatten(1), "score": score.flatten(1)} | ({"w": w} if norm else {})
                name = "softmax_pool" + ("_norm" if norm else "") + ("_q8" if quantized else "")
                measure(name, graph, feed, formula(kv, score, w), hand, quantized, dict(ratio=ratio, rows=rows, width=width))

    for width in (512, 1024):
        for rows in (1, 4):
            x = torch.randn(rows, width, device="cuda", dtype=torch.float16)
            w = torch.randn(width, device="cuda", dtype=torch.float16) * .1 + 1
            b = torch.randn_like(w) * .1
            for quantized in (False, True):
                def formula(x, w, b):
                    return F.layer_norm(x, (width,), w, b, 1e-5)

                def hand(inputs):
                    y = rms_norm_gated(x=inputs["x"], weight=inputs["w"], bias=inputs["b"], eps=1e-5, is_rms_norm=False)
                    return ggml.quantize_q8_1(y) if quantized else y

                graph = trace(formula, sizes={"h": width}, inputs={
                    "x": TensorSpec(("m", "h"), torch.float16), "w": TensorSpec(("h",), torch.float16),
                    "b": TensorSpec(("h",), torch.float16)})
                measure("layernorm" + ("_q8" if quantized else ""), graph, {"x": x, "w": w, "b": b},
                        formula(x, w, b), hand, quantized, dict(rows=rows, width=width))


if __name__ == "__main__":
    main()
