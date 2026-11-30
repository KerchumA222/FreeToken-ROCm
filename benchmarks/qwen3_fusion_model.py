"""Full Qwen3 checkpoint checks for traced glue, with library attention and linears.

Run while the GPU is exclusively available. Results include teacher-forced logits,
greedy sequences, and warmed cached decode timing for each implementation.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

from freetoken.fusion.compile import KernelConfig
from freetoken.models.qwen3.fusion import norm_kernel
from freetoken.kernel.triton.norm import rmsnorm


class NormAdapter(torch.nn.Module):
    def __init__(self, original, mode, baseline=None):
        super().__init__()
        self.weight = original.weight
        self.eps = original.variance_epsilon
        self.mode = mode
        self.original = original
        self.kernel = norm_kernel(self.weight.numel(), self.eps, self.weight.dtype, False) if mode.startswith("generated") else None
        if mode == "generated_before":
            self.kernel = baseline.compile_graph(self.kernel.plan.graph)
        self.configs = [KernelConfig(num_warps=4)]

    def forward(self, x):
        flat = x.reshape(-1, x.shape[-1])
        limit = 4 if self.mode == "generated_before" else 16
        if self.kernel is not None and flat.shape[0] <= limit:
            return self.kernel({"hidden_states": flat, "weight": self.weight}, self.configs)["output"].view_as(x)
        if self.mode == "hand":
            return rmsnorm(flat, self.weight, self.eps).view_as(x)
        return self.original(x)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--baseline-compiler", type=Path, help="compare the previous runtime and its four-row adapter guard")
    args = parser.parse_args()
    if args.steps < 1 or args.trials < 2:
        parser.error("steps must be positive and trials must include a warmup plus a measurement")
    baseline = None
    if args.baseline_compiler:
        spec = importlib.util.spec_from_file_location("freetoken.fusion._comparison_baseline", args.baseline_compiler)
        baseline = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = baseline
        spec.loader.exec_module(baseline)
    model = AutoModelForCausalLM.from_pretrained(args.checkpoint, torch_dtype=torch.float16,
                                                attn_implementation="eager").eval().cuda()
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    originals = [(parent, name, child) for parent in model.modules()
                 for name, child in parent.named_children() if isinstance(child, Qwen3RMSNorm)]
    prompts = ["The capital of France is", "def fibonacci(n):", "What is 17 plus 25?", "Explain why the sky looks blue."]
    results = {"checkpoint": args.checkpoint, "dtype": "float16", "prompts": prompts, "modes": {}}
    reference_logits = []
    reference_decode = []
    results["timing_contract"] = "fixed reference token ids, same prompts and cache lengths, eager forward, first trial warmup"
    results["device"] = torch.cuda.get_device_name(0)
    results["torch"] = torch.__version__
    results["generated_max_flat_rows"] = 16
    results["baseline_compiler"] = str(args.baseline_compiler)
    arms = ["reference", "hand", "generated", "hand_repeat", "generated_repeat", "hand_final"]
    if baseline:
        arms.insert(2, "generated_before")
        arms.insert(5, "generated_before_repeat")
    for arm in arms:
        mode = "generated_before" if arm.startswith("generated_before") else arm.split("_")[0]
        for parent, name, child in originals:
            setattr(parent, name, child if mode == "reference" else NormAdapter(child, mode, baseline))
        outputs, comparisons, latencies = [], [], []
        for index, prompt in enumerate(prompts):
            ids = tokenizer(prompt, return_tensors="pt").input_ids.cuda()
            logits = model(ids, use_cache=False).logits.float()
            if mode == "reference":
                reference_logits.append(logits.cpu())
            ref = reference_logits[index].cuda()
            comparisons.append({"max_abs": float((logits - ref).abs().max()),
                                "rms": float((logits - ref).square().mean().sqrt()),
                                "top1_agreement": float((logits.argmax(-1) == ref.argmax(-1)).float().mean())})
            # Cached greedy generation tests accumulated numerical effects.
            generated = model.generate(ids, max_new_tokens=args.steps, min_new_tokens=args.steps, do_sample=False)
            outputs.append(generated[0, ids.shape[1]:].tolist())
            # Replay the same reference tokens in every arm so logit errors do
            # not compare different histories after a greedy token diverges.
            cache = model(ids, use_cache=True).past_key_values
            decode_logits = []
            for token_id in results["modes"].get("reference", {}).get("token_ids", outputs)[index][:16]:
                token = torch.tensor([[token_id]], device="cuda")
                out = model(token, past_key_values=cache, use_cache=True)
                cache = out.past_key_values
                decode_logits.append(out.logits[:, -1].float())
            decode_logits = torch.cat(decode_logits)
            if mode == "reference":
                reference_decode.append(decode_logits.cpu())
            ref_decode = reference_decode[index].cuda()
            comparisons[-1]["decode_max_abs"] = float((decode_logits - ref_decode).abs().max())
            comparisons[-1]["decode_rms"] = float((decode_logits - ref_decode).square().mean().sqrt())
            comparisons[-1]["decode_top1_agreement"] = float((decode_logits.argmax(-1) == ref_decode.argmax(-1)).float().mean())
            fixed_ids = results["modes"].get("reference", {}).get("token_ids", outputs)[index]
            fixed_tokens = [torch.tensor([[t]], device="cuda") for t in fixed_ids]
            assert len(fixed_tokens) == args.steps
            for trial in range(args.trials):
                cache = model(ids, use_cache=True).past_key_values
                torch.cuda.synchronize()
                start = time.perf_counter()
                for token in fixed_tokens:
                    out = model(token, past_key_values=cache, use_cache=True)
                    cache = out.past_key_values
                torch.cuda.synchronize()
                if trial:
                    latencies.append((time.perf_counter() - start) * 1000 / len(fixed_tokens))
        results["modes"][arm] = {"logit_comparisons": comparisons, "token_ids": outputs,
                                  "decode_ms_per_token": latencies,
                                  "text": [tokenizer.decode(ids, skip_special_tokens=True) for ids in outputs]}
        args.json.write_text(json.dumps(results, indent=2) + "\n")
        print(arm, comparisons, latencies, flush=True)


if __name__ == "__main__":
    main()
