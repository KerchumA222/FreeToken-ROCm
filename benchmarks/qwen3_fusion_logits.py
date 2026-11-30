"""Check actual FreeToken prefill and cached decode logits against Transformers."""

import argparse
import json
from pathlib import Path

import torch


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    from freetoken.core import Batch, Req, SamplingParams
    from freetoken.distributed import DistributedInfo
    from freetoken.engine.config import EngineConfig
    from freetoken.engine.engine import Engine
    from transformers import AutoModelForCausalLM, AutoTokenizer

    engine = Engine(EngineConfig(model_path=args.checkpoint, tp_info=DistributedInfo(0, 1),
                                dtype=torch.float16, memory_ratio=0.4, max_running_req=1,
                                attention_backend="triton", max_seq_len_override=1024, cuda_graph_max_bs=1))
    reference = AutoModelForCausalLM.from_pretrained(args.checkpoint, dtype=torch.float16,
                                                    attn_implementation="eager").eval().cuda()
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    results = []
    engine.page_table[0, :1024] = torch.arange(1024, dtype=torch.int32, device="cuda")
    prompts = ["The capital of France is", "def fibonacci(n):", "What is 17 plus 25?", "Explain why the sky looks blue."]
    for prompt in prompts:
        ids = tokenizer(prompt, return_tensors="pt").input_ids.cuda()
        req = Req(input_ids=ids[0].cpu().to(torch.int32), table_idx=0, cached_len=0, output_len=32,
                  uid=0, sampling_params=SamplingParams(), cache_handle=None)
        cache = None
        token = ids
        comparisons = []
        for step in range(17):
            if step:
                req.append_host(token[0].cpu().to(torch.int32))
                req.complete_one()
            batch = Batch(reqs=[req], phase="prefill" if step == 0 else "decode")
            batch.padded_reqs = [req]
            batch.input_ids = token.flatten().to(torch.int32)
            batch.positions = torch.arange(req.cached_len, req.device_len, dtype=torch.int32, device="cuda")
            batch.out_loc = engine.page_table[0, req.cached_len:req.device_len]
            batch.active_table_idx = torch.zeros(1, dtype=torch.int64, device="cuda")
            engine.attn_backend.prepare_metadata(batch)
            actual = engine.forward_logits(batch).float().clone()
            out = reference(token, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            expected = out.logits[:, -1].float()
            comparisons.append(dict(step=step, max_abs=float((actual - expected).abs().max()),
                                    rms=float((actual - expected).square().mean().sqrt()),
                                    top1_equal=bool((actual.argmax(-1) == expected.argmax(-1)).all())))
            token = expected.argmax(-1, keepdim=True)
        results.append(dict(prompt=prompt, comparisons=comparisons))
        args.json.write_text(json.dumps(results, indent=2) + "\n")
        print(prompt, comparisons, flush=True)


if __name__ == "__main__":
    main()
