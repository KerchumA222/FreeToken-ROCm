"""Interleave FreeToken Qwen3 baseline and traced glue through the serving path."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import time
import urllib.request

_helpers = runpy.run_path(str(Path(__file__).with_name("bench_decode_moe.py")))
free_port, get_json, stop_server, wait_ready = (_helpers[name] for name in ("free_port", "get_json", "stop_server", "wait_ready"))


def request(origin, model_id, prompt, tokens):
    body = dict(model=model_id, messages=[{"role": "user", "content": prompt}], temperature=0,
                max_tokens=tokens, ignore_eos=True, stream=True, stream_options={"include_usage": True},
                chat_template_kwargs={"enable_thinking": False})
    req = urllib.request.Request(origin + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    stamps, text, usage = [], [], None
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180) as response:
        for line in response:
            if not line.startswith(b"data:") or line.strip() == b"data: [DONE]":
                continue
            event = json.loads(line[5:])
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                piece = delta.get("reasoning_content") or delta.get("content")
                if piece:
                    stamps.append(time.perf_counter())
                    text.append(piece)
    assert usage and len(stamps) >= 2
    return dict(text="".join(text), sha256=hashlib.sha256("".join(text).encode()).hexdigest(), usage=usage,
                tok_s=(usage["completion_tokens"] - 1) / (stamps[-1] - stamps[0]),
                ttft_ms=(stamps[0] - start) * 1000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=64)
    args = parser.parse_args()
    prompts = ["What is 17 plus 25? Answer with just the number.",
               "What is the capital of France? Answer in one sentence.",
               "Write a Python function that returns the square of its input."]
    results = []
    for arm, enabled in enumerate((False, True, True, False)):
        port = free_port()
        origin = f"http://127.0.0.1:{port}"
        cmd = [sys.executable, "-m", "freetoken.cli", "serve", "--model", args.checkpoint,
               "--host", "127.0.0.1", "--port", str(port), "--dtype", "float16",
               "--attention-backend", "triton", "--memory-ratio", "0.4",
               "--max-running-requests", "1", "--max-seq-len-override", "2048",
               "--cuda-graph-max-bs", "1", "--max-prefill-length", "512"]
        env = os.environ | {"FT_QWEN3_FUSE": str(int(enabled))}
        log_fd, log_name = tempfile.mkstemp(prefix="qwen3-fusion-serve-", suffix=".log")
        os.close(log_fd)
        log_path = Path(log_name)
        with log_path.open("wb") as log:
            proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                wait_ready(origin, proc, str(log_path), 240)
                model_id = get_json(origin + "/v1/models")["data"][0]["id"]
                for prompt in prompts:
                    request(origin, model_id, prompt, args.tokens)
                runs = []
                for repeat in range(2):
                    for prompt in prompts:
                        runs.append(dict(prompt=prompt, repeat=repeat, **request(origin, model_id, prompt, args.tokens)))
                results.append(dict(arm=arm, enabled=enabled, log=str(log_path), runs=runs))
                args.json.write_text(json.dumps(results, indent=2) + "\n")
                print(arm, enabled, [(r["tok_s"], r["sha256"][:12]) for r in runs], flush=True)
            finally:
                stop_server(proc)


if __name__ == "__main__":
    main()
