"""Streaming decode-speed client for a running `ft serve`: one warmup request, then RUNS measured ones.

decode_tok_s = (completion_tokens - 1) / (t_last_event - t_first_event), the same method as bench_decode_moe.py.

Usage: python benchmarks/dsv41_decode.py PORT [TOKENS] [RUNS]
"""

import hashlib
import json
import sys
import time
import urllib.request

PROMPT = (
    "Find the sum of all integer bases b > 9 for which 17_b is a divisor of 97_b. "
    "Think step by step and show your reasoning."
)


def one(port: int, n_tok: int) -> dict:
    body = {
        "model": "x", "messages": [{"role": "user", "content": PROMPT}], "stream": True,
        "stream_options": {"include_usage": True}, "max_tokens": n_tok, "temperature": 0.0, "ignore_eos": True,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    t0, stamps, text, usage = time.time(), [], [], None
    with urllib.request.urlopen(req, timeout=3600) as resp:
        for line in resp:
            line = line.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            event = json.loads(line[5:])
            usage = event.get("usage") or usage
            choices = event.get("choices") or []
            delta = choices[0].get("delta", {}) if choices else {}
            piece = delta.get("content") or delta.get("reasoning_content")
            if piece:
                stamps.append(time.time())
                text.append(piece)
    n = (usage or {}).get("completion_tokens", len(stamps))
    rate = (n - 1) / (stamps[-1] - stamps[0]) if len(stamps) > 1 else 0.0
    return {
        "decode_tok_s": round(rate, 3), "completion_tokens": n, "ttft_s": round(stamps[0] - t0, 2) if stamps else None,
        "sha1": hashlib.sha1("".join(text).encode()).hexdigest()[:12],
    }


if __name__ == "__main__":
    port, n_tok, runs = int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 128, int(sys.argv[3]) if len(sys.argv) > 3 else 3
    print(json.dumps({"warmup": one(port, n_tok)}), flush=True)
    for i in range(runs):
        print(json.dumps({"run": i + 1, **one(port, n_tok)}), flush=True)
