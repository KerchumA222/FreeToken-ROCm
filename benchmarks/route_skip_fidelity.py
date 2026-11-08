"""Fidelity of a routing setting (bias, skip or neither) against the unmodified router, on real decode steps.

Run once against a baseline server to record greedy continuations, then against each arm with ``--reference``:

    python benchmarks/route_skip_fidelity.py --label base --out base_fid.json
    python benchmarks/route_skip_fidelity.py --label skip0.5 --out skip0.5_fid.json --reference base_fid.json

At a word boundary of the baseline's text the context is reset to that text (a prefill, which neither the bias
nor the skip touches) and the server decodes ``--window`` tokens greedily; the score is how much of the baseline's
next few characters it reproduces. Only the decode steps carry the approximation, so the arm is scored on the
baseline's own text rather than on text it drifted into. A one-token extension would not do: the hybrid model's
prefix cache restores state only at page boundaries, so such a request re-prefills and never reaches the decode path.
Replaying the baseline against itself gives the noise floor, so read an arm against that.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import urllib.request
from pathlib import Path

PROMPTS = [
    "Write a Python function that merges two sorted lists into one sorted list without using sort().",
    "Explain in a few sentences why a hash map lookup is O(1) on average but O(n) in the worst case.",
    "Write a C# method that returns the longest common prefix of an array of strings.",
    "A rectangle has a perimeter of 54 and its length is twice its width. Find the area, showing each step.",
    "Write a SQL query that returns the second highest salary from an Employee table, handling ties.",
    "Describe how a binary search tree insertion works and write the recursive code in Rust.",
    "Write a JavaScript function that debounces another function, with a short usage example.",
    "Two trains leave cities 300 km apart at the same time heading toward each other at 70 and 80 km/h. When do they meet?",
]
TEMPLATE = "<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def complete(base: str, model: str, prompt: str, max_tokens: int) -> str:
    body = {"model": model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0}
    req = urllib.request.Request(f"{base}/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=3600))["choices"][0]["text"]


def cuts(text: str) -> list[int]:
    """Offsets just before a space or newline that follows a word: where the next token starts."""
    return [m.start() for m in re.finditer(r"(?<=\S)(?=[ \n])", text)]


def record(base: str, model: str, tokens: int) -> list[dict]:
    return [{"prompt": TEMPLATE.format(q=q), "text": complete(base, model, TEMPLATE.format(q=q), tokens)} for q in PROMPTS]


def replay(base: str, model: str, ref: list[dict], windows: int, window: int) -> list[list[float]]:
    out = []
    for item in ref:
        text = item["text"]
        points = cuts(text)
        # evenly spread, skipping the first words (too little context) and the tail (no room for a full window)
        points = [c for c in points if 40 <= c <= len(text) - 6 * window]
        step = max(1, len(points) // windows)
        scores = []
        for cut in points[::step][:windows]:
            got = complete(base, model, item["prompt"] + text[:cut], window)
            want = text[cut:cut + len(got)]
            n = next((i for i, (x, y) in enumerate(zip(got, want)) if x != y), len(got))
            scores.append(n / max(len(got), 1))
        out.append(scores)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-url", default="http://127.0.0.1:8118")
    p.add_argument("--model", default="qwen3.8-flash-next")
    p.add_argument("--label", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--reference", help="a previous run's --out (recorded on the baseline server)")
    p.add_argument("--tokens", type=int, default=200, help="reference continuation length per prompt")
    p.add_argument("--windows", type=int, default=20, help="decode windows replayed per prompt")
    p.add_argument("--window", type=int, default=12, help="tokens decoded per window")
    a = p.parse_args()

    if not a.reference:
        ref = record(a.base_url, a.model, a.tokens)
        Path(a.out).write_text(json.dumps({"label": a.label, "reference": ref}))
        print(f"{a.label}: recorded {len(ref)} reference continuations, {sum(len(cuts(r['text'])) for r in ref)} cut points")
        return
    ref = json.load(open(a.reference))["reference"]
    scores = replay(a.base_url, a.model, ref, a.windows, a.window)
    flat = [x for run in scores for x in run]
    result = {"label": a.label, "windows": len(flat), "mean_match": statistics.mean(flat) if flat else None,
              "exact_windows": statistics.mean(x >= 0.999 for x in flat) if flat else None,
              "per_prompt": [statistics.mean(run) if run else None for run in scores]}
    Path(a.out).write_text(json.dumps(result, indent=1))
    print(f"{a.label}: {result['mean_match']:.3f} of the baseline's next characters reproduced, "
          f"{result['exact_windows']:.3f} of {result['windows']} windows exact")


if __name__ == "__main__":
    main()
