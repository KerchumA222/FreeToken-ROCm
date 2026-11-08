"""Prefill speed and long-context quality of a routing setting, on documents the server has never seen.

    python benchmarks/route_skip_prefill.py --label base --out base_prefill.json --source-dir python
    python benchmarks/route_skip_prefill.py --label skip --out skip_prefill.json --source-dir python --reference base_prefill.json

Each case is a slice of the source tree (a fixed offset per size and trial, so every arm reads the same text) with a
passcode planted part-way in. The prompt is sent alone with one output token to time the prefill (the prefix cache
cannot help: the slices differ), then again with a question appended: the passcode, and a one-sentence summary whose
greedy text is compared with the reference arm's. The retrieval catches a prefill that lost a detail; the summary
catches one that drifted. Any approximation applies to every chunk of the prompt, so both are scored after the whole
prompt went through it.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.request
from pathlib import Path

PREFIX = "<|im_start|>user\n"
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
CHARS_PER_TOKEN = 3.6


def post(base: str, model: str, prompt: str, max_tokens: int) -> tuple[dict, float]:
    body = {"model": model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0}
    req = urllib.request.Request(f"{base}/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    start = time.perf_counter()
    reply = json.load(urllib.request.urlopen(req, timeout=3600))
    return reply, time.perf_counter() - start


def corpus(root: Path) -> str:
    files = sorted(p for p in root.rglob("*") if p.suffix in {".py", ".md"} and p.stat().st_size > 2000 and "__pycache__" not in p.parts)
    return "\n\n".join(f"### {p.relative_to(root)}\n{p.read_text(errors='ignore')}" for p in files)


def document(text: str, tokens: int, trial: int, passcode: str) -> str:
    size = int(tokens * CHARS_PER_TOKEN)
    start = (trial * 7919 * size + tokens * 104729) % max(len(text) - size, 1)
    start = text.find("\n\n###", start)
    body = text[start: start + size]
    cut = body.find("\n", len(body) * 2 // 5)
    return f"{body[:cut]}\nNOTE: the deployment passcode is {passcode}.\n{body[cut:]}"


def common_prefix(a: str, b: str) -> float:
    n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return n / max(len(a), 1)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-url", default="http://127.0.0.1:8118")
    p.add_argument("--model", default="qwen3.8-flash-next")
    p.add_argument("--label", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--source-dir", required=True)
    p.add_argument("--reference", help="a previous run's --out to score the summaries against")
    p.add_argument("--sizes", default="2000,8000", help="comma-separated prompt lengths in tokens")
    p.add_argument("--trials", type=int, default=3)
    a = p.parse_args()

    text = corpus(Path(a.source_dir))
    ref = {(c["tokens"], c["trial"]): c for c in json.load(open(a.reference))["cases"]} if a.reference else {}
    post(a.base_url, a.model, PREFIX + "Say hello." + SUFFIX, 4)  # warm the graphs and kernels outside the timing
    cases = []
    for tokens in (int(s) for s in a.sizes.split(",")):
        for trial in range(a.trials):
            passcode = f"ORCHID-{4400 + 31 * trial + tokens % 97}"
            doc = document(text, tokens, trial, passcode)
            head = "Read this source text.\n\n" + doc
            reply, seconds = post(a.base_url, a.model, PREFIX + head, 1)
            prompt_tokens = reply["usage"]["prompt_tokens"]
            tail = "\n\nWhat is the deployment passcode mentioned in the text above? Answer with the passcode only."
            ask = PREFIX + head + tail + SUFFIX
            found = post(a.base_url, a.model, ask, 16)[0]["choices"][0]["text"]
            tail = "\n\nSummarize in two sentences what the text above is about."
            summary = post(a.base_url, a.model, PREFIX + head + tail + SUFFIX, 60)[0]["choices"][0]["text"]
            case = {"tokens": tokens, "trial": trial, "prompt_tokens": prompt_tokens, "prefill_s": seconds,
                    "prefill_tok_s": prompt_tokens / seconds, "passcode_found": passcode in found, "summary": summary}
            if (tokens, trial) in ref:
                case["summary_match"] = common_prefix(summary, ref[(tokens, trial)]["summary"])
            cases.append(case)
            print(f"{a.label}: {tokens} trial {trial}: {prompt_tokens} tokens in {seconds:.1f} s = {case['prefill_tok_s']:.0f} tok/s, "
                  f"passcode {'ok' if case['passcode_found'] else 'MISSED'}" + (f", summary match {case['summary_match']:.2f}" if 'summary_match' in case else ""), flush=True)
    by_size = {}
    for tokens in sorted({c["tokens"] for c in cases}):
        rows = [c for c in cases if c["tokens"] == tokens]
        by_size[tokens] = {"tok_s": statistics.mean(c["prefill_tok_s"] for c in rows), "passcode": sum(c["passcode_found"] for c in rows) / len(rows),
                           "summary_match": statistics.mean(c["summary_match"] for c in rows) if all("summary_match" in c for c in rows) else None}
    Path(a.out).write_text(json.dumps({"label": a.label, "by_size": by_size, "cases": cases}, indent=1))
    for tokens, row in by_size.items():
        print(f"{a.label}: ~{tokens} tokens: {row['tok_s']:.0f} tok/s prefill, passcode {row['passcode']:.2f}"
              + (f", summary match {row['summary_match']:.3f}" if row["summary_match"] is not None else ""))


if __name__ == "__main__":
    main()
