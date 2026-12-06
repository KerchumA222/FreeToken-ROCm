"""Decode speed and MTP acceptance per core pass count T of a looped model (--loop-adapter) on a running server.

    python benchmarks/loop_bench.py [URL] [--passes 1,2,3] [--tokens 256] [--runs 2] [--json OUT]

The server must run with --enable-timings-report: every figure comes from the per-request ``timings`` block (streamed with
``timings_per_token``), so tok/s is
(tokens - 1) / predicted_ms, the scheduler's span from the first to the last committed token of that request (the decode
steps and the scheduling between them; no prefill, queueing, HTTP or detokenizing). Requests are greedy, thinking off,
``ignore_eos``, with T set by the ``loop_passes`` request field. Scenarios per T: one request alone, two concurrent requests at
that T; then the mixed pair T=1 + T=max. A pair's combined rate is the sum of its two requests' rates, which is a batch rate
only while both decode together: each row records how much their streams overlapped and warns below 90%. MTP acceptance is draft_n_accepted / draft_n summed over the scenario's requests (absent without MTP).
Run it against an otherwise idle server: other traffic shares the batches.
"""
from __future__ import annotations

import argparse
import json
import statistics
import threading
import time
import urllib.request

PROMPTS = [
    "Write a Python class implementing an LRU cache with get and put, with docstrings and a short usage example.",
    "Explain how a B-tree differs from a binary search tree and when a database would choose one.",
    "Write a Go HTTP handler that streams a large file with range request support, and note the headers it must set.",
    "Describe step by step how TCP establishes and closes a connection, including the flags involved.",
]


def complete(url: str, prompt: str, passes: int, tokens: int) -> dict:
    # streamed with per-token timings: the last chunk carrying a timings block has the request's final counts
    body = {
        "model": "default", "messages": [{"role": "user", "content": prompt}], "max_tokens": tokens, "temperature": 0,
        "ignore_eos": True, "loop_passes": passes, "chat_template_kwargs": {"enable_thinking": False},
        "stream": True, "timings_per_token": True,
    }
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t = first = last = None
    with urllib.request.urlopen(req, timeout=1800) as response:
        for line in response:
            if line.startswith(b"data:") and line.strip() != b"data: [DONE]":
                t = json.loads(line[5:]).get("timings") or t
                last = time.monotonic()
                first = first or last
    if t is None:
        raise SystemExit("no timings in the response: start the server with --enable-timings-report")
    steps = t["predicted_n"] - 1
    return {"T": passes, "tokens": t["predicted_n"], "decode_ms": t["predicted_ms"],
            "tok_s": 1e3 * steps / t["predicted_ms"] if t["predicted_ms"] > 0 else 0.0,
            "draft_n": t.get("draft_n", 0), "draft_accepted": t.get("draft_n_accepted", 0), "span": (first, last)}


def concurrent(url: str, jobs: list[tuple[str, int]], tokens: int) -> list[dict]:
    results: list[dict | None] = [None] * len(jobs)

    def run(i: int, prompt: str, passes: int) -> None:
        results[i] = complete(url, prompt, passes, tokens)

    threads = [threading.Thread(target=run, args=(i, *job)) for i, job in enumerate(jobs)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    if any(r is None for r in results):
        raise SystemExit("a concurrent request failed")
    return results


def overlap(rs: list[dict]) -> float:
    """How much of a round's streaming the requests shared: the common span of their first-to-last chunk (client clock)
    over the whole span; 1.0 for a lone request."""
    starts, ends = [r["span"][0] for r in rs], [r["span"][1] for r in rs]
    whole = max(ends) - min(starts)
    return 1.0 if len(rs) == 1 or whole <= 0 else max(0.0, min(ends) - max(starts)) / whole


def summary(name: str, rounds: list[list[dict]]) -> dict:
    """Per round the combined rate (sum over its requests), then the median over rounds; acceptance over every request.
    The sum is a batch rate only while the requests decode together, so the row carries their overlap and warns below 90%."""
    combined = [sum(r["tok_s"] for r in rs) for rs in rounds]
    shared = min(overlap(rs) for rs in rounds)
    per_req = [r["tok_s"] for rs in rounds for r in rs]
    drafts = sum(r["draft_n"] for rs in rounds for r in rs)
    accepted = sum(r["draft_accepted"] for rs in rounds for r in rs)
    row = {"scenario": name, "rounds": len(rounds), "combined_tok_s": statistics.median(combined), "min_overlap": shared,
           "per_request_tok_s": [round(x, 1) for x in per_req],
           "accept": accepted / drafts if drafts else None,
           "per_request_accept": [round(r["draft_accepted"] / r["draft_n"], 3) if r["draft_n"] else None for rs in rounds for r in rs]}
    acc = "-" if row["accept"] is None else f"{row['accept']:.0%}"
    warn = f"  WARNING: requests overlapped only {shared:.0%}, the sum is not a batch rate" if shared < 0.9 else ""
    print(f"{name:<14} {row['combined_tok_s']:7.1f} tok/s  per request {row['per_request_tok_s']}  MTP accept {acc}{warn}",
          flush=True)
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url", nargs="?", default="http://127.0.0.1:8001")
    ap.add_argument("--passes", default="1,2,3", help="comma-separated pass counts")
    ap.add_argument("--tokens", type=int, default=256, help="tokens per request")
    ap.add_argument("--runs", type=int, default=2, help="rounds per scenario")
    ap.add_argument("--json", help="write the rows here")
    args = ap.parse_args()
    url = args.url.rstrip("/")
    passes = [int(p) for p in args.passes.split(",")]

    complete(url, PROMPTS[0], passes[0], 16)  # warm up: first-use kernels and caches
    rows = []
    for T in passes:
        rows.append(summary(f"lone T={T}", [[complete(url, PROMPTS[i % len(PROMPTS)], T, args.tokens)] for i in range(args.runs)]))
    for T in passes:
        rounds = [concurrent(url, [(PROMPTS[(2 * i) % len(PROMPTS)], T), (PROMPTS[(2 * i + 1) % len(PROMPTS)], T)], args.tokens)
                  for i in range(args.runs)]
        rows.append(summary(f"pair T={T}", rounds))
    lo, hi = min(passes), max(passes)
    if lo != hi:
        rounds = [concurrent(url, [(PROMPTS[(2 * i) % len(PROMPTS)], lo), (PROMPTS[(2 * i + 1) % len(PROMPTS)], hi)], args.tokens)
                  for i in range(args.runs)]
        rows.append(summary(f"mixed T={lo}+{hi}", rounds))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
