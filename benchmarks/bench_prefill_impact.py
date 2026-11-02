#!/usr/bin/env python3
"""Measure what a prefill costs the decode that follows, and what it costs in cache.

The stock ``bench_decode_moe.py`` sends the same prompt for warmup and every measured
run, so every measured run after the first is a **prefix-cache hit**: no prefill, no
prefill-buffer invalidation. This driver sends a deliberate sequence instead:

    warm          a short prompt, decoded long enough to fill the GPU expert cache
    short         a *new* short prompt: real prefill, then decode
    short-cached  the same prompt again: prefix hit, so the same decode without prefill
    long          a new ~32k prompt: real prefill, then decode
    long-cached   the same 32k prompt again: prefix hit
    switch        a new prompt on a different subject: real prefill, then decode
    long2         a third new ~32k prompt, decoded long: the steady-state window

Each request is timed from the client, one stamp per streamed text event, so TTFT
(prefill + first token) and the inter-token intervals stay separated. Rows carry the
prompt and cached token counts, so a prefix-hit run can never be mistaken for a prefill.
Set ``--probe PATH`` to also write the server-side ``FT_CACHE_PROBE`` attribution.
Probed runs sync the host per sampled forward: read cache accounting from those, never
serving latency.

    python benchmarks/bench_prefill_impact.py --model <first shard> --label base \
        --out /tmp/ft-pack-bench/prefill-impact-base.jsonl --log-dir /tmp/ft-pack-bench
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_decode_moe as bdm  # noqa: E402  (sibling script holds the server plumbing)

NONCE = "Session {label}-{index}: "


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="checkpoint dir or first GGUF shard")
    p.add_argument("--aime", default=None, help="local AIME jsonl (see bench_decode_moe)")
    p.add_argument("--problem", type=int, default=0, help="AIME problem for the short prompts")
    p.add_argument("--switch-problem", type=int, default=3, help="problem for the switch prompt")
    p.add_argument("--label", default="run", help="tag written into every row")
    p.add_argument("--out", required=True, help="JSONL rows, appended")
    p.add_argument("--log-dir", default=None, help="keep the server log here")
    p.add_argument("--probe", default=None, help="FT_CACHE_PROBE path (attribution route)")
    p.add_argument("--backend", default="offload")
    p.add_argument("--decode", type=int, default=32, help="decode tokens for the short cases")
    p.add_argument("--decode-long", type=int, default=256, help="decode tokens for warm/long2")
    p.add_argument("--long-repeats", type=int, default=512, help="prompt repeats for ~32k")
    p.add_argument("--switch-repeats", type=int, default=128, help="prompt repeats for ~8k")
    p.add_argument("--kv-cache-dtype", default="turboquant_4bit_nc")
    p.add_argument("--ple-backend", default="disk")
    p.add_argument("--moe-host-cache-mem", default="24.2GiB")
    p.add_argument("--mem-ratio", type=float, default=0.96)
    p.add_argument("--max-seq-len", type=int, default=131072)
    p.add_argument("--kv-reserve-tokens", type=int, default=131072)
    p.add_argument("--speculative-draft-tokens", type=int, default=0)
    p.add_argument("--speculative-draft-path", default=None)
    p.add_argument("--gpu", default=None)
    p.add_argument("--server-timeout", type=float, default=900.0)
    p.add_argument("--sampled", action="store_true", default=False,
                   help="use the checkpoint's sampling; hashes stop being comparable across arms")
    p.add_argument("--skip", nargs="*", default=[], help="case names to skip")
    return p.parse_args(argv)


def serve_cmd(args: argparse.Namespace, port: int) -> list[str]:
    """The tuned recipe, plus the cache report the usage accounting needs."""
    ns = argparse.Namespace(
        model=args.model,
        max_seq_len=args.max_seq_len,
        decode=args.decode_long,
        mem_ratio=args.mem_ratio,
        no_graph=False,
        hybrid_fetch=-1,
        speculative_draft_tokens=args.speculative_draft_tokens,
        speculative_draft_path=args.speculative_draft_path,
        gpu=args.gpu,
        kv_cache_dtype=args.kv_cache_dtype,
        kv_reserve_tokens=args.kv_reserve_tokens,
        ple_backend=args.ple_backend,
        moe_host_cache_mem=args.moe_host_cache_mem,
        cache=0,
        cache_rate=None,
    )
    cmd = bdm.serve_cmd(ns, args.backend, port)
    cmd += ["--enable-cache-report"]
    return cmd


def cases(args: argparse.Namespace, texts: dict[int, str]) -> list[dict]:
    """The fixed sequence; identical text is what makes a case a prefix-cache hit."""
    short = texts[args.problem]
    other = texts[args.switch_problem]
    long_prompt = "\n".join([short] * args.long_repeats)
    switch_prompt = "\n".join([other] * args.switch_repeats)
    long2_prompt = "\n".join([texts[args.problem + 1]] * args.long_repeats)
    short_n = NONCE.format(label="short", index=0) + short
    long_n = NONCE.format(label="long", index=0) + long_prompt
    switch_n = NONCE.format(label="switch", index=0) + switch_prompt
    long2_n = NONCE.format(label="long2", index=0) + long2_prompt
    warm_n = NONCE.format(label="warm", index=0) + short
    return [
        {"case": "warm", "prompt": warm_n, "decode": args.decode_long, "warm": True,
         "prefill": True},
        {"case": "short", "prompt": short_n, "decode": args.decode, "prefill": True},
        {"case": "short-cached", "prompt": short_n, "decode": args.decode, "prefill": False},
        {"case": "long", "prompt": long_n, "decode": args.decode, "prefill": True},
        {"case": "long-cached", "prompt": long_n, "decode": args.decode, "prefill": False},
        {"case": "switch", "prompt": switch_n, "decode": args.decode, "prefill": True},
        {"case": "switch-cached", "prompt": switch_n, "decode": args.decode, "prefill": False},
        {"case": "long2", "prompt": long2_n, "decode": args.decode_long, "prefill": True},
    ]


def stream(origin: str, model_id: str, prompt: str, decode: int, sampling: dict) -> dict:
    body = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": decode,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": True},
        **sampling,
    }
    req = urllib.request.Request(
        f"{origin}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    stamps: list[float] = []
    pieces: list[str] = []
    usage: dict | None = None
    t0 = time.perf_counter()
    wall0 = time.time()
    try:
        resp = urllib.request.urlopen(req, timeout=3600)
    except Exception as exc:  # noqa: BLE001 -- surfaced with the server log by the caller
        raise RuntimeError(f"request failed: {exc!r}") from exc
    with resp:
        for raw in resp:
            line = raw.strip()
            if not line or not line.startswith(b"data:"):
                continue
            payload = line[len(b"data:"):].strip()
            if payload == b"[DONE]":
                break
            now = time.perf_counter()
            chunk = json.loads(payload)
            if chunk.get("usage"):
                usage = chunk["usage"]
            for choice in chunk.get("choices", []):
                delta = choice.get("delta") or {}
                text = delta.get("reasoning_content") or delta.get("content")
                if text:
                    stamps.append(now)
                    pieces.append(text)
    if usage is None:
        raise RuntimeError("stream ended without a usage chunk")
    return {"t0": t0, "wall0": wall0, "wall1": time.time(),
            "stamps": stamps, "text": "".join(pieces), "usage": usage}


def intervals(stamps: list[float]) -> dict:
    gaps = [(b - a) * 1e3 for a, b in zip(stamps, stamps[1:])]
    def window(lo: int, hi: int) -> dict:
        part = gaps[lo:hi]
        if not part:
            return {}
        part_sorted = sorted(part)
        return {
            "n": len(part),
            "mean_ms": sum(part) / len(part),
            "p50_ms": part_sorted[len(part_sorted) // 2],
            "p90_ms": part_sorted[int(len(part_sorted) * 0.9)],
        }
    return {
        "first8": window(0, 8),
        "first32": window(0, 32),
        "after128": window(128, len(gaps)),
        "all": window(0, len(gaps)),
        "gaps_ms": [round(g, 3) for g in gaps],
    }


def run(args: argparse.Namespace) -> int:
    problem_list = {i: bdm.load_problem(args.aime, i)[0]
                    for i in sorted({args.problem, args.switch_problem, args.problem + 1})}
    sampling, sampling_src = bdm.resolve_sampling(args.model, not args.sampled)
    port = bdm.free_port()
    origin = f"http://127.0.0.1:{port}"
    log_dir = Path(args.log_dir or Path(args.out).parent)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"prefill-impact-{args.label}.server.log"
    env = dict(os.environ)
    if args.probe:
        env["FT_CACHE_PROBE"] = args.probe
    print(f"[impact] label={args.label} sampling={sampling} <- {sampling_src}", flush=True)
    print(f"[impact] server log: {log_path}", flush=True)
    with open(log_path, "wb") as log_f:
        proc = subprocess.Popen(serve_cmd(args, port), stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, start_new_session=True, env=env)
        pump = threading.Thread(target=bdm.pump_output, args=(proc.stdout, log_f), daemon=True)
        pump.start()
        rows: list[dict] = []
        try:
            bdm.wait_ready(origin, proc, str(log_path), args.server_timeout)
            model_id = bdm.get_json(f"{origin}/v1/models")["data"][0]["id"]
            for case in cases(args, problem_list):
                if case["case"] in args.skip:
                    continue
                result = stream(origin, model_id, case["prompt"], case["decode"], sampling)
                stamps, usage = result["stamps"], result["usage"]
                if not stamps:
                    raise RuntimeError(f"{case['case']}: no token events")
                row = {
                    "kind": "case",
                    "label": args.label,
                    "case": case["case"],
                    "prefill_expected": case["prefill"],
                    "probe": args.probe or "",
                    "prompt_tokens": usage["prompt_tokens"],
                    "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
                    "completion_tokens": usage["completion_tokens"],
                    "events": len(stamps),
                    "ttft_ms": (stamps[0] - result["t0"]) * 1e3,
                    "wall0": result["wall0"],
                    "wall1": result["wall1"],
                    "decode_span_ms": (stamps[-1] - stamps[0]) * 1e3,
                    "output_sha1": hashlib.sha1(result["text"].encode()).hexdigest()[:12],
                    "text": result["text"],
                    "stamps_ms": [round((s - result["t0"]) * 1e3, 3) for s in stamps],
                    **intervals(stamps),
                }
                rows.append(row)
                _write(args.out, row)
                print(
                    f"[impact] {case['case']:<14} prompt {row['prompt_tokens']:>6} tok "
                    f"(cached {row['cached_tokens']:>6}) ttft {row['ttft_ms']:>8.1f} ms "
                    f"out {row['completion_tokens']:>4} first32 "
                    f"{row['first32'].get('mean_ms', 0):>6.2f} ms/tok "
                    f"all {row['all'].get('mean_ms', 0):>6.2f} sha1 {row['output_sha1']}",
                    flush=True,
                )
        finally:
            bdm.stop_server(proc)
            pump.join(timeout=10)
    return 0


def _write(path: str, row: dict) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def main(argv: list[str] | None = None) -> int:
    return run(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
