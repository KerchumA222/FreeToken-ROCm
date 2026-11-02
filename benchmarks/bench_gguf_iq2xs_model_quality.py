"""Compare baseline and IQ2_XS dequant/GEMM dispatch on one real GGUF model request.

Run this on a ROCm host with separate baseline and candidate FreeToken Python trees.
The script captures top-k next-token probabilities, greedy tokens, and generated text;
it is a quality probe, not a serving-speed benchmark.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import subprocess
import sys
import time
import urllib.request


DEFAULT_PROMPT = (
    "Write a Python function merge_intervals(intervals) that sorts intervals, merges "
    "overlapping or touching ranges, preserves the input, and handles an empty list. "
    "Explain the edge cases briefly."
)


def _request(origin: str, prompt: str, max_tokens: int) -> dict:
    request = urllib.request.Request(
        f"{origin}/v1/completions",
        data=json.dumps({
            "model": "quality-probe",
            "prompt": prompt,
            "max_tokens": max_tokens,
            "ignore_eos": True,
            "temperature": 0.0,
        }).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=1800) as response:
        return json.load(response)


def _run_arm(label: str, python_path: str, args) -> tuple[dict, dict]:
    log_path = f"{args.output_prefix}-{label}.server.log"
    dump_path = f"{args.output_prefix}-{label}.logprobs.jsonl"
    response_path = f"{args.output_prefix}-{label}.response.json"
    if any(os.path.exists(path) for path in (log_path, dump_path, response_path)):
        raise FileExistsError(f"refusing to overwrite artifacts for {label}: {log_path}")

    origin = f"http://127.0.0.1:{args.port}"
    command = [
        sys.executable, "-m", "freetoken.cli", "serve",
        "--model", args.model,
        "--host", "127.0.0.1", "--port", str(args.port),
        "--max-seq-len-override", str(args.max_seq_len),
        "--kv-reserve-tokens", str(args.max_seq_len),
        "--page-size", "64", "--memory-ratio", "0.92",
        "--kv-cache-dtype", "model", "--attention-backend", "auto",
        "--cuda-graph-max-bs", "0", "--moe-backend", "offload",
        "--moe-cache-auto", "--moe-host-cache-size", "2048",
        "--ple-backend", "disk", "--max-running-requests", "1",
    ]
    env = dict(
        os.environ,
        PYTHONPATH=python_path,
        FREETOKEN_DISK_TIER_GRAPH="1",
        FT_ROUTE_BIAS="0",
        FT_LOGPROB_DUMP=dump_path,
        FT_LOGPROB_TOPK="256",
    )
    with open(log_path, "w") as log:
        proc = subprocess.Popen(
            command, cwd=args.cwd, env=env, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            deadline = time.monotonic() + 600
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"{label} server exited with {proc.returncode}: {log_path}")
                try:
                    with urllib.request.urlopen(f"{origin}/health", timeout=3) as response:
                        if json.load(response).get("maintenance") == "serving":
                            break
                except (OSError, ValueError):
                    pass
                time.sleep(1)
            else:
                raise TimeoutError(f"{label} server did not become ready: {log_path}")

            result = _request(origin, args.prompt, args.max_tokens)
            with open(response_path, "w") as destination:
                json.dump(result, destination)
            with open(dump_path) as source:
                distributions = [json.loads(line) for line in source if line.strip()]
            if not distributions:
                raise RuntimeError(f"no logprob dump was written: {dump_path}")
            return result, distributions[0]
        finally:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=10)


def _topk_js(first: dict, second: dict) -> float:
    a = {token: math.exp(lp) for token, lp in zip(first["ids"], first["lp"])}
    b = {token: math.exp(lp) for token, lp in zip(second["ids"], second["lp"])}
    a[None] = max(0.0, 1.0 - sum(a.values()))
    b[None] = max(0.0, 1.0 - sum(b.values()))
    keys = set(a) | set(b)
    result = 0.0
    for token in keys:
        pa, pb = a.get(token, 0.0), b.get(token, 0.0)
        mean = 0.5 * (pa + pb)
        if pa > 0.0 and mean > 0.0:
            result += 0.5 * pa * math.log(pa / mean)
        if pb > 0.0 and mean > 0.0:
            result += 0.5 * pb * math.log(pb / mean)
    return result


def _first_divergence(first: list[dict], second: list[dict]) -> dict | None:
    for index, (left, right) in enumerate(zip(first, second)):
        if left["tok"] != right["tok"]:
            return {
                "index": index,
                "position": left["len"],
                "baseline_token": left["tok"],
                "candidate_token": right["tok"],
                "topk_js_nats": _topk_js(left, right),
            }
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="GGUF shard path")
    parser.add_argument("--baseline-python", required=True, help="baseline freetoken Python dir")
    parser.add_argument("--candidate-python", required=True, help="candidate freetoken Python dir")
    parser.add_argument("--cwd", required=True, help="working directory for the server")
    parser.add_argument("--output-prefix", required=True, help="new unique prefix for /tmp artifacts")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--max-seq-len", type=int, default=4096)
    parser.add_argument("--port", type=int, default=8143)
    args = parser.parse_args()

    baseline, baseline_first = _run_arm("baseline", args.baseline_python, args)
    baseline_tokens = baseline.get("usage", {}).get("prompt_tokens", 0)
    if not 24 <= baseline_tokens <= 64:
        raise ValueError(
            f"prompt tokenized to {baseline_tokens}; use --prompt to target 24-64 tokens"
        )
    candidate, candidate_first = _run_arm("candidate", args.candidate_python, args)
    if baseline.get("usage", {}).get("prompt_tokens") != candidate.get("usage", {}).get("prompt_tokens"):
        raise ValueError("baseline and candidate tokenized the prompt differently")
    first_text = baseline["choices"][0].get("text", "")
    second_text = candidate["choices"][0].get("text", "")
    divergence = _first_divergence(
        _load_dump(f"{args.output_prefix}-baseline.logprobs.jsonl"),
        _load_dump(f"{args.output_prefix}-candidate.logprobs.jsonl"),
    )
    print(json.dumps({
        "baseline_prompt_tokens": baseline.get("usage", {}).get("prompt_tokens"),
        "candidate_prompt_tokens": candidate.get("usage", {}).get("prompt_tokens"),
        "baseline_first_token": baseline_first["tok"],
        "candidate_first_token": candidate_first["tok"],
        "same_first_token": baseline_first["tok"] == candidate_first["tok"],
        "topk_js_nats": _topk_js(baseline_first, candidate_first),
        "first_greedy_divergence": divergence,
        "baseline_completion_tokens": baseline.get("usage", {}).get("completion_tokens"),
        "candidate_completion_tokens": candidate.get("usage", {}).get("completion_tokens"),
        "same_completion": first_text == second_text,
        "baseline_text": first_text[:1200],
        "candidate_text": second_text[:1200],
    }, indent=2))


def _load_dump(path: str) -> list[dict]:
    with open(path) as source:
        return [json.loads(line) for line in source if line.strip()]


if __name__ == "__main__":
    main()
