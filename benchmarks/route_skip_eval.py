"""Speed, quality and drift of one routing setting (bias, skip or neither) against a running server.

Start the server with the setting under test, then:

    python benchmarks/route_skip_eval.py --label skip0.3 --out skip0.3.json --server-log ~/fn-local.log \\
        [--baseline base.json]

Speed streams greedy code generations and times decode from the first token to the last. Quality sends the
checkable probes of ``route_bias_cases`` (coding, reasoning, retrieval) plus a short factual set, greedy,
several matched trials. Drift is how far each greedy generation follows the baseline's before diverging.
The probes are elementary checks, not a broad benchmark; read small differences with that in mind.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import statistics
import sys
import time
import urllib.request
from pathlib import Path

_spec = importlib.util.spec_from_file_location("route_bias_cases", Path(__file__).with_name("route_bias_cases.py"))
cases = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cases)

SPEED_PROMPTS = [
    "Write a Python class implementing an LRU cache with get and put, with docstrings, type hints and a usage example.",
    "Write a C# method that merges overlapping intervals, with XML doc comments, and explain its complexity.",
    "Write a Rust function that parses a CSV line into fields, handling quoted commas, with unit tests.",
]

QA = [
    ("What is 17 * 23? Answer with just the number.", r"\b391\b"),
    ("What is 1234 + 5678? Answer with just the number.", r"\b6912\b"),
    ("What is 2 to the power of 12? Answer with just the number.", r"\b4096\b"),
    ("A train travels 180 km in 2.5 hours. What is its average speed in km/h? Answer with just the number.", r"\b72\b"),
    ("If x + 7 = 19, what is x? Answer with just the number.", r"\b12\b"),
    ("What is the capital of Australia? Answer in one word.", r"Canberra"),
    ("What is the chemical symbol for gold? Answer with just the symbol.", r"\bAu\b"),
    ("Who wrote 'Pride and Prejudice'? Answer with just the name.", r"Austen"),
    ("What is the largest planet in our solar system? Answer in one word.", r"Jupiter"),
    ("In what year did the first human land on the Moon? Answer with just the year.", r"1969"),
    ("What does this Python print? `print(len([x for x in range(10) if x % 3 == 0]))` Answer with just the output.", r"\b4\b"),
    ("What does this Python print? `print('-'.join(sorted('cab')))` Answer with just the output.", r"a-b-c"),
    ("What does this JavaScript print? `console.log(typeof null)` Answer with just the output.", r"\bobject\b"),
    ("What HTTP status code means 'Not Found'? Answer with just the number.", r"\b404\b"),
    ("Which git command creates a new branch named feature and switches to it in one step? Answer with just the command.", r"git (checkout -b|switch -c) feature"),
    ("What keyword declares an asynchronous method in C#? Answer with just the keyword.", r"\basync\b"),
    ("Reverse the string 'stressed'. Answer with just the result.", r"\bdesserts\b"),
    ("List the first five prime numbers separated by commas, nothing else.", r"2,\s*3,\s*5,\s*7,\s*11"),
    ("Convert 255 to hexadecimal. Answer with just the value.", r"(0x)?[fF]{2}\b"),
    ("How many days are in a leap year? Answer with just the number.", r"\b366\b"),
]


def post(url: str, body: dict, stream: bool = False):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=3600)


def chat(base: str, model: str, prompt: str, max_tokens: int, effort: str | None = "low", thinking: bool | None = None) -> str:
    kwargs = {}
    if effort:
        kwargs["reasoning_effort"] = effort
    if thinking is not None:
        kwargs["enable_thinking"] = thinking
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": 0, "chat_template_kwargs": kwargs}
    msg = json.load(post(f"{base}/v1/chat/completions", body))["choices"][0]["message"]
    return msg.get("content") or ""


def stream_decode(base: str, model: str, prompt: str, max_tokens: int, temperature: float = 0.0) -> dict:
    """Greedy streamed generation; decode rate runs from the first token to the last, prefill excluded."""
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": temperature, "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"reasoning_effort": "low"}}
    t0 = time.perf_counter()
    first = last = None
    chunks, tokens, text = 0, None, []
    for raw in post(f"{base}/v1/chat/completions", body):
        line = raw.decode().strip()
        if not line.startswith("data:") or line.endswith("[DONE]"):
            continue
        event = json.loads(line[5:])
        if event.get("usage"):
            tokens = event["usage"].get("completion_tokens")
        for choice in event.get("choices", []):
            delta = choice.get("delta", {})
            piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
            if piece:
                now = time.perf_counter()
                first = first or now
                last = now
                chunks += 1
                text.append(piece)
    n = tokens or chunks
    return {"tokens": n, "ttft_s": (first or t0) - t0, "decode_tps": (n - 1) / (last - first) if first and last and last > first else 0.0,
            "text": "".join(text)}


def loose_json(answer: str) -> str:
    """The sweep's rule is bare JSON; a fenced object is accepted so one stray fence does not zero a trial."""
    a = answer.strip()
    m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", a, re.S)
    return m.group(1) if m else a


def quality(base: str, model: str, trials: int, repeats: int) -> dict:
    out = {}
    for kind in ("coding", "reasoning", "retrieval"):
        truth = cases.expected(kind)
        runs = []
        for trial in range(trials):
            reps = repeats * 3 if kind == "retrieval" else repeats
            answer = chat(base, model, cases.content(kind, trial, reps), 2048)
            s = cases.score(loose_json(answer), truth)
            runs.append({"correct": s["correct"], "total": s["total"], "valid": s["valid_json_object"], "exact": s["exact_match"], "answer": answer})
        out[kind] = {"correct": sum(r["correct"] for r in runs), "total": sum(r["total"] for r in runs),
                     "valid": sum(r["valid"] for r in runs), "trials": trials, "runs": runs}
    answers = []
    ok = 0
    for q, pat in QA:
        a = chat(base, model, q, 64, effort=None, thinking=False)
        ok += bool(re.search(pat, a))
        answers.append(a)
    out["qa"] = {"correct": ok, "total": len(QA), "answers": answers}
    return out


def drift(outputs: list[str], reference: list[str]) -> dict:
    """Mean fraction of the baseline generation reproduced before the first differing character."""
    fracs = []
    for a, b in zip(outputs, reference):
        n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        fracs.append(n / max(len(b), 1))
    return {"mean_prefix_fraction": statistics.mean(fracs) if fracs else None, "identical": sum(f >= 0.999 for f in fracs), "n": len(fracs)}


def log_stats(path: str | None, offset: int) -> dict:
    """Mean GPU miss rate and dropped-route fraction from the ``FT_MOE_STATS_EVERY`` lines logged since ``offset``."""
    if not path:
        return {}
    with open(path, errors="replace") as f:
        f.seek(offset)
        text = re.sub(r"\x1b\[[0-9;]*m", "", f.read())
    miss = [float(m) for m in re.findall(r"GPU miss rate ([0-9.]+)", text)]
    drop = [float(m) for m in re.findall(r"route skip dropped \d+/\d+ routes \(([0-9.]+)\)", text)]
    return {"gpu_miss_rate": statistics.mean(miss) if miss else None, "dropped_fraction": statistics.mean(drop) if drop else None,
            "stat_lines": len(miss)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-url", default="http://127.0.0.1:8118")
    p.add_argument("--model", default="qwen3.8-flash-next")
    p.add_argument("--label", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--baseline", help="a previous --out file whose generations drift is measured against")
    p.add_argument("--server-log", help="server log to read miss / dropped-route rates from")
    p.add_argument("--speed-tokens", type=int, default=320)
    p.add_argument("--temperatures", default="0", help="comma-separated sampling temperatures to time decode at; the first is the headline")
    p.add_argument("--speed-runs", type=int, default=2, help="timed passes over the speed prompts after one warmup pass")
    p.add_argument("--trials", type=int, default=2)
    p.add_argument("--repeats", type=int, default=150, help="filler repeats per coding/reasoning prompt (~14 tokens each)")
    p.add_argument("--skip-quality", action="store_true")
    a = p.parse_args()

    offset = Path(a.server_log).stat().st_size if a.server_log else 0
    for prompt in SPEED_PROMPTS[:1]:
        stream_decode(a.base_url, a.model, prompt, 96)
    speed, texts, by_temp = [], [], {}
    for temp in [float(x) for x in a.temperatures.split(",")]:
        runs = []
        for run in range(a.speed_runs + 1):
            for prompt in SPEED_PROMPTS:
                r = stream_decode(a.base_url, a.model, prompt, a.speed_tokens, temp)
                if run == 0:
                    continue  # the first pass warms the cache for these prompts' experts
                runs.append({k: r[k] for k in ("tokens", "ttft_s", "decode_tps")})
                if run == 1 and temp == 0.0:
                    texts.append(r["text"])
        by_temp[str(temp)] = statistics.mean(s["decode_tps"] for s in runs if s["decode_tps"])
        speed += runs
    tps = [s["decode_tps"] for s in speed if s["decode_tps"]]
    result = {"label": a.label, "decode_tps_mean": by_temp[str(float(a.temperatures.split(",")[0]))], "decode_tps_min": min(tps),
              "decode_tps_max": max(tps), "decode_tps_by_temperature": by_temp, "speed": speed, "generations": texts}
    if not a.skip_quality:
        result["quality"] = quality(a.base_url, a.model, a.trials, a.repeats)
    result["server"] = log_stats(a.server_log, offset)
    if a.baseline:
        ref = json.load(open(a.baseline))
        result["drift"] = drift(texts, ref["generations"])
    Path(a.out).write_text(json.dumps(result, indent=1))

    q = result.get("quality", {})
    parts = [f"{a.label}: decode {result['decode_tps_mean']:.1f} tok/s (min {result['decode_tps_min']:.1f}, max {result['decode_tps_max']:.1f})"]
    if len(by_temp) > 1:
        parts[0] += " [" + ", ".join(f"T={k}: {v:.1f}" for k, v in by_temp.items()) + "]"
    for kind in ("coding", "reasoning", "retrieval", "qa"):
        if kind in q:
            parts.append(f"{kind} {q[kind]['correct']}/{q[kind]['total']}")
    s = result["server"]
    if s.get("gpu_miss_rate") is not None:
        parts.append(f"miss {s['gpu_miss_rate']:.3f}")
    if s.get("dropped_fraction") is not None:
        parts.append(f"dropped {s['dropped_fraction']:.3f}")
    if "drift" in result and result["drift"]["mean_prefix_fraction"] is not None:
        parts.append(f"prefix-match {result['drift']['mean_prefix_fraction']:.2f}")
    print("; ".join(parts))


if __name__ == "__main__":
    sys.exit(main())
