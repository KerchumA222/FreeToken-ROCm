"""Measure first-turn TTFT after priming an OpenAI-compatible harness prefix.

Use a representative first-turn chat request JSON containing its system
messages and tool definitions. The benchmark adds a fresh nonce at the start
of the system message to avoid hits from earlier runs. It alternates a cold
request with a primed request whose user text differs from the warmup.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import statistics
import time
import urllib.request
import uuid


def request(url, body):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    started = time.perf_counter()
    first_token = None
    usage = None
    with urllib.request.urlopen(req, timeout=300) as response:
        for line in response:
            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                continue
            event = json.loads(line[5:])
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                if first_token is None and any(delta.get(k) for k in ("content", "reasoning_content", "tool_calls")):
                    first_token = time.perf_counter()
    if first_token is None or usage is None:
        raise RuntimeError("expected a streamed token and final usage")
    return {
        "ttft_s": first_token - started,
        "prompt_tokens": usage["prompt_tokens"],
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
    }


def aligned_primer(model_path: str, page_size: int, register_only: bool = False):
    from freetoken.kvcache.durable_prefix import token_digest
    from freetoken.message import TokenizeMsg
    from freetoken.server.api_models import ChatCompletionRequest
    from freetoken.server.openai_api import chat_request_to_genspec
    from freetoken.tokenizer.tokenize import TokenizeManager
    from freetoken.utils import load_tokenizer

    tokenizer = load_tokenizer(model_path)
    manager = TokenizeManager(tokenizer)

    def ids(body):
        spec = chat_request_to_genspec(ChatCompletionRequest.model_validate(body), {})
        msg = TokenizeMsg(uid=0, text=spec.messages, sampling_params=spec.sampling_params,
                          chat_template_kwargs=spec.chat_template_kwargs, tools=spec.template_tools)
        return manager.tokenize([msg])[0].input_ids.tolist()

    def prime(url, body, max_tokens):
        if not url.endswith("/chat/completions"):
            raise ValueError("aligned priming requires a /chat/completions URL")
        other = copy.deepcopy(body)
        other["messages"][-1] = {"role": "user", "content": "Zebra placeholder."}
        a = ids(body)
        b = ids(other)
        other["messages"][-1]["content"] = "84321"
        c = ids(other)
        shared = next((i for i, (x, y, z) in enumerate(zip(a, b, c)) if x != y or x != z), min(len(a), len(b), len(c)))
        boundary = (shared - 1) // page_size * page_size
        if boundary < page_size:
            raise ValueError("shared prompt has no reusable page with a lookahead token")
        prefix = a[:boundary + 1]
        raw = tokenizer.decode(prefix, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        if tokenizer.encode(raw, add_special_tokens=True) != prefix:
            raise ValueError("prefix token IDs do not round-trip through raw completions")
        if register_only:
            return [{"tokens": len(prefix), "sha256": token_digest(prefix)}]
        payload = dict(model=body["model"], prompt=raw, temperature=0, max_tokens=max_tokens, ignore_eos=True)
        endpoint = url.removesuffix("/chat/completions") + "/completions"
        req = urllib.request.Request(endpoint, json.dumps(payload).encode(), {"Content-Type": "application/json"})
        started = time.perf_counter()
        with urllib.request.urlopen(req, timeout=300) as response:
            result = json.load(response)
        count = result["usage"]["prompt_tokens"]
        if count != len(prefix):
            raise RuntimeError(f"server tokenized warmup as {count} tokens, expected {len(prefix)}")
        return dict(seconds=time.perf_counter() - started, prompt_tokens=count,
                    shared_tokens=shared, target_cached_tokens=boundary)

    return prime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request_json", type=Path)
    parser.add_argument("--url", required=True, help="full /v1/chat/completions URL")
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--warmup-tokens", type=int, default=1, help="completion budget for the priming request")
    parser.add_argument("--tokenizer-model", help="matching FreeToken checkpoint for token-aligned priming")
    parser.add_argument("--page-size", type=int, default=64, help="server prefix-cache page size")
    parser.add_argument("--prime-only", action="store_true", help="warm the request's stable prefix without adding a benchmark nonce")
    parser.add_argument("--register-only", action="store_true", help="with --prime-only, print a seeds.json declaration instead of sending the request")
    parser.add_argument("--context-file", type=Path, help="append representative static context to the system message")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if (args.prime_only and not args.tokenizer_model) or (not args.prime_only and args.out is None):
        parser.error("--prime-only requires --tokenizer-model; timing requires --out")
    if args.register_only and not args.prime_only:
        parser.error("--register-only requires --prime-only")
    fixture = json.loads(args.request_json.read_text())
    messages = fixture.get("messages", [])
    if (min(args.pairs, args.warmup_tokens, args.page_size) < 1 or len(messages) < 2 or messages[0].get("role") != "system"
            or not isinstance(messages[0].get("content"), str) or messages[-1].get("role") != "user"
            or any(m.get("role") != "system" for m in messages[:-1])):
        parser.error("expected a positive pair count and a first-turn request with leading system messages and a user message")
    fixture.update(stream=True, stream_options={"include_usage": True}, max_tokens=1, temperature=0, ignore_eos=True)
    fixture.pop("max_completion_tokens", None)
    if args.context_file:
        messages[0]["content"] += "\n\n" + args.context_file.read_text()
    prime = aligned_primer(args.tokenizer_model, args.page_size, args.register_only) if args.tokenizer_model else None
    if args.prime_only:
        print(json.dumps(prime(args.url, fixture, args.warmup_tokens)), flush=True)
        return

    def arm():
        body = copy.deepcopy(fixture)
        body["messages"][0]["content"] = f"Prefix benchmark {uuid.uuid4().hex}\n" + messages[0]["content"]
        return body

    rows = []
    for pair in range(args.pairs):
        record = {}
        for mode in (("cold", "primed") if pair % 2 == 0 else ("primed", "cold")):
            body = arm()
            if mode == "primed":
                if prime:
                    record["warmup"] = prime(args.url, body, args.warmup_tokens)
                else:
                    seed = copy.deepcopy(body)
                    seed["messages"][-1] = {"role": "user", "content": "Say OK."}
                    seed["max_tokens"] = args.warmup_tokens
                    record["warmup"] = request(args.url, seed)
            record[mode] = request(args.url, body)
        rows.append(record)
        args.out.write_text(json.dumps(rows, indent=2) + "\n")
        print(json.dumps(record), flush=True)
    print("Medians:", {mode: round(statistics.median(r[mode]["ttft_s"] for r in rows), 3)
                       for mode in ("cold", "primed")})


if __name__ == "__main__":
    main()
