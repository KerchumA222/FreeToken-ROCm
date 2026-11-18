"""Send each registered harness prefix once: the first time it prefills and is saved to disk, afterwards it restores from disk."""
import json, sys, time, urllib.request
from pathlib import Path

root = Path.home() / "ft-durable-prefix"
url = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000") + "/v1/completions"
for entry in json.loads((root / "prefixes.json").read_text()):
    body = dict(model="qwen3.8-flash-next", prompt=entry["text"], temperature=0, max_tokens=1, ignore_eos=True)
    started = time.time()
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        used = json.load(r)["usage"]["prompt_tokens"]
    ok = "ok" if used == entry["tokens"] else f"MISMATCH (server counted {used})"
    print(f"{entry['harness']:9s} {entry['tokens']:6d} tokens  {time.time() - started:6.1f} s  {ok}", flush=True)
