"""Send each registered harness prefix once: the first time it prefills and is saved to disk, afterwards it restores from disk.

Each model renders the harness requests with its own chat template, so an entry may name the model it was built for (``served``,
the server's /v1/models id; entries without one are for any model): only the served model's prefixes are sent."""
import json, sys, time, urllib.request
from pathlib import Path

root = Path.home() / "ft-durable-prefix"
base = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
with urllib.request.urlopen(base + "/v1/models", timeout=60) as r:
    served = {m["id"] for m in json.load(r)["data"]}
url = base + "/v1/completions"
for entry in json.loads((root / "prefixes.json").read_text()):
    if entry.get("served", "") and entry["served"] not in served:
        continue
    body = dict(model=entry.get("served") or next(iter(served)), prompt=entry["text"], temperature=0, max_tokens=1, ignore_eos=True)
    started = time.time()
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        used = json.load(r)["usage"]["prompt_tokens"]
    ok = "ok" if used == entry["tokens"] else f"MISMATCH (server counted {used})"
    print(f"{entry['harness']:11s} {entry['tokens']:6d} tokens  {time.time() - started:6.1f} s  {ok}", flush=True)
