"""Flash-Next serving runs for the draft-head experiments.

    mtp_draft_serve.py OUTDIR ARM [ARM ...]                     # bench host: replace the server named by ~/fn-lan.pid, then restore it
    LAUNCHER=~/fn-local-serve.sh URL=http://127.0.0.1:8118 LOG=~/fn-local.log mtp_draft_serve.py OUTDIR ARM [ARM ...]

An arm is ``name:ENV=v,ENV=v``. Each arm starts a fresh server, runs every prompt greedy and at temperature 0.7 (200 tokens each),
the QA set, and records the server's own MTP acceptance line. With LAUNCHER, ``LAUNCHER start`` / ``LAUNCHER stop`` run the server
the QA set, and records the server's own MTP acceptance line. With LAUNCHER, ``LAUNCHER start`` / ``LAUNCHER stop`` run the server
(the arm's variables in its environment) and nothing is restored; without it the bench host's live server is replaced for the run
and restarted with its own command and environment afterwards (this needs the overlay's STAGE).
"""
import hashlib, json, os, random, re, runpy, signal, statistics, subprocess, sys, time, urllib.request
from pathlib import Path

repo = Path(os.environ['STAGE']) if 'STAGE' in os.environ else Path(__file__).resolve().parents[1]
helpers = runpy.run_path(str(repo / 'benchmarks/qwen3_fusion_serve.py'))
launcher = os.environ.get('LAUNCHER')
origin = os.environ.get('URL', 'http://127.0.0.1:8000')
outdir = Path(sys.argv[1]); outdir.mkdir(parents=True, exist_ok=True)
if not launcher:
    pidfile = Path.home() / 'fn-lan.pid'
    pid = int(pidfile.read_text())
    proc = Path('/proc') / str(pid)
    args = [s.decode() for s in (proc / 'cmdline').read_bytes().split(b'\0') if s]
    env = dict(s.decode().split('=', 1) for s in (proc / 'environ').read_bytes().split(b'\0') if s)
    cwd = str((proc / 'cwd').resolve())
    assert os.getpgid(pid) == pid
PROMPTS = [
    'Write a Python class implementing an LRU cache with get and put, with docstrings and a short usage example.',
    'Write a Rust function that parses a CSV line with quoted fields into a Vec<String>, and explain the edge cases.',
    'Explain how a B-tree differs from a binary search tree and when a database would choose one.',
    'Write a bash script that finds the ten largest files under a directory and prints their sizes in human-readable form.',
    'Summarize the causes and consequences of the 1929 stock market crash in three paragraphs.',
    'Write a TypeScript function that debounces another function, with types, and show how to use it in a React component.',
    'Describe step by step how TCP establishes and closes a connection, including the flags involved.',
    'Write a SQL query that returns the top three customers by revenue per region from orders(customer_id, region, amount), and explain it.',
    'Write a Go HTTP handler that streams a large file with range request support, and note the headers it must set.',
    'Explain the difference between a mutex and a semaphore with a short example of when each is the right tool.',
    'Write a Python function that merges overlapping intervals, with tests using pytest.',
    'Describe how photosynthesis converts light into chemical energy, in terms a high school student would follow.',
    'Write a C function that reverses a singly linked list in place and explain its pointer manipulation step by step.',
    'Compare REST and gRPC for a mobile backend: latency, tooling, and versioning, with a recommendation.',
    'Write a Dockerfile and docker-compose file for a Flask app with a Postgres database, and explain each service.',
    'Explain what a monad is to a JavaScript developer using Promise as the running example.',
]

def request(model, prompt, tokens, temperature, seed=1234):
    body = dict(model=model, messages=[{'role': 'user', 'content': prompt}], temperature=temperature, max_tokens=tokens, ignore_eos=True,
                stream=True, stream_options={'include_usage': True}, chat_template_kwargs={'enable_thinking': False}, seed=seed)
    req = urllib.request.Request(origin + '/v1/chat/completions', data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    stamps, text, usage = [], [], None
    with urllib.request.urlopen(req, timeout=300) as response:
        for line in response:
            if not line.startswith(b'data:') or line.strip() == b'data: [DONE]':
                continue
            event = json.loads(line[5:])
            usage = event.get('usage') or usage
            for choice in event.get('choices', []):
                piece = choice.get('delta', {}).get('reasoning_content') or choice.get('delta', {}).get('content')
                if piece:
                    stamps.append(time.perf_counter()); text.append(piece)
    return dict(tok_s=(usage['completion_tokens'] - 1) / (stamps[-1] - stamps[0]), tokens=usage['completion_tokens'],
                seconds=stamps[-1] - stamps[0], sha=hashlib.sha256(''.join(text).encode()).hexdigest()[:8])

def mtp_counters(text):
    """``(verify steps, accepted drafts)`` from each cumulative ``MTP:`` line the server printed (every 256 steps). The accepted
    count comes from the acceptance fraction and the draft depth (``tokens per step = 1 + acceptance * depth``)."""
    out = []
    for m in re.finditer(r'MTP: (\d+) verify steps, ([\d.]+) of drafts accepted, ([\d.]+) tokens per step', text):
        rounds, acc, tps = int(m.group(1)), float(m.group(2)), float(m.group(3))
        depth = round((tps - 1) / acc) if acc else 0
        out.append((rounds, acc * depth * rounds))
    return out


def phase_tokens_per_step(before, after):
    """Tokens per verify step of the requests between two reads of the server log: the difference of the cumulative counters.
    A phase that printed fewer than two lines of its own has no estimate."""
    new = after[len(before):]
    points = ([before[-1]] if before else []) + new
    if len(points) < 2 or points[-1][0] == points[0][0]:
        return None
    return 1 + (points[-1][1] - points[0][1]) / (points[-1][0] - points[0][0])


