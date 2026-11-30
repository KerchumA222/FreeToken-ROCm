"""Flash-Next serving runs for the draft-head experiments.

    mtp_draft_serve.py OUTDIR ARM [ARM ...]                     # bench host: replace the server named by ~/fn-lan.pid, then restore it
    LAUNCHER=~/fn-local-serve.sh URL=http://127.0.0.1:8118 LOG=~/fn-local.log mtp_draft_serve.py OUTDIR ARM [ARM ...]

An arm is ``name:ENV=v,ENV=v``. Each arm starts a fresh server, runs every prompt greedy and at temperature 0.7 (200 tokens each),
the QA set, and records the server's MTP counters. Use SAMPLED_SEEDS=1234,2345 to pair multiple sampling seeds across arms.
Exact counter deltas assume requests run serially on a benchmark server without other traffic.
FIDELITY=<windows per prompt> also scores each arm's greedy decoding
against arm 0's text. With LAUNCHER, ``LAUNCHER start`` / ``LAUNCHER stop`` run the server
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


def exact_phase_counters(before, after, phase_runs):
    pattern = r"SPEC_BENCH (\d+) (\d+) (\d+) ([\d/]+|-)"
    old, new = re.findall(pattern, before), re.findall(pattern, after)
    if not old or len(new) != len(old) + len(phase_runs) or old[-1] != new[len(old) - 1]:
        return None

    def delta(start, stop):
        counters = {name: int(b) - int(a) for name, a, b in zip(("rounds", "drafted", "accepted"), start[:3], stop[:3])}
        a, b = ([int(v) for v in part.split("/")] if part != "-" else [] for part in (start[3], stop[3]))
        counters["accepted_by_position"] = [v - (a[i] if i < len(a) else 0) for i, v in enumerate(b)]
        return counters

    snapshots = new[len(old) - 1:]
    for run, start, stop in zip(phase_runs, snapshots, snapshots[1:]):
        run["verify_counters"] = delta(start, stop)
    return delta(snapshots[0], snapshots[-1])


def paired_sampled_change(baseline, candidate):
    """Paired relative throughput change, resampling prompts with their seeds kept together."""
    def rates(runs):
        return {(r["prompt_index"], r["seed"]): r["tok_s"] for r in runs if r["temperature"]}

    old, new = rates(baseline), rates(candidate)
    if not old or old.keys() != new.keys():
        return None
    per_prompt = {}
    for prompt, seed in old:
        per_prompt.setdefault(prompt, []).append(new[prompt, seed] / old[prompt, seed] - 1)
    changes = [statistics.mean(values) for values in per_prompt.values()]
    rng = random.Random(1234)
    boot = sorted(statistics.mean(rng.choices(changes, k=len(changes))) for _ in range(2000))
    return {"mean_change_pct": 100 * statistics.mean(changes),
            "bootstrap_95_pct": [100 * boot[50], 100 * boot[1949]], "prompts": len(changes), "pairs": len(old)}


def start(arm_env, logpath):
    if launcher:
        r = subprocess.run([os.path.expanduser(launcher), 'start'], env=os.environ | arm_env, capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f'launcher start failed: {r.stdout[-800:]} {r.stderr[-400:]}')
        return None
    with logpath.open('wb') as log:
        server = subprocess.Popen(args, executable=sys.executable, cwd=cwd, env=env | {'PYTHONPATH': str(repo) + ':' + env.get('PYTHONPATH', '')} | arm_env,
                                  stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    helpers['wait_ready'](origin, server, str(logpath), 900)
    return server


def stop(server):
    if launcher:
        subprocess.run([os.path.expanduser(launcher), 'stop'], capture_output=True)
        time.sleep(3)
    else:
        helpers['stop_server'](server)


if launcher:
    stop(None)
else:
    os.killpg(pid, signal.SIGTERM)
    time.sleep(8)
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
results = []
try:
    for arm, spec in enumerate(sys.argv[2:]):
        name, _, envs = spec.partition(':')
        extra = dict(e.split('=', 1) for e in envs.split(',') if e)
        extra["FT_SPEC_BENCH_COUNTERS"] = "1"
        extra = {k: v.replace('/', ',') if k == 'FT_GGUF_REQUANT' else v for k, v in extra.items()}  # a comma separates an arm's variables
        if 'FT_MTP_DRAFT_SHADOW' in extra:
            extra['FT_MTP_DRAFT_SHADOW'] = str(outdir / f'shadow-{arm}.pt')
            extra['FT_MTP_DRAFT_CANDIDATES'] = extra.get('FT_MTP_DRAFT_CANDIDATES', '').replace('/', ',')
        logpath = Path(os.path.expanduser(os.environ['LOG'])) if launcher else outdir / f'arm-{arm}.log'
        server = None
        try:
            server = start(extra, logpath)
            model = helpers['get_json'](origin + '/v1/models')['data'][0]['id']
            request(model, PROMPTS[0], 64, 0)
            runs, phase_tps, exact = [], {}, {}
            seeds = [int(s) for s in os.getenv("SAMPLED_SEEDS", "1234").split(",")]
            for temperature in (0, 0.7):
                time.sleep(2)
                before = logpath.read_text(errors='ignore')
                first_run = len(runs)
                for seed in (seeds if temperature else seeds[:1]):
                    for index, prompt in enumerate(PROMPTS):
                        runs.append(dict(temperature=temperature, seed=seed, prompt_index=index,
                                         **request(model, prompt, 200, temperature, seed)))
                time.sleep(2)
                after = logpath.read_text(errors='ignore')
                counts = exact[temperature] = exact_phase_counters(before, after, runs[first_run:])
                phase_tps[temperature] = (
                    1 + counts["accepted"] / counts["rounds"] if counts and counts["rounds"]
                    else phase_tokens_per_step(mtp_counters(before), mtp_counters(after)) if counts is None else None
                )
            qa_module = runpy.run_path(str(repo / 'benchmarks/route_skip_eval.py'))
            qa = [bool(re.search(p, qa_module['chat'](origin, model, q, 64, effort=None, thinking=False))) for q, p in qa_module['QA']]
            fid = None
            if os.environ.get('FIDELITY'):  # how much of arm 0's greedy text each arm reproduces when decoding from it (route_skip_fidelity.py)
                ref = outdir / 'fidelity-reference.json'
                cmd = [sys.executable, str(repo / 'benchmarks/route_skip_fidelity.py'), '--base-url', origin, '--model', model, '--label', name,
                       '--out', str(outdir / f'fidelity-{arm}.json'), '--windows', os.environ['FIDELITY']]
                if arm == 0:
                    subprocess.run(cmd[:-4] + ['--out', str(ref)], check=True, capture_output=True)
                before_replay = logpath.read_text(errors='ignore')
                subprocess.run(cmd + ['--reference', str(ref)], check=True, capture_output=True)
                fid = json.loads((outdir / f'fidelity-{arm}.json').read_text())
                windows = [{} for _ in range(fid["windows"])]
                fid["verify_counters"] = exact_phase_counters(before_replay, logpath.read_text(errors='ignore'), windows)
                fid["window_counters"] = windows if fid["verify_counters"] is not None else None
            time.sleep(12)
            text = logpath.read_text(errors='ignore')
            mtp = [l.split('INFO')[-1].strip() for l in text.splitlines() if ' MTP: ' in l]
            head = [l.split('INFO')[-1].strip() for l in text.splitlines() if 'MTP draft head:' in l and ' MB ' in l]
            if launcher:
                (outdir / f'arm-{arm}.log').write_text(text)
            results.append(dict(arm=arm, name=name, env=extra, runs=runs, qa=f'{sum(qa)}/{len(qa)}', mtp=mtp[-2:], head=head[-1:], fidelity=fid))
            (outdir / 'results.json').write_text(json.dumps(results, indent=1))
            g = [r['tok_s'] for r in runs if r['temperature'] == 0]; s = [r['tok_s'] for r in runs if r['temperature']]
            # Tok/s moves with draft acceptance, and acceptance moves by a few points whenever an arm's arithmetic changes the
            # greedy text. The time of a verify step does not: compare arms that change numerics on this, not on tok/s. The tokens
            # per step must be the greedy requests' own: the server's counters also hold the sampled and QA requests, whose
            # acceptance differs, and mixing them in moved this number by 1.6 ms between arms with the same GPU time.
            tps = phase_tps.get(0)
            step_ms = 1000 * tps / (sum(g) / len(g)) if tps else None
            results[-1]['ms_per_step'] = step_ms
            results[-1]['tokens_per_step'] = {'greedy': phase_tps.get(0), 'sampled': phase_tps.get(0.7)}
            results[-1]['verify_counters'] = {'greedy': exact[0], 'sampled': exact[0.7]}
            results[-1]['sampled_vs_first_arm'] = paired_sampled_change(results[0]['runs'], runs)
            (outdir / 'results.json').write_text(json.dumps(results, indent=1))
            print(f'completed arm {arm} {name}: {step_ms and round(step_ms, 1)} ms/step, greedy {sum(g) / len(g):.1f} tok/s, sampled {sum(s) / len(s):.1f} tok/s, qa {sum(qa)}/{len(qa)}; fidelity {fid}; greedy {phase_tps.get(0) and round(phase_tps[0], 3)} / sampled {phase_tps.get(0.7) and round(phase_tps[0.7], 3)} tokens per step; {mtp[-1] if mtp else ""}', flush=True)
        finally:
            stop(server)
finally:
    if not launcher:
        with (outdir / 'restore.log').open('wb') as log:
            restored = subprocess.Popen(args, executable=sys.executable, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        pidfile.write_text(str(restored.pid))
        helpers['wait_ready'](origin, restored, str(outdir / 'restore.log'), 900)
        print('original service restored', flush=True)
