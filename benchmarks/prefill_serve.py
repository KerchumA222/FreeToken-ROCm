"""Flash-Next time to first token on long prompts that cannot hit the prefix cache, per arm.

    STAGE=<overlay> python benchmarks/prefill_serve.py OUTDIR name:ENV=v,ENV=v [name:...]

Each arm is a fresh server with the live server's command and environment plus the arm's variables (as mtp_draft_serve.py);
prompts of about 3.9k and 10.6k tokens (one warm-up), then the QA set. Replaces the server named by ~/fn-lan.pid for the run and
restores it with its own command and environment."""
import json, os, re, runpy, signal, subprocess, sys, time
from pathlib import Path

stage = Path(os.environ['STAGE'])
helpers = runpy.run_path(str(stage / 'benchmarks/qwen3_fusion_serve.py'))
pidfile = Path.home() / 'fn-lan.pid'
pid = int(pidfile.read_text())
proc = Path('/proc') / str(pid)
args = [s.decode() for s in (proc / 'cmdline').read_bytes().split(b'\0') if s]
env = dict(s.decode().split('=', 1) for s in (proc / 'environ').read_bytes().split(b'\0') if s)
cwd = str((proc / 'cwd').resolve())
assert os.getpgid(pid) == pid
origin = 'http://127.0.0.1:8000'
outdir = Path(sys.argv[1])
outdir.mkdir(parents=True, exist_ok=True)
os.killpg(pid, signal.SIGTERM)
time.sleep(8)
try:
    os.killpg(pid, signal.SIGKILL)
except ProcessLookupError:
    pass
words = ['alpha', 'river', 'stone', 'cloud', 'ember', 'field', 'glass', 'harbor', 'ivory', 'lantern', 'meadow', 'north']
def long_prompt(tag, lines):
    body = '\n'.join(f'{i}. The {words[i % 12]} record {tag}-{i} holds the value {(i * 7919 + len(tag)) % 9973}.' for i in range(lines))
    return f'Session {tag}. Here is a ledger.\n{body}\nWhat value does record {tag}-{lines // 2} hold? Answer with just the number.', str(((lines // 2) * 7919 + len(tag)) % 9973)
results = []
try:
    for arm, spec in enumerate(sys.argv[2:]):
        mode, _, envs = spec.partition(':')
        extra = dict(e.split('=', 1) for e in envs.split(',') if e)
        trace = outdir / f'trace-{arm}.jsonl'
        trace.unlink(missing_ok=True)
        arm_env = env | {'PYTHONPATH': str(stage) + ':' + env.get('PYTHONPATH', ''), 'FT_FUSION_TRACE_PATH': str(trace)} | extra
        logpath = outdir / f'arm-{arm}.log'
        with logpath.open('wb') as log:
            server = subprocess.Popen(args, executable=sys.executable, cwd=cwd, env=arm_env, stdout=log, stderr=subprocess.STDOUT,
                                      start_new_session=True)
        try:
            helpers['wait_ready'](origin, server, str(logpath), 900)
            model = helpers['get_json'](origin + '/v1/models')['data'][0]['id']
            helpers['request'](origin, model, long_prompt('warm', 60)[0], 16)
            runs = []
            for lines in (150, 400, 400, 400):
                tag = f'a{len(runs)}x{lines}'  # the same tags in every arm, distinct within one: no prefix-cache hits
                prompt, answer = long_prompt(tag, lines)
                r = helpers['request'](origin, model, prompt, 24)
                runs.append(dict(lines=lines, prompt_tokens=r['usage']['prompt_tokens'], ttft_ms=r['ttft_ms'], text=r['text'],
                                 ok=answer in r['text'], sha=r['sha256'][:8]))
            qa_module = runpy.run_path(str(stage / 'benchmarks/route_skip_eval.py'))
            qa = [bool(re.search(p, qa_module['chat'](origin, model, q, 64, effort=None, thinking=False))) for q, p in qa_module['QA']]
            used = sorted({json.loads(l)['region'] + ' rows=' + str(json.loads(l)['inputs'][0][2][0]) for l in trace.read_text().splitlines()
                           if json.loads(l)['region'].startswith(('hc.', 'qk.used'))}) if trace.exists() else []
            results.append(dict(arm=arm, mode=mode, runs=runs, qa=f'{sum(qa)}/{len(qa)}', glue_used=used))
            (outdir / 'results.json').write_text(json.dumps(results, indent=1))
            print('completed arm', arm, mode, [(r['prompt_tokens'], round(r['ttft_ms'])) for r in runs], flush=True)
        finally:
            helpers['stop_server'](server)
finally:
    with (outdir / 'restore.log').open('wb') as log:
        restored = subprocess.Popen(args, executable=sys.executable, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True)
    pidfile.write_text(str(restored.pid))
    helpers['wait_ready'](origin, restored, str(outdir / 'restore.log'), 900)
    print('original service restored', flush=True)
