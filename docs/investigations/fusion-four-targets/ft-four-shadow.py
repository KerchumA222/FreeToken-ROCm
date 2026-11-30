import json, os, runpy, signal, subprocess, sys, time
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
outdir = Path('/tmp/ft-four-shadow')
outdir.mkdir(exist_ok=True)
os.killpg(pid, signal.SIGTERM)
time.sleep(8)
try:
    os.killpg(pid, signal.SIGKILL)
except ProcessLookupError:
    pass
results = []
try:
    for arm, regions in enumerate(sys.argv[1:]):
        stats = outdir / f'stats-{arm}.json'
        stats.unlink(missing_ok=True)
        arm_env = env | {'PYTHONPATH': str(stage) + ':' + env.get('PYTHONPATH', ''), 'FT_GLUE_FUSE': '1',
                         'FT_GLUE_REGIONS': regions, 'FT_HC_FUSE': 'norm', 'FT_GLUE_SHADOW': str(stats)}
        logpath = outdir / f'arm-{arm}.log'
        with logpath.open('wb') as log:
            server = subprocess.Popen(args, executable=sys.executable, cwd=cwd, env=arm_env,
                                      stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            helpers['wait_ready'](origin, server, str(logpath), 900)
            model = helpers['get_json'](origin + '/v1/models')['data'][0]['id']
            prompts = ['Explain what a hash table does in two sentences.',
                       'Write a Python function that reverses a list without mutating it.',
                       'Calculate 37 times 19 and explain the calculation.']
            helpers['request'](origin, model, prompts[0], 128)
            runs = [dict(prompt=p, **helpers['request'](origin, model, p, 128)) for p in prompts]
            time.sleep(12)
            results.append(dict(arm=arm, regions=regions, sha=[r['sha256'][:8] for r in runs],
                                stats=json.loads(stats.read_text()) if stats.exists() else None,
                                err=Path(str(stats) + '.err').read_text() if Path(str(stats) + '.err').exists() else None))
            (outdir / 'results.json').write_text(json.dumps(results, indent=1))
            print('completed arm', arm, regions, results[-1]['sha'], flush=True)
        finally:
            helpers['stop_server'](server)
finally:
    with (outdir / 'restore.log').open('wb') as log:
        restored = subprocess.Popen(args, executable=sys.executable, cwd=cwd, env=env,
                                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    pidfile.write_text(str(restored.pid))
    helpers['wait_ready'](origin, restored, str(outdir / 'restore.log'), 900)
    print('original service restored', flush=True)
