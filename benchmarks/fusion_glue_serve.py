"""Compare generated glue on an owned serving process, then restore it exactly.

Run on an exclusive GPU. --pid-file identifies the FreeToken process group that
will be temporarily replaced. Its command, working directory and environment
are kept in memory for restoration. The test arms use this Python environment.
"""

import argparse
import json
import os
from pathlib import Path
import re
import runpy
import signal
import subprocess
import sys
import time
import urllib.request


def tool_probes(origin, model):
    results = []
    for city in ('Paris', 'Tokyo', 'Berlin', 'Madrid', 'Oslo', 'Rome', 'Dublin', 'Lisbon'):
        body = dict(model=model, messages=[{'role': 'user', 'content': f'Call get_weather for {city}.'}],
                    temperature=0, max_tokens=128, chat_template_kwargs={'enable_thinking': False},
                    tools=[{'type': 'function', 'function': {'name': 'get_weather', 'description': 'Look up weather',
                            'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}},
                                           'required': ['city'], 'additionalProperties': False}}}],
                    tool_choice={'type': 'function', 'function': {'name': 'get_weather'}})
        req = urllib.request.Request(origin + '/v1/chat/completions', data=json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=180) as response:
            message = json.load(response)['choices'][0]['message']
        calls = message.get('tool_calls') or []
        ok = False
        if len(calls) == 1 and calls[0]['function']['name'] == 'get_weather':
            try:
                ok = json.loads(calls[0]['function']['arguments']) == {'city': city}
            except (ValueError, TypeError):
                pass
        results.append(dict(city=city, ok=ok, message=message))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pid-file', type=Path, required=True)
    parser.add_argument('--url', default='http://127.0.0.1:8000')
    parser.add_argument('--json', type=Path, required=True)
    parser.add_argument('--tokens', type=int, default=128)
    parser.add_argument('--modes', nargs='+', choices=['off', 'on'], default=['off', 'on', 'on', 'off'])
    parser.add_argument('--regions', default='act,mtp,qk')
    parser.add_argument('--require-regions', nargs='*', default=[])
    parser.add_argument('--tuned', type=Path)
    args = parser.parse_args()
    if 'off' not in args.modes or args.tokens < 2:
        parser.error('include an off baseline and request at least two tokens')
    regions = set(args.regions.split(','))
    if not regions <= {'act', 'mtp', 'qk'} or not set(args.require_regions) <= regions:
        parser.error('regions must be act/mtp/qk and include all required regions')
    helpers = runpy.run_path(str(Path(__file__).with_name('qwen3_fusion_serve.py')))
    probes = runpy.run_path(str(Path(__file__).with_name('route_skip_eval.py')))
    args.json.parent.mkdir(parents=True, exist_ok=True)
    outdir = args.json.parent / (args.json.stem + '-logs')
    outdir.mkdir(exist_ok=True)
    pid = int(args.pid_file.read_text())
    proc = Path('/proc') / str(pid)
    command = [s.decode() for s in (proc / 'cmdline').read_bytes().split(b'\0') if s]
    environment = dict(s.decode().split('=', 1) for s in (proc / 'environ').read_bytes().split(b'\0') if s)
    cwd = str((proc / 'cwd').resolve())
    assert os.getpgid(pid) == pid and 'freetoken.cli' in command and 'serve' in command
    results = []

    def save(restored):
        args.json.write_text(json.dumps(dict(arms=results, restored=restored), indent=2) + '\n')

    try:
        os.killpg(pid, signal.SIGTERM)
        time.sleep(8)
        try:
            os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        for arm, mode in enumerate(args.modes):
            enabled = mode == 'on'
            trace = (outdir / f'trace-{arm}.jsonl').resolve()
            trace.unlink(missing_ok=True)
            env = environment | {'PYTHONPATH': os.environ.get('PYTHONPATH', environment.get('PYTHONPATH', '')),
                                 'FT_GLUE_FUSE': str(int(enabled)), 'FT_GLUE_REGIONS': args.regions,
                                 'FT_FUSION_TRACE_PATH': str(trace), 'FT_HC_FUSE': 'norm'}
            if args.tuned:
                env['FT_FUSION_TUNED'] = str(args.tuned.resolve())
            logpath = outdir / f'arm-{arm}.log'
            with logpath.open('wb') as log:
                server = subprocess.Popen(command, executable=sys.executable, cwd=cwd, env=env,
                                          stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                helpers['wait_ready'](args.url, server, str(logpath), 900)
                model = helpers['get_json'](args.url + '/v1/models')['data'][0]['id']
                prompts = probes['SPEED_PROMPTS']
                helpers['request'](args.url, model, prompts[0], args.tokens)
                runs = [dict(prompt=p, **helpers['request'](args.url, model, p, args.tokens)) for p in prompts]
                qa = []
                for question, pattern in probes['QA']:
                    answer = probes['chat'](args.url, model, question, 64, effort=None, thinking=False)
                    qa.append(dict(question=question, answer=answer, ok=bool(re.search(pattern, answer))))
                tools = tool_probes(args.url, model)
                records = [json.loads(line) for line in trace.read_text().splitlines()] if trace.exists() else []
                used = sorted({r['region'].split('.')[0] for r in records if r['region'].endswith('.used')})
                results.append(dict(arm=arm, enabled=enabled, runs=runs, qa=qa, tools=tools, used_regions=used))
                save(False)
                print('completed arm', arm, mode, 'used', used, flush=True)
            finally:
                helpers['stop_server'](server)
    finally:
        restore_log = outdir / 'restore.log'
        with restore_log.open('wb') as log:
            restored = subprocess.Popen(command, cwd=cwd, env=environment,
                                        stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        args.pid_file.write_text(str(restored.pid))
        helpers['wait_ready'](args.url, restored, str(restore_log), 900)
        save(True)
        print('original service restored', flush=True)

    baseline = next(a for a in results if not a['enabled'])
    for arm in results:
        if arm['enabled']:
            assert set(args.require_regions) <= set(arm['used_regions']), 'required generated region never executed'
            for kind in ('qa', 'tools'):
                assert all(not b['ok'] or a['ok'] for a, b in zip(arm[kind], baseline[kind])), f'{kind} regression'


if __name__ == '__main__':
    main()
