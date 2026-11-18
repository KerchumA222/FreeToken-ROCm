"""Render captured first-turn requests of pi, opencode, claude and codex, find the leading tokens shared across different cwd/prompt
captures, and write the page-aligned prefix registrations (``seeds.json``) and their text (``prefixes.json``) into the fixtures
directory. ``fn-prime-prefixes.py`` then sends each prefix once so the server saves it to disk (or restores it after a restart).

Fixtures: ``<harness>-<0|1|2>.json`` = {"path", "body"} of one captured request each (different working directory and prompt).
``--url`` also sends the raw prefixes. Usage: harness_prefixes.py CHECKPOINT.gguf FIXTURES_DIR [--url http://host:8000]"""
import argparse
from itertools import takewhile
import json
from pathlib import Path
from urllib.request import Request, urlopen

from freetoken.kvcache.durable_prefix import token_digest
from freetoken.message import TokenizeMsg
from freetoken.server.anthropic_api import AnthropicMessagesRequest, convert_anthropic_to_genspec
from freetoken.server.api_models import ChatCompletionRequest
from freetoken.server.openai_api import chat_request_to_genspec
from freetoken.server.responses_api import ResponsesRequest, convert_responses_to_genspec
from freetoken.tokenizer.tokenize import TokenizeManager
from freetoken.utils import load_tokenizer

p = argparse.ArgumentParser()
p.add_argument("model")
p.add_argument("fixtures")
p.add_argument("--url")
args = p.parse_args()
root = Path(args.fixtures)
tokenizer = load_tokenizer(args.model)
manager = TokenizeManager(tokenizer)

def rendered(fixture):
    path, body = fixture["path"], fixture["body"]
    if path.split('?')[0].endswith('/messages'):
        spec = convert_anthropic_to_genspec(AnthropicMessagesRequest.model_validate(body), {}, "qwen3")
    elif path.endswith('/responses'):
        spec = convert_responses_to_genspec(ResponsesRequest.model_validate(body), {}, reasoning_parser="qwen3")
    else:
        spec = chat_request_to_genspec(ChatCompletionRequest.model_validate(body), {})
    msg = TokenizeMsg(uid=0, text=spec.messages, sampling_params=spec.sampling_params,
                      chat_template_kwargs=spec.chat_template_kwargs, tools=spec.template_tools,
                      inline_system_policy=spec.inline_system_policy)
    return manager.tokenize([msg])[0].input_ids.tolist()

seeds = {}
for harness in sorted({f.stem.rsplit('-', 1)[0] for f in root.glob('*-[0-9].json')}):
    fixtures = [json.loads((root / f'{harness}-{i}.json').read_bytes()) for i in range(3)]
    rows = [rendered(f) for f in fixtures]
    common = sum(1 for _ in takewhile(lambda xs: len(set(xs)) == 1, zip(*rows)))
    boundary = (common - 1) // 64 * 64
    print(harness, [len(r) for r in rows], 'shared', common, 'aligned', boundary, flush=True)
    if boundary <= 0:
        continue
    prefix = rows[0][:boundary+1]
    text = tokenizer.decode(prefix, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if tokenizer.encode(text, add_special_tokens=True) != prefix:
        raise ValueError(f"{harness}: raw prompt cannot round-trip")
    seeds[harness] = dict(tokens=len(prefix), sha256=token_digest(prefix), harness=harness, text=text)
    if args.url:
        body = dict(model="qwen3.8-flash-next", prompt=text, temperature=0, max_tokens=1, ignore_eos=True)
        with urlopen(Request(args.url+'/v1/completions', json.dumps(body).encode(),
                             {'Content-Type':'application/json'}), timeout=400) as r:
            assert json.load(r)["usage"]["prompt_tokens"] == len(prefix)
        print('primed', harness, flush=True)

if not args.url:
    (root/'seeds.json').write_text(json.dumps([dict(tokens=v['tokens'], sha256=v['sha256']) for v in seeds.values()], indent=2)+'\n')
    (root/'prefixes.json').write_text(json.dumps(list(seeds.values()), indent=1)+'\n')
