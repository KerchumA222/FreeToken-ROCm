"""Constrained decoding to fixed answers (engine/choice.py): the token trie, the sampler's masks, and the API's
parsing of guided_choice / structured_outputs / a string-enum json_schema."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch

from freetoken.core import Req, SamplingParams
from freetoken.engine.choice import ChoiceConstraints, ChoiceTrie, choice_graph
from freetoken.engine.sample import BatchSamplingArgs, Sampler

EOS, V = 0, 32
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _req(choice_ids, uid=1, temperature=0.0):
    params = SamplingParams(temperature=temperature)
    if choice_ids:
        trie = ChoiceTrie.from_sequences(choice_ids, [EOS], DEV)
        params.choice_edges = [int(x) for e in zip(trie.src.tolist(), trie.tok.tolist(), trie.dst.tolist()) for x in e]
        params.choice_accept = [s for s, ids in enumerate(trie.allowed) if EOS in ids]
    return Req(
        input_ids=torch.tensor([5, 6, 7], dtype=torch.int32), table_idx=0, cached_len=0, output_len=8, uid=uid,
        sampling_params=params, cache_handle=None,
    )


def _decode(sampler, reqs, logits_fn, steps):
    out = [[] for _ in reqs]
    for _ in range(steps):
        args = sampler.prepare(SimpleNamespace(reqs=reqs, spec=None))
        tokens = sampler.sample(logits_fn(len(reqs)), args)
        for i, t in enumerate(tokens.tolist()):
            out[i].append(t)
    return out


def test_trie_masks_follow_the_sampled_tokens():
    trie = ChoiceTrie.from_sequences([[3, 4], [3, 5, 6], [9]], [EOS], DEV)
    logits = torch.zeros(1, V, device=DEV)
    trie.restrict(logits, 0)
    assert set(torch.nonzero(logits[0] == 0).flatten().tolist()) == {3, 9}
    trie.advance(torch.tensor([3], device=DEV))
    logits = torch.zeros(1, V, device=DEV)
    trie.restrict(logits, 0)
    assert set(torch.nonzero(logits[0] == 0).flatten().tolist()) == {4, 5}
    trie.advance(torch.tensor([4], device=DEV))
    logits = torch.zeros(1, V, device=DEV)
    trie.restrict(logits, 0)  # "3 4" is complete: only the end of sequence
    assert torch.nonzero(logits[0] == 0).flatten().tolist() == [EOS]


def test_a_choice_that_prefixes_another_allows_both_eos_and_the_continuation():
    trie = ChoiceTrie.from_sequences([[3], [3, 4]], [EOS], DEV)
    trie.advance(torch.tensor([3], device=DEV))
    logits = torch.zeros(1, V, device=DEV)
    trie.restrict(logits, 0)
    assert set(torch.nonzero(logits[0] == 0).flatten().tolist()) == {EOS, 4}


@pytest.mark.parametrize("temperature", [0.0, 1.0])
def test_sampler_writes_exactly_one_choice_against_the_model(temperature):
    sampler = Sampler(DEV, V)
    sampler.choices = ChoiceConstraints([EOS], DEV)
    constrained, free = _req([[3, 4], [10, 11]], uid=1, temperature=temperature), _req(None, uid=2, temperature=temperature)

    def logits(n):  # the model wants to explain: token 20 everywhere, then 10 over 3
        out = torch.full((n, V), -5.0, device=DEV)
        out[:, 20] = 9.0
        out[:, 10] = 2.0
        out[:, 3] = 1.0
        return out

    got = _decode(sampler, [constrained, free], logits, 3)
    assert got[0] == [10, 11, EOS]
    assert got[1] == [20, 20, 20] if temperature == 0 else len(got[1]) == 3
    sampler.choices.forget(1)
    assert not sampler.choices._tries


def test_rows_skip_requests_that_do_not_decode_and_first_rows_keeps_them():
    sampler = Sampler(DEV, V)
    sampler.choices = ChoiceConstraints([EOS], DEV)
    done = _req([[3]], uid=3)
    done.device_len = done.max_device_len  # no budget left: not sampled
    args = sampler.prepare(SimpleNamespace(reqs=[_req([[3]], uid=1), done], spec=None))
    assert [r for r, _ in args.choice_rows] == [0]
    assert BatchSamplingArgs.first_rows(args, 1).choice_rows == args.choice_rows
    assert BatchSamplingArgs.first_rows(args, 0).choice_rows == []


def _api(**kw):
    from freetoken.server.api_models import ChatCompletionRequest

    return ChatCompletionRequest(model="m", messages=[{"role": "user", "content": "x"}], **kw)


def test_api_reads_each_way_of_asking_for_choices():
    from freetoken.server.openai_api import requested_choices

    assert requested_choices(_api()) is None
    assert requested_choices(_api(guided_choice=["ALLOW", "DENY", "ALLOW"])) == ["ALLOW", "DENY"]
    assert requested_choices(_api(structured_outputs={"choice": ["yes", "no"]})) == ["yes", "no"]
    schema = {"type": "json_schema", "json_schema": {"name": "v", "schema": {"type": "string", "enum": ["ALLOW", "DENY"]}}}
    assert requested_choices(_api(response_format=schema)) == [json.dumps("ALLOW"), json.dumps("DENY")]
    assert requested_choices(_api(response_format={"type": "text"})) is None


@pytest.mark.parametrize("kw", [
    dict(response_format={"type": "json_object"}),
    dict(response_format={"type": "json_schema", "json_schema": {"schema": {"type": "object", "properties": {}}}}),
    dict(structured_outputs={"regex": "a+"}),
    dict(guided_choice=[]),
    dict(guided_choice=[""]),
    dict(guided_choice=["a"], structured_outputs={"choice": ["b"]}),
])
def test_api_refuses_constraints_it_cannot_enforce(kw):
    from freetoken.server.openai_api import requested_choices

    with pytest.raises(ValueError):
        requested_choices(_api(**kw))


def test_chat_genspec_turns_thinking_off_and_carries_the_choices():
    from freetoken.server.openai_api import chat_request_to_genspec

    spec = chat_request_to_genspec(_api(guided_choice=["ALLOW", "DENY"], reasoning_effort="high",
                                        chat_template_kwargs={"enable_thinking": True, "other": 1}), {})
    assert spec.sampling_params.choices == ["ALLOW", "DENY"]
    assert spec.chat_template_kwargs.get("enable_thinking") is False and spec.chat_template_kwargs["other"] == 1
    plain = chat_request_to_genspec(_api(reasoning_effort="high"), {})
    assert plain.sampling_params.choices is None


VOCAB = [(1, '"'), (2, "AL"), (3, "LOW"), (4, "ALLOW"), (5, "DE"), (6, "NY"), (7, "DENY"), (8, '"D'), (9, "Because"),
         (10, "A"), (11, 'NY"')]


def _spellings(edges, accept, vocab=VOCAB):
    """Every token path from state 0 to an accepting state, as text."""
    text = dict(vocab)
    out, stack = set(), [(0, "")]
    while stack:
        state, written = stack.pop()
        if state in accept:
            out.add(written)
        for s, t, d in zip(edges[0::3], edges[1::3], edges[2::3]):
            if s == state:
                stack.append((d, written + text[t]))
    return out


def test_graph_allows_every_spelling_of_an_answer_and_nothing_else():
    edges, accept = choice_graph(["ALLOW", "DENY"], VOCAB)
    assert _spellings(edges, accept) == {"ALLOW", "DENY"}
    toks = set(edges[1::3])
    assert toks == {2, 3, 4, 5, 6, 7}  # AL+LOW and ALLOW, DE+NY and DENY; never "Because", nor a dead-end "A"
    edges, accept = choice_graph(['"ALLOW"', '"DENY"'], VOCAB)
    paths = _spellings(edges, accept)
    assert paths == {'"ALLOW"', '"DENY"'}
    assert 11 in edges[1::3] and 8 not in edges[1::3]  # 'NY"' finishes '"DE'; '"D' leads nowhere (no "ENY")


def test_graph_refuses_an_answer_the_vocabulary_cannot_write():
    with pytest.raises(ValueError):
        choice_graph(["ALLOW", "MAYBE"], VOCAB)


def test_graph_drops_states_that_cannot_finish():
    # "A" then nothing writes "LLOW" except via "AL"+"LOW": the dead "A" state must not be reachable
    edges, accept = choice_graph(["ALLOW"], [(2, "AL"), (3, "LOW"), (10, "A")])
    assert 10 not in edges[1::3] and _spellings(edges, accept, [(2, "AL"), (3, "LOW"), (10, "A")]) == {"ALLOW"}


def test_tokenizer_fills_the_graph_and_caps_the_budget():
    from freetoken.tokenizer.tokenize import TokenizeManager

    texts = dict(VOCAB)
    manager = TokenizeManager.__new__(TokenizeManager)
    manager.tokenizer = SimpleNamespace(
        all_special_ids=[0], __len__=None,
        batch_decode=lambda ids, **kw: [texts.get(i[0], "<s>" if i[0] == 0 else "") for i in ids])
    manager._choice_vocab_cache = [(i, t) for i, t in VOCAB]
    params = SamplingParams(max_tokens=256, ignore_eos=True, choices=["ALLOW", "DENY"])
    manager._tokenize_choices(params)
    assert params.choice_edges and params.choice_accept and params.max_tokens == 6 and not params.ignore_eos
    assert _spellings(params.choice_edges, params.choice_accept) == {"ALLOW", "DENY"}
