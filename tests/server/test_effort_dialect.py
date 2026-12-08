"""Effort/thinking dialect handling at the OpenAI API layer.

Covers the wire-level half of the reasoning-effort pipeline: the superset
validation and DeepSeek ``thinking`` toggle in ``handle_chat_completion``, the
pre-stream render validation, and the probed vocabulary on ``/v1/models``.
The quantization itself is covered in tests/tokenizer/test_effort.py.
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.testclient import TestClient
from freetoken.message import TokenizeMsg, UserReply
from freetoken.server.model_meta import effort_toggle_kwargs
from freetoken.server.openai_api import (
    ChatCompletionRequest,
    handle_chat_completion,
    register_openai_routes,
)
from freetoken.tokenizer.effort import EffortProfile


def run(coro):
    return asyncio.run(coro)


class FakeState:
    def __init__(self, reasoning_parser: str | None = None) -> None:
        self.config = SimpleNamespace(
            mm=SimpleNamespace(text_model_only=False, disabled_encoders=frozenset()),
            model_path="/models/unit-model",
            served_model_name="unit-model",
            tool_call_parser="llama3",
            reasoning_parser=reasoning_parser,
        )
        self.sent: TokenizeMsg | None = None

    def new_user(self) -> int:
        return 42

    async def send_one(self, msg):
        self.sent = msg

    async def wait_for_ack(self, uid: int):
        yield UserReply(uid=uid, incremental_output="ok", finished=True, finish_reason="stop")


class FakeManager:
    def __init__(self, profile: EffortProfile | None = None, render_error: Exception | None = None):
        self._profile = profile
        self._render_error = render_error

    def effort_profile(self) -> EffortProfile:
        assert self._profile is not None
        return self._profile

    def render_prompt(self, msg) -> str:
        if self._render_error is not None:
            raise self._render_error
        return "rendered"


def chat_request(**overrides) -> ChatCompletionRequest:
    payload = {
        "model": "unit-model",
        "messages": [{"role": "user", "content": "hi"}],
        **overrides,
    }
    return ChatCompletionRequest(**payload)


# --------------------------------------------------------------------------- #
# effort_toggle_kwargs: the DeepSeek thinking toggle folds into template kwargs.
# --------------------------------------------------------------------------- #
OFF = {"enable_thinking": False, "thinking_mode": "disabled"}
ON = {"enable_thinking": True, "thinking_mode": "enabled"}


def test_thinking_disabled_wins_over_an_effort():
    ctk = effort_toggle_kwargs("high", {}, thinking_type="disabled")
    assert ctk == OFF


def test_thinking_enabled_forwards_the_effort():
    ctk = effort_toggle_kwargs("high", {}, thinking_type="enabled")
    assert ctk == {**ON, "reasoning_effort": "high"}


def test_thinking_enabled_alone_turns_thinking_on():
    ctk = effort_toggle_kwargs(None, {}, thinking_type="enabled")
    assert ctk == ON


def test_explicit_template_kwargs_still_win_wholesale():
    ctk = effort_toggle_kwargs("high", {"enable_thinking": False}, thinking_type="enabled")
    assert ctk == {"enable_thinking": False}


# --------------------------------------------------------------------------- #
# handle_chat_completion: superset validation and the pre-stream render check.
# --------------------------------------------------------------------------- #
def test_unknown_reasoning_effort_is_a_400():
    response = run(
        handle_chat_completion(chat_request(reasoning_effort="banana"), None, FakeState(), {})
    )
    assert isinstance(response, JSONResponse)
    assert response.status_code == 400
    assert "reasoning_effort" in json.loads(response.body)["error"]["message"]


def test_unknown_thinking_type_is_a_400():
    response = run(
        handle_chat_completion(
            chat_request(thinking={"type": "sideways"}), None, FakeState(), {}
        )
    )
    assert isinstance(response, JSONResponse)
    assert response.status_code == 400


def test_thinking_disabled_reaches_the_tokenizer_as_enable_thinking_false():
    state = FakeState(reasoning_parser="qwen3")
    response = run(
        handle_chat_completion(
            chat_request(thinking={"type": "disabled"}), None, state, {}
        )
    )
    assert not isinstance(response, JSONResponse)  # plain successful completion
    assert state.sent is not None
    assert state.sent.chat_template_kwargs == OFF


def test_off_and_mixed_case_efforts_stay_accepted():
    # effort_toggle_kwargs has always normalized case/whitespace and honored
    # "off" as a disable synonym; the superset gate must not reject them.
    for effort, expected in (
        ("off", OFF),
        ("High", {**ON, "reasoning_effort": "high"}),
        (" high ", {**ON, "reasoning_effort": "high"}),
    ):
        state = FakeState(reasoning_parser="qwen3")
        response = run(
            handle_chat_completion(chat_request(reasoning_effort=effort), None, state, {})
        )
        assert not isinstance(response, JSONResponse), effort
        assert state.sent.chat_template_kwargs == expected, effort


def test_empty_effort_is_treated_as_absent():
    state = FakeState(reasoning_parser="qwen3")
    response = run(
        handle_chat_completion(chat_request(reasoning_effort=""), None, state, {})
    )
    assert not isinstance(response, JSONResponse)
    assert state.sent.chat_template_kwargs == {}


def test_numeric_effort_rides_template_kwargs_not_the_wire_field():
    # The wire field takes named tiers only (as vLLM and SGLang type it); a numeric budget goes
    # through chat_template_kwargs, where the checkpoint's encoder validates it at render time.
    from pydantic import ValidationError
    import pytest

    for effort in (37, True, 25.5):
        with pytest.raises(ValidationError):
            chat_request(reasoning_effort=effort)
    ctk = {"enable_thinking": True, "reasoning_effort": 37}
    state = FakeState(reasoning_parser="qwen3")
    response = run(handle_chat_completion(chat_request(chat_template_kwargs=ctk), None, state, {}))
    assert not isinstance(response, JSONResponse)
    assert state.sent.chat_template_kwargs == ctk


def test_foreign_thinking_shapes_stay_ignored():
    # extra="allow" swallowed any thinking shape before the field existed;
    # a bare string, a bool, or a typeless dict must keep working unchanged.
    for shape in ("enabled", True, {}, {"budget_tokens": 1024}):
        state = FakeState(reasoning_parser="qwen3")
        response = run(
            handle_chat_completion(chat_request(thinking=shape), None, state, {})
        )
        assert not isinstance(response, JSONResponse), shape
        assert state.sent.chat_template_kwargs == {}, shape


def _loop_state(effort_map: str | None = None) -> FakeState:
    from freetoken.tokenizer.effort import parse_loop_effort_map

    state = FakeState(reasoning_parser="qwen3")
    state.config.loop_adapter = "/models/loop"
    state.config.loop_effort_table = parse_loop_effort_map(effort_map)
    return state


def test_reasoning_effort_picks_the_loop_passes():
    """--loop-adapter: the folded effort picks the core passes (default map), a disabled thought runs one, and the
    loop_passes extension field wins over both."""
    cases = [
        (dict(), 1), (dict(reasoning_effort="low"), 1), (dict(reasoning_effort="medium"), 1),
        (dict(reasoning_effort="high"), 2), (dict(reasoning_effort="xhigh"), 3), (dict(reasoning_effort="max"), 3),
        (dict(reasoning_effort="none"), 1), (dict(reasoning_effort="High"), 2),
        (dict(reasoning_effort="xhigh", thinking={"type": "disabled"}), 1),
        (dict(chat_template_kwargs={"reasoning_effort": "high"}), 2),
        (dict(reasoning_effort="low", loop_passes=3), 3),
    ]
    for fields, passes in cases:
        state = _loop_state()
        response = run(handle_chat_completion(chat_request(**fields), None, state, {}))
        assert not isinstance(response, JSONResponse), fields
        assert state.sent.sampling_params.loop_passes == passes, fields
    state = _loop_state("high=3,xhigh=4")
    run(handle_chat_completion(chat_request(reasoning_effort="high"), None, state, {}))
    assert state.sent.sampling_params.loop_passes == 3
    # without an adapter nothing is resolved (the scheduler would clamp to 1 anyway)
    state = FakeState(reasoning_parser="qwen3")
    run(handle_chat_completion(chat_request(reasoning_effort="xhigh"), None, state, {}))
    assert state.sent.sampling_params.loop_passes == 1


def test_loop_passes_follow_the_effort_the_model_runs_at():
    """With the checkpoint's effort profile (Qwen4: low/high/xhigh, default high) an unsupported or absent effort
    loops like the template default the tokenizer renders: Pi's "medium" runs Qwen4 at "high", so 2 passes."""
    from types import SimpleNamespace
    from freetoken.tokenizer.effort import EffortProfile

    profile = EffortProfile(supported=frozenset({"low", "high", "xhigh"}), default="high", consumes_effort=True,
                            validates=True)
    cases = [
        (dict(), 2), (dict(reasoning_effort="medium"), 2), (dict(reasoning_effort="low"), 1),
        (dict(reasoning_effort="high"), 2), (dict(reasoning_effort="High"), 2), (dict(reasoning_effort="xhigh"), 3),
        (dict(reasoning_effort="xhigh", thinking={"type": "disabled"}), 1),
        (dict(reasoning_effort="medium", loop_passes=1), 1),
    ]
    for fields, passes in cases:
        state = _loop_state()
        state.frontend_tokenizer = lambda: SimpleNamespace(effort_profile=lambda: profile)
        response = run(handle_chat_completion(chat_request(**fields), None, state, {}))
        assert not isinstance(response, JSONResponse), fields
        assert state.sent.sampling_params.loop_passes == passes, fields
    # a frontend tokenizer that fails to build falls back to the requested name
    state = _loop_state()
    state.frontend_tokenizer = lambda: (_ for _ in ()).throw(RuntimeError("no tokenizer"))
    run(handle_chat_completion(chat_request(reasoning_effort="medium"), None, state, {}))
    assert state.sent.sampling_params.loop_passes == 1


def test_loop_effort_render_runs_xhigh_as_high_with_its_passes():
    """--loop-effort-render xhigh=high with high=1,xhigh=2: xhigh picks 2 passes, then renders "high"; every other
    effort keeps its own rendering and one pass; a disabled thought runs one pass."""
    from types import SimpleNamespace
    from freetoken.tokenizer.effort import EffortProfile, parse_loop_effort_render

    profile = EffortProfile(supported=frozenset({"low", "high", "xhigh"}), default="high", consumes_effort=True,
                            validates=True)
    cases = [
        (dict(reasoning_effort="xhigh"), 2, "high"), (dict(reasoning_effort="max"), 2, "high"),
        (dict(reasoning_effort="high"), 1, "high"), (dict(reasoning_effort="medium"), 1, "medium"),
        (dict(reasoning_effort="low"), 1, "low"), (dict(), 1, None),
        (dict(reasoning_effort="xhigh", thinking={"type": "disabled"}), 1, None),  # the route drops the effort
    ]
    for fields, passes, rendered in cases:
        state = _loop_state("high=1,xhigh=2")
        state.config.loop_effort_render_table = parse_loop_effort_render("xhigh=high")
        state.frontend_tokenizer = lambda: SimpleNamespace(effort_profile=lambda: profile)
        response = run(handle_chat_completion(chat_request(**fields), None, state, {}))
        assert not isinstance(response, JSONResponse), fields
        assert state.sent.sampling_params.loop_passes == passes, fields
        assert state.sent.chat_template_kwargs.get("reasoning_effort") == rendered, fields


def test_loop_effort_render_rejects_unknown_efforts():
    import pytest
    from freetoken.tokenizer.effort import parse_loop_effort_render

    assert parse_loop_effort_render(" XHigh=high ,") == {"xhigh": "high"}
    for spec in ("xhigh", "xhigh=turbo", "ultra=high"):
        with pytest.raises(ValueError):
            parse_loop_effort_render(spec)


def test_loop_effort_map_rejects_unknown_entries():
    import pytest

    from freetoken.tokenizer.effort import parse_loop_effort_map

    for spec in ("hgih=2", "high=0", "high", "high=two"):
        with pytest.raises(ValueError):
            parse_loop_effort_map(spec)


def test_anthropic_style_thinking_dict_works():
    state = FakeState(reasoning_parser="qwen3")
    response = run(
        handle_chat_completion(
            chat_request(thinking={"type": "enabled", "budget_tokens": 1024}), None, state, {}
        )
    )
    assert not isinstance(response, JSONResponse)
    assert state.sent.chat_template_kwargs == ON


def test_stream_returns_400_when_the_template_rejects_the_render():
    state = FakeState()
    state.frontend_tokenizer = lambda: FakeManager(
        render_error=ValueError("Unexpected reasoning effort high.")
    )
    response = run(handle_chat_completion(chat_request(stream=True), None, state, {}))
    assert isinstance(response, JSONResponse)
    assert response.status_code == 400
    message = json.loads(response.body)["error"]["message"]
    assert message.startswith("could not encode request")
    assert state.sent is None  # rejected before submission


def test_stream_proceeds_without_a_frontend_tokenizer():
    # Minimal embeddings (and the unit FakeState) have no frontend tokenizer;
    # validation degrades to the old worker-side path instead of blocking.
    response = run(handle_chat_completion(chat_request(stream=True), None, FakeState(), {}))
    assert isinstance(response, StreamingResponse)


# --------------------------------------------------------------------------- #
# /v1/models: the probed vocabulary is published; absence stays None.
# --------------------------------------------------------------------------- #
def _models_payload(state) -> dict:
    app = FastAPI()
    register_openai_routes(app, lambda: state, dict)
    with TestClient(app) as client:
        response = client.get("/v1/models")
    assert response.status_code == 200
    return response.json()["data"][0]


def test_v1_models_publishes_the_probed_efforts():
    state = FakeState()
    state.frontend_tokenizer = lambda: FakeManager(
        profile=EffortProfile(
            supported=frozenset({"xhigh", "medium", "low"}),
            default="xhigh",
            consumes_effort=True,
        )
    )
    card = _models_payload(state)
    assert card["supported_reasoning_efforts"] == ["xhigh", "medium", "low"]
    assert card["default_reasoning_effort"] == "xhigh"


def test_v1_models_omits_efforts_without_a_frontend_tokenizer():
    card = _models_payload(FakeState())
    assert card["supported_reasoning_efforts"] is None
    assert card["default_reasoning_effort"] is None


def test_v1_models_omits_efforts_for_models_without_the_knob():
    state = FakeState()
    state.frontend_tokenizer = lambda: FakeManager(
        profile=EffortProfile(supported=frozenset(), default=None, consumes_effort=False)
    )
    card = _models_payload(state)
    assert card["supported_reasoning_efforts"] is None
    assert card["default_reasoning_effort"] is None
