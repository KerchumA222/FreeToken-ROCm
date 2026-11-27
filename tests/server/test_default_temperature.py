"""FREETOKEN_DEFAULT_TEMPERATURE replaces only the temperature of the server's default sampling."""
from __future__ import annotations

from freetoken.env import ENV
from freetoken.server.api_server import sampling_with_env_defaults


def test_unset_keeps_model_sampling(monkeypatch):
    monkeypatch.setattr(ENV.DEFAULT_TEMPERATURE, "value", None)
    model = {"temperature": 1.0, "top_k": 20, "top_p": 0.95}
    assert sampling_with_env_defaults(model) == model


def test_set_replaces_temperature_only(monkeypatch):
    monkeypatch.setattr(ENV.DEFAULT_TEMPERATURE, "value", 0.6)
    model = {"temperature": 1.0, "top_k": 20, "top_p": 0.95}
    assert sampling_with_env_defaults(model) == {"temperature": 0.6, "top_k": 20, "top_p": 0.95}
    assert model["temperature"] == 1.0
    assert sampling_with_env_defaults({}) == {"temperature": 0.6}
