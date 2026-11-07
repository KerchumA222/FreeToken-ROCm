import torch

from freetoken.engine import engine


def _run(monkeypatch, hip):
    calls = []
    monkeypatch.delenv("PYTORCH_ALLOC_CONF", raising=False)
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    monkeypatch.setattr(torch.version, "hip", hip, raising=False)
    monkeypatch.setattr(torch.cuda.memory, "_set_allocator_settings", lambda conf: calls.append(conf))
    engine._ensure_expandable_segments()
    return calls


def test_expandable_segments_default_on_cuda(monkeypatch):
    assert _run(monkeypatch, None) == ["expandable_segments:True"]


def test_expandable_segments_stay_off_on_rocm(monkeypatch):
    assert _run(monkeypatch, "7.14") == []


def test_user_allocator_config_wins(monkeypatch):
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    monkeypatch.setattr(torch.version, "hip", "7.14", raising=False)
    calls = []
    monkeypatch.setattr(torch.cuda.memory, "_set_allocator_settings", lambda conf: calls.append(conf))
    engine._ensure_expandable_segments()
    assert calls == []
