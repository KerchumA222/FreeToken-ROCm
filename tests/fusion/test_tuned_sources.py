"""Every hand-written kernel with stored launch settings still has some under its current source.

``freetoken.fusion.library`` keys a kernel's settings by a hash of its Triton source, so any edit (an upstream merge, a new constexpr
arm) silently drops the kernel back to its built-in profile on every GPU it was tuned for. On the RX 6800 that cost Flash-Next decode
~6% after the 2026-11-30 upstream merge (QSA attention: 156 -> 243 us a call). Retune with ``benchmarks/fusion_tune.py --cases NAME``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

TUNED = Path(__file__).resolve().parents[2] / "python" / "freetoken" / "fusion" / "tuned.json"


def _tunables():
    from freetoken.kernel.triton import small_gemv
    from freetoken.kernel.triton.dsv41 import sparse_attn
    from freetoken.kernel.triton.qsa import attend

    return [attend.attend_tunable(), small_gemv.gemv_tunable(), sparse_attn.attend_tunable(), sparse_attn.rotate_tunable()]


@pytest.mark.parametrize("tunable", _tunables(), ids=lambda t: t.name)
def test_tuned_launch_settings_match_the_kernel_source(tunable):
    entries = [key for key in json.loads(TUNED.read_text()) if f"|lib:{tunable.name}:" in key]
    if not entries:
        pytest.skip(f"no stored settings for {tunable.name}")
    current = tunable.key(()).split(":")[2]
    archs = {key.split("|")[0] for key in entries}
    stale = sorted(arch for arch in archs if not any(key.startswith(f"{arch}|lib:{tunable.name}:{current}:") for key in entries))
    assert not stale, (
        f"{tunable.name}: the stored launch settings for {stale} were tuned for another source of the kernel (current {current}); "
        f"retune on those GPUs with benchmarks/fusion_tune.py --cases {tunable.name}"
    )
