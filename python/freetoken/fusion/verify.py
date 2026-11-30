"""Tell a rounding difference from a wrong answer.

Two correct kernels for the same formula rarely agree bit for bit: a different tile or warp count sums in a different order, a
different ``exp`` lands on the other side of a rounding boundary. Greedy text then differs, which says nothing about which kernel
is right. ``rounding_report`` counts how many representable values apart two results are, element by element. Rounding shows up as
a small fraction of elements exactly one step apart; a wrong formula, a missed mask or a stale input shows up as many elements or
many steps. ``exact`` (the formula in fp64) says which side rounded correctly where they differ.

Where the output is a difference of products (rotary, a residual add) one step in an operand is many steps of a small result, so
``operand_steps`` is the bound to use there: the difference measured in steps of the operands rather than of the result.
"""

from __future__ import annotations

import torch

_HALF = (torch.float16, torch.bfloat16)


def steps(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """How many representable fp16/bf16 values lie between each pair of elements (0 where equal, NaN patterns included)."""
    assert a.dtype == b.dtype and a.dtype in _HALF and a.shape == b.shape, (a.dtype, b.dtype, a.shape, b.shape)

    def ordinal(t):  # sign-magnitude bits to a monotonic integer
        bits = t.contiguous().view(torch.int16).long()
        mag = bits & 0x7FFF
        return torch.where(bits < 0, -mag, mag)

    return (ordinal(a) - ordinal(b)).abs()


def spacing(v: torch.Tensor, dtype: torch.dtype = torch.float16) -> torch.Tensor:
    """The gap between adjacent ``dtype`` values at magnitude ``|v|`` (fp64)."""
    bits, emin = (10, -14) if dtype == torch.float16 else (7, -126)
    return torch.exp2(torch.floor(torch.log2(v.abs().double().clamp_min(2.0 ** emin))) - bits)


def operand_steps(got: torch.Tensor, want: torch.Tensor, *operands: torch.Tensor) -> float:
    """The largest ``|got - want|`` in units of the summed spacing of ``operands`` at the same positions: at most about 1.5 when
    each operand moved by one step and the result rounded once."""
    bound = sum(spacing(o, o.dtype if o.dtype in _HALF else torch.float16) for o in operands)
    return float(((got.double() - want.double()).abs() / bound).max())


def rounding_report(got: torch.Tensor, want: torch.Tensor, exact: torch.Tensor | None = None) -> dict:
    """``elements``, ``differing``, ``histogram`` (steps apart -> count) and ``max_steps`` between two fp16/bf16 results; with
    ``exact`` (fp64), also how many of the differing elements each side rounded correctly."""
    d = steps(got, want)
    values, counts = torch.unique(d[d > 0], return_counts=True)
    report = {"elements": d.numel(), "differing": int((d > 0).sum()), "histogram": dict(zip(values.tolist(), counts.tolist())),
              "max_steps": int(d.max()) if d.numel() else 0}
    if exact is not None:
        target, m = exact.to(got.dtype), d > 0
        report["got_correct"], report["want_correct"] = int((got == target)[m].sum()), int((want == target)[m].sum())
    return report


def rounding_only(got: torch.Tensor, want: torch.Tensor, max_steps: int = 1, max_fraction: float = 1e-3) -> bool:
    """Whether the two results differ only the way rounding does: rarely, and by at most ``max_steps``."""
    r = rounding_report(got, want)
    return r["max_steps"] <= max_steps and r["differing"] <= max_fraction * max(r["elements"], 1)


def merge(a: dict | None, b: dict) -> dict:
    """Accumulate reports over many inputs."""
    if a is None:
        return b
    out = {"elements": a["elements"] + b["elements"], "differing": a["differing"] + b["differing"],
           "max_steps": max(a["max_steps"], b["max_steps"]), "histogram": dict(a["histogram"])}
    for k, v in b["histogram"].items():
        out["histogram"][k] = out["histogram"].get(k, 0) + v
    for k in ("got_correct", "want_correct"):
        if k in a and k in b:
            out[k] = a[k] + b[k]
    return out


__all__ = ["merge", "operand_steps", "rounding_only", "rounding_report", "spacing", "steps"]
