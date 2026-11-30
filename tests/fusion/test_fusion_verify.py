"""fusion/verify.py: rounding differences against real ones."""

from __future__ import annotations

import pytest
import torch

from freetoken.fusion import verify


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_steps_counts_representable_values(dtype):
    x = torch.tensor([1.0, -1.0, 0.0, 100.0], dtype=dtype)
    up = torch.nextafter(x.float(), torch.tensor(float("inf"))).to(dtype)  # fp32 neighbours round back to x
    assert verify.steps(x, up).tolist() == [0, 0, 0, 0]
    bits = x.view(torch.int16) + torch.tensor([1, 1, 1, 3], dtype=torch.int16)
    assert verify.steps(x, bits.view(dtype)).tolist() == [1, 1, 1, 3]
    assert verify.steps(torch.tensor([0.0], dtype=dtype), torch.tensor([-0.0], dtype=dtype)).item() == 0


def test_report_separates_rounding_from_a_wrong_formula():
    torch.manual_seed(0)
    x = torch.randn(4, 4096, dtype=torch.float64)
    exact = x * 1.0001
    a = exact.float().half()  # rounded twice
    b = exact.half()
    r = verify.rounding_report(a, b, exact)
    assert r["max_steps"] <= 1 and r["differing"] < 0.01 * r["elements"]
    assert r["want_correct"] == r["differing"] and r["got_correct"] == 0
    assert verify.rounding_only(a, b)
    wrong = (x * 1.01).half()
    assert not verify.rounding_only(wrong, b)
    merged = verify.merge(r, verify.rounding_report(wrong, b, exact))
    assert merged["elements"] == 2 * r["elements"] and merged["max_steps"] > 1


def test_operand_steps_bounds_a_cancelling_sum():
    x = torch.tensor([3.0], dtype=torch.float16)
    x1 = (x.view(torch.int16) + 1).view(torch.float16)  # one step up
    c, s, r = 0.6, -0.6, torch.tensor([3.0], dtype=torch.float16)
    got = (x1.double() * c + r.double() * s).half()
    want = (x.double() * c + r.double() * s).half()
    assert verify.steps(got, want).item() > 1  # many steps of a tiny result
    assert verify.operand_steps(got, want, x, r) < 1.5
