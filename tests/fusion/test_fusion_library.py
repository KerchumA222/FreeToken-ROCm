"""Launch settings for hand-written kernels: searched, stored beside the generated kernels' tiles, and dropped when the kernel changes."""

import json

import pytest

from freetoken.fusion import library, tune


@pytest.fixture
def table(tmp_path, monkeypatch):
    path = tmp_path / "tuned.json"
    path.write_text(json.dumps({"gfxtest|somegraphkey|4": {"configs": [[1, 32, 4, 1]], "us": 10.0}}))
    monkeypatch.setattr(tune, "_PATH", path)
    monkeypatch.setattr(tune, "device_arch", lambda index=None: "gfxtest")
    monkeypatch.setenv("FT_FUSION_QUIET", "1")
    caches = (tune._table, tune._rows_tuned, library._lookup, library._arch, library._note_untuned)
    for cached in caches:
        cached.cache_clear()
    yield path
    for cached in caches:
        cached.cache_clear()


def _fake_timer(cost, calls):
    def time_us(fn, repeats=100, **_):
        fn()
        return cost(calls[-1])

    return time_us


def test_search_finds_the_fastest_settings_and_lookup_returns_them(table, monkeypatch):
    calls = []
    monkeypatch.setattr(tune, "time_us", _fake_timer(lambda p: 100 + 20 * abs(p["stages"] - 1) + abs(p["splits"] - 16), calls))
    kernel = library.Tunable("demo", ("source text",))
    space = {"stages": [1, 2, 3], "splits": [4, 8, 16, 32, 64], "warps": [2, 4]}
    params, us, start_us = library.search(kernel, (24, 2, 256), 4, calls.append, space, {"stages": 2, "splits": 64, "warps": 4},
                                          log=None)
    assert params == {"stages": 1, "splits": 16, "warps": 4} and us == 100 and start_us == 168
    assert library.lookup(kernel, (24, 2, 256), 4) == params
    assert library.lookup(kernel, (24, 2, 256), 3) == params  # the nearest measured row count, within 2x
    assert library.lookup(kernel, (24, 2, 256), 512) is None  # prefill was not measured: the kernel's own profile runs
    assert library.lookup(kernel, (24, 2, 128), 4) is None  # another shape is another entry
    stored = json.loads(table.read_text())
    assert stored["gfxtest|somegraphkey|4"]["us"] == 10.0  # generated kernels' entries are untouched
    assert stored[f"gfxtest|{kernel.key((24, 2, 256))}|4"] == {"params": params, "us": 100, "default_us": 168}


def test_an_edited_kernel_drops_its_tuning(table, monkeypatch):
    calls = []
    monkeypatch.setattr(tune, "time_us", _fake_timer(lambda p: 50 + p["warps"], calls))
    before = library.Tunable("demo", ("def kernel(): a",))
    library.search(before, (8,), 1, calls.append, {"warps": [1, 2, 4]}, {"warps": 4}, log=None)
    assert library.lookup(before, (8,), 1) == {"warps": 1}
    after = library.Tunable("demo", ("def kernel(): b",))
    assert after.key((8,)) != before.key((8,)) and library.lookup(after, (8,), 1) is None


def test_rejected_and_failing_candidates_are_skipped_and_misses_are_reported_once(table, monkeypatch):
    calls = []

    def run(params):
        if params["splits"] == 2:
            raise RuntimeError("out of resources")
        calls.append(params)

    monkeypatch.setattr(tune, "time_us", _fake_timer(lambda p: p["splits"], calls))
    kernel = library.Tunable("demo", ("s",))
    params, us, _ = library.search(kernel, (1,), 2, run, {"splits": [1, 2, 4, 8]}, {"splits": 8}, log=None,
                                   check=lambda p: p["splits"] != 1)  # 1 "gives a wrong answer", 2 does not launch
    assert params == {"splits": 4} and us == 4
    library.untuned.clear()
    for _ in range(3):
        assert library.lookup(kernel, (9,), 3, warn_up_to=8) is None
    assert library.untuned == [("gfxtest", "demo", (9,), 4)]
    assert library.lookup(kernel, (9,), 1024, warn_up_to=8) is None and len(library.untuned) == 1  # not expected to be tuned


def test_misses_are_recorded_once_each_for_a_later_tuning_run(table, tmp_path, monkeypatch):
    path = tmp_path / "misses.jsonl"
    monkeypatch.setenv("FT_FUSION_MISSES", str(path))
    library._misses_seen.clear()
    kernel = library.Tunable("demo", ("s",))
    for rows in (1, 1, 3, 4, 64):
        assert library.lookup(kernel, (512, 2560, "float16"), rows, warn_up_to=8) is None
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert [m["rows"] for m in lines] == [1, 3, 4]  # each row count once; 64 rows is past what this kernel is tuned for
    assert lines[0] == {"arch": "gfxtest", "kernel": "demo", "shape": [512, 2560, "float16"], "rows": 1}
