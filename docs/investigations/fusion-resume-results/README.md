# Interrupted compiler work: validation recovery

Validation resumed on 2026-11-14, RX 6800, using isolated overlays over the
existing ROCm environment. Serving source and tuning records were not changed.

Two defects in the pending changes were corrected:

- The Q8_0 weight emitter in `fusion/compile.py` assigned a pointer string to
  `base`, overwriting the coordinate context used after the contraction loop.
  The pointer now has a separate `weight_base` variable. Existing packed-weight
  tests exercise both split and unsplit hyper-connection boundaries.
- `models/qwen4_exp/attention.py` reshaped fused keys to three dimensions before
  passing them to the QSA cache interface. The library path passes flattened
  keys; the fused path now preserves that same interface. Existing dense,
  TurboQuant, verify and graph-replay tests cover the integration.

The corrected combined run reported **456 passed, 51 skipped, 1 failed**:

```bash
python -m pytest tests/fusion tests/models/qwen3 tests/models/qwen4_exp tests/models/test_qwen4_exp.py -q --tb=short
```

The sole remaining failure is
`test_ple.py::test_track_snapshot_equals_a_prefill_stopped_at_the_boundary`.
It also fails in an isolated archive of committed code at `68b2306` using the
same remote environment. See `ft-head-check.log`. It passes in the local CPU
environment. Its tolerance and implementation have not been changed.

Local fusion validation reported **63 passed, 189 skipped** (no local GPU).
Python compilation and `git diff --check` also passed.

`ft-rows2.log` preserves the prefill scoreboard that completed during the
interruption. Those historical timings are captured-graph kernel measurements,
not end-to-end serving throughput. The resumed scoreboard covers:

```bash
python benchmarks/fusion_tune.py --cases hc_q8_0 mtp_prologue flash_qk_prep --rows 1 4 --no-save
```

The broad search was stopped after excessive compilation time. For the completed
comparison, a wrapper set `tune.tune_variant = functools.partial(original,
rounds=0)`: these are validated default configurations, not fully tuned results.

| Region | Rows | Hand us | Generated us |
|---|---:|---:|---:|
| Q8_0 HC boundary | 1 | 45.33 | 52.95 |
| Q8_0 HC boundary | 4 | 55.48 | 72.82 |
| MTP prologue | 1 | 13.14 | 433.59 |
| MTP prologue | 4 | 14.85 | 3256.90 |
| Flash-Next Q/K prep | 1 | 11.92 | 3.31 |
| Flash-Next Q/K prep | 4 | 11.95 | 4.23 |

Each generated candidate passed the benchmark's graph-reference check before
timing. These synthetic captured-graph timings do not establish model throughput.
The poor MTP results prompted a conservative integration change: the MTP
prologue now requires an existing tuning choice instead of running untuned by
default. Its follow-up model suite passed **24 tests**. See
`ft-bounded-final.log` for that run and all six comparisons. No tuning records
were saved. Further investigation is needed to explain the MTP cost and find
a profitable schedule; this run does not establish either.
