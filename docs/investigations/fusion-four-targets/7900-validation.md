# RX 7900 XTX validation, 2026-11-15

The WSL GPU is available again: AMD Radeon RX 7900 XTX, gfx1100,
24516 MiB reported VRAM. `HSA_ENABLE_DXG_DETECTION=1` and access outside the
sandbox device namespace are required. The RX 6800 tuning records remain
separate from this architecture.

Environment: `/home/ajkerchum/.venvs/sglang`, torch 2.11.0+rocm7.2,
ROCm HIP 7.2.26015, system compiler ROCm 7.2.3. The temporary dependency
overlay `/tmp/ft-7900-deps` supplies msgpack 1.2.4 and flashlib 0.4.0;
the working sglang environment was not changed. Its bin directory must be
on PATH so extension builds can find ninja.

Validation command (requires GPU device access):

```bash
export PATH=/home/ajkerchum/.venvs/sglang/bin:$PATH
export HSA_ENABLE_DXG_DETECTION=1
export PYTHONPATH=python:/tmp/ft-7900-deps
MAX_JOBS=4 python -m pytest tests/speculative/test_draft_head.py tests/fusion -q -x --tb=short
```

Result: **307 passed** in 277.05 seconds; no skips. See
`7900-correctness.log`. This covers the fusion suite and draft-head tests,
including the bulk shortlist consistency regression. It does not establish
model-level serving parity or throughput on this GPU.

Packed-GEMV command:

```bash
MAX_JOBS=4 python benchmarks/fusion_packed.py --formats q8_0 q4_1 --rows 1 4 --json /tmp/ft-7900-packed.json
```

This uses synthetic reused weights of shape [64, 2560], float16 activations,
and the default native/Triton schedules. The ggml arm quantizes activations;
generated arms retain floating activations. Timing comparisons therefore have
a numerical-contract difference and are not a serving-speed claim. All
candidates are checked against their graph reference before timing.

The measurement completed successfully. Raw microseconds for native, Triton,
and ggml are saved in `7900-packed.json`. No tuning entries or serving defaults
were changed. Repeat timing and model-shaped projections are needed before
selecting a production schedule.


## Requantization, PLE and scatter-add follow-up

The newly added features were checked separately: 33 passed, 4 skipped with
`tests/fusion/test_fusion_coverage.py tests/layers/test_gguf_requant.py
 tests/models/qwen4_exp/test_ple.py` (`7900-followup.log`). The skips require
other hardware/checkpoints; the PLE tracked-snapshot regression passed.

Review found that hashing sampled rows for the requant cache allowed edits in
unsampled rows to reuse stale weights. A regression changing row 1 of a
256-row matrix failed before the fix. The key now hashes every packed byte
in approximately 8 MiB chunks, bounding host staging memory. This adds a
full GPU-to-host read at load time and invalidates the old sampled keys;
steady-state inference does not hash tensors. Validation after the fix:
local 3 passed / 1 GPU skip; XTX 4 passed (`7900-requant-cache.log`).

`benchmarks/fusion_accumulate.py --tokens 128 512 2048` completed on the XTX
(`7900-accumulate.log`), with 10 routes/token and hidden width 2560. Generated
fixed-point results were identical across six repeats at each size. They
matched the fp64 oracle rounded to fp16 at 128 and 512 tokens; at 2048 the
reported differing fraction rounded to 0.00%, but the maximum difference was
one fp16 step. This supports determinism for these cases, not arbitrary-input
exactness. Documentation now states quantization and signed-range limits.
No inference model uses this accumulating scatter path yet.
