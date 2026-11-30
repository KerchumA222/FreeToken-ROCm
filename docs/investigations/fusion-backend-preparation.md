# Automatic backend preparation and selection

`freetoken.fusion.PreparedRegion` now owns backend discovery, preparation,
validated offline measurements, persistent decisions and runtime dispatch.
Models describe graph regions and retain their ordinary fallback; they do not
choose kernel schedules or maintain their own compiled-backend dictionaries.

## Lifecycle

1. Construct a descriptor from a traced `Graph`. The operation-based catalog
   offers Triton, a split-prologue Triton candidate, plus native inline and
   split-activation HIP candidates for packed contractions with prologues.
   Unsupported candidates are reported and declined.
2. Run `autotune` explicitly offline on representative rotating inputs. It
   verifies generated outputs against the graph reference before and after
   tile tuning. Validation starts with small tiles under the search resource
   budget, including the full M*N*K contraction tile footprint.
3. Compare each validated candidate with the existing implementation, using
   alternating measurement order and the least favorable run's median ratio.
   Pure-region searches and comparisons now batch approximately 64 calls per
   captured graph to amortize WSL submission overhead; the manifest records
   that count. Both generated and fallback use the same batch.
   The default requires a 5% improvement. Save all measurements and decisions
   atomically, including negative results; no manual tuning-table edits.
4. On startup, `prepare` loads the cache and builds the fastest qualifying
   recipe for each measured row count. It tries the next eligible recipe if
   compilation or source-key validation fails. Other recipes are not built.
   Without a cache, existing exact source-keyed measurements can bootstrap one
   default candidate per backend; unmeasured calls retain fallback.
5. Warm selected kernels on real input signatures outside capture, either
   through `prepare(..., examples=...)` or normal eager warmup. Calls inside
   capture never compile or tune and decline unwarmed signatures.

The cache is under `~/.cache/freetoken/fusion/backends`;
`FT_FUSION_BACKEND_CACHE` overrides the directory. It binds graph arithmetic,
shapes and dtypes, recipes, compiler/verifier source, GPU architecture/name/CU
count/wave size and Torch/HIP version. Each row-count record additionally binds
physical input shapes, strides and pointer alignment. Cached compiled source
keys are checked again on load. Legacy measurements have no layout signature,
so their bootstrap path requires contiguous inputs.

There is no nearest-row extrapolation. Missing, stale, invalid, unvalidated or
mismatched entries return `None`, leaving the existing model path in control.
No input values or weights are written into the decision cache.

## Generic API

```python
from freetoken.fusion import PreparedRegion

region = PreparedRegion(graph)

# Offline: each feed is a dictionary of the graph's named tensors.
region.autotune({1: feeds_at_one_row, 4: feeds_at_four_rows}, library_callable)

# Fresh process/startup: compile selected recipes, then warm on actual inputs.
region.prepare(device, examples=warmup_feeds)

# Forward: no timing, compilation or cache writes.
outputs = region(actual_feeds)
if outputs is None:
    outputs = library_callable(actual_feeds)
```

The library callable returns the graph's output names, shapes and dtypes and
must leave inputs unchanged. Generated candidates are checked against the
compiler graph; this does not establish general model quality against a
numerically different library algorithm. Automatic timing currently accepts
pure, row-leading graphs; state-mutating scatter graphs are declined.

A model op can expose `fusion_regions(dtype, device)`, returning
`[(name, region), ...]`. `prepare_model` visits these declarations once per
shared descriptor. Engine startup calls it after weight loading/finalization
and before graph construction, including the GPU MTP head. Ordinary warmup
then prepares any row/layout specializations used by capture.

The Qwen3.x shared expert now uses this interface. Its existing
`FT_NATIVE_SHARED_DOWN=1` flag remains the opt-in for this experimental hook,
which can now select either supported backend. Its activation/packed-weight
checks and model fallback remain in place. The native factory is retained
only for explicit schedule experiments.

## Offline command and reload check

The existing packed benchmark provides the complete automatic workflow:

```bash
export HSA_ENABLE_DXG_DETECTION=1
export PYTHONPATH=python
export FT_NATIVE_SHARED_DOWN=1
export FT_FUSION_BACKEND_CACHE=/tmp/fusion-backends
python benchmarks/fusion_packed.py --shared-down --auto-select --weights weight.pt --rows 1 2 3 4 --json measured.json
python benchmarks/fusion_packed.py --shared-down --auto-select --prepare-only --weights weight.pt --rows 1 2 3 4 --json reloaded.json
```

The optional packed payload contains `w`, `n`, `k`, and `tensor`; without it,
`--n 2560 --k 640` constructs synthetic IQ4_NL weights. The second invocation
runs in a fresh process, loads decisions without timing, warms the selected
paths, checks outputs, and verifies that the actual model dispatcher agrees.
The preparation report lists the recipes built and exact selected row counts.

## Validation scope

Tests cover operation-based discovery, pure-graph restrictions, offline tuning
and cache reload, stale source/unvalidated/corrupt decisions, exact row/layout
matching, cold capture fallback, changed-input replay, and a real shared-expert
model's declaration/startup/forward path. Synthetic timing entries in tests
exercise dispatch branches only and are not performance evidence.

Actual-weight search/reload artifacts and final test results accompany this
report. These are region measurements and lifecycle checks, not a whole-model
serving throughput or quality claim. The experimental flag stays off by default.


Results before the performance-gap changes on the RX 7900 XTX:

- Actual shared-expert weights: discovery and validation covered Triton,
  inline HIP and split HIP at rows 1/2/3/4. The final search selected inline
  HIP at one row, split HIP at two, and fallback at three/four. A fresh
  process loaded those same choices and built only the two selected recipes;
  the actual model dispatcher matched the generic region results exactly.
  See `fusion-backend-auto-7900.json` and `fusion-backend-reload-7900.json`.
- A plain 4096-wide RMSNorm graph automatically selected Triton at one/four
  rows. Fresh-process reload built only Triton, and changed-input captured
  replay matched the Torch formula. See `fusion-backend-triton-7900.json`
  and `fusion-backend-triton-reload-7900.json`.
- Full fusion plus Qwen4 MTP regression: **339 passed**.
- RX 6800 preparation/cache/model/capture subset: **12 passed**.
- Engine and public API imports passed; `git diff --check` passed.

The norm validation was run with the public API directly; no model/backend
registration or native scheduling override was needed. The synthetic norm
inputs and actual-weight shared region are bounded examples, not claims
about full-model serving quality or throughput.

The newer [performance-gap investigation](fusion-performance-gap.md) changes
default row scheduling, dispatch preparation, IQ4-NL lookup and offline capture
batching. Compiler identity invalidates earlier manifests; their numerical
timings and row choices should not be mixed with the newer capture protocol.
