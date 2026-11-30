# A fusion compiler proof of concept: the Flash-Next hyper-connection boundary

Measured 2026-11-14 on the RX 6800 (gfx1030, ROCm 7.14 SDK, Triton), Qwen3.8 Flash-Next Coder IQ1_M + MTP depth 3, route skip 0.12.

## What was built

`python/freetoken/fusion/` is a small compiler from a tensor-expression graph to Triton kernels:

- `ir.py`: values with named axes (`m` is the dynamic row axis; every other axis has a fixed size, and an input's axis order is its
  memory layout). Ops: elementwise, `cast` (an explicit rounding point), `reduce`, `contract` (the GEMV), `slice`, outputs.
  Structurally equal nodes are merged at construction (common-subexpression elimination).
- `compile.py`: the partitioner and code generator.
  - One kernel per contraction. Its prologue is what the activation needs that no earlier kernel made; its epilogue is what consumes
    the result. An epilogue `reduce` may only run over a small axis the program unrolls (the four hyper-connection streams).
  - A value one kernel makes and a later one needs is recomputed in that kernel's epilogue when it is elementwise over values already
    in memory, and otherwise written once by its producer. It is never recomputed in a contraction prologue: that runs in every program
    for every K chunk (measured: a down GEMV that recomputed the normalized streams took 30.8 us in the model, against 22.7 us for the
    plain GEMV loading them).
  - `split_stats`: a statistic over the K axis (an RMSNorm) either runs as a pre-pass loop inside the GEMV, which each program repeats,
    or as a separate row kernel first. The faster one depends on the row count, so the caller picks it.
  - Code generation unrolls the small static axes when it writes the source, so "load the activation chunk once and use it for all four
    stream outputs" falls out of the memo table; values that do not depend on the loop are hoisted above it; masked lanes are zeroed
    before any sum; contraction axes that are contiguous in both operands are coalesced into one flat K loop.
- `hc.py`: the boundary (one block's combine, the next block's mix) in that IR, with every rounding point of the unfused path. The
  model's `GatedResidual.combine_mix` runs it when the weights are dense and there are at most 8 rows (`FT_HC_FUSE=graph`, the
  default; `norm` is the earlier one-launch combine+norm; `0` is separate launches). The decoder defers each layer's MLP combine into
  the next block, so every boundary except the PLE one is one fused call.

The six launches of a boundary (combine, grouped RMSNorm, down GEMV, SiLU, up GEMV, gate mix) become three at decode/verify sizes: a
row kernel (combine and norm), the down GEMV with the SiLU in its epilogue, and the up GEMV with the gate mix in its epilogue.

## Kernel results (graph replay, 24 boundaries' weights so they stream from DRAM)

4 rows (the MTP verify), us per boundary:

| | down | up | the small kernels | total |
|---|---|---|---|---|
| unfused, current `small_gemv` configs | 27.8 | 27.3 | 14.2 | 69.3 |
| unfused, `small_gemv` at the tiles the generator picked | 20.1 | 22.0 | 14.2 | 56.3 |
| generated | 17.8 | 18.3 | 3.1 | 39.1 |

Part of the win is tuning, not fusion: the stock 4-row configuration of the down GEMV (`1/2048/2`) is slow. Parity: `R'` is bit-equal,
`x` and the inject logits match the unfused chain to 1e-6 at these tiles, and against a float64 reference the generated `x` is no
further off than the unfused one (`tests/fusion/test_fusion_hc.py`, 1 to 5 rows, fp16 and bf16, all three boundary kinds). The
generated kernels are bitwise deterministic over 200 repeats.

The benchmark does not reproduce the model's conditions for every kernel: inside the served model the stock down GEMV ran in 22.0 us
(profiled), not 27.8.

## End to end

`FT_STEP_TIMING` GPU time per decode step, four coding requests per arm (two greedy, two at temperature 0.7), arms run back to back:

| round | what changed | unfused (two runs) | generated (two runs) |
|---|---|---|---|
| 1 | first version (stats recomputed in the down GEMV) | 50.82 50.68 | 50.41 50.76 |
| 2 | load `rn` in the down GEMV | 50.84 50.70 | 50.33 50.69 |
| 3 | coalesced K loop, 2/2048/2 down tile | 50.75 50.82 | 50.14 49.72 |

The unfused arm is tight (six runs within 50.68-50.84). Round 3 is 0.85 ms (1.7%) faster per step. Tokens per second do not resolve it.
Profiled, the boundary chain went from 83 to 69 us and the step from 3348 to 3056 kernels.

## Second target: the GDN output tail

Added to the compiler for this: a graph without a contraction becomes one row kernel, and an output can be written as q8_1 blocks in
a given axis order (`output_q8`), so a transpose ahead of the quantizer is only a layout. `fusion/gdn.py` is the GatedDeltaNet tail
(gated RMSNorm, head re-tiling, the quantize for `out_proj`); `FT_GDN_FUSE=graph` (default) runs it at 8 rows or fewer when `out_proj`
is all vector-kernel GGUF, and hands the blocks to the GEMV, which never reads the float input. Four launches become one, 36 times a
step (3056 to 2948 kernels).

Graph replay, us per layer: 10.3 unfused, 3.6 generated at 4 rows (10.1 and 3.4 at 1 row). The int8 codes differ from the unfused
chain by at most one, in under 0.5% of positions (`tests/fusion/test_fusion_gdn.py`).

End to end it is not resolved: GPU ms per step 49.71 and 49.79 with `FT_GDN_FUSE=0`, 49.28 and 50.47 with it on (the second has two
stalled windows of 56 and 61 ms; medians 49.74, 49.9 against 49.27, 49.86). The kernel saving is 0.24 ms a step, below what this A/B
resolves.

Why the fused arms are noisier: replies are reproducible within an arm across server restarts, but the two arms' greedy text parts ways
after about 110 characters (a last-bit difference picks another token), so from there they route to different experts and fetch
different bytes. A step-time A/B between numerically different kernels compares different workloads; kernel-level timing is the
cleaner evidence for changes this small.

## Not worth generating

- q8_1 blocks straight from the up GEMV for the block input `x`: blocks need 32-wide output tiles and that kernel is fastest at 4-8
  (32-wide cost about 6 us more at 4 rows, the whole saving).
- The GDN front (conv update, delta rule) and the router chain are single specialized kernels with casts around them, not expression
  chains; fusing them is hand work in those kernels.
- Remaining expression chains (SwiGLU then quantize, 51 a step; QSA merge then quantize, 15) are worth about 0.25 ms together.

## Tooling for bringing up a model (2026-11-14)

The aim moved from "beat the hand-written kernels" to "write a new model's glue once and get correct, tuned kernels without hand
work; parity with hand tuning is a win". Three pieces were added for that:

- `fusion/reference.py` evaluates any graph with plain torch (fp32 with the rounding points, or fp64 without them for an error
  bound; q8 outputs quantized as ggml does). `reference.check(graph, kernel_outputs, inputs)` is the parity test for any graph, and
  the evaluator is a CPU path.
- Elementwise graphs with no large statistic compile to a tiled row kernel (the big axis split across programs, a reduction over a
  small axis unrolled), so activations, gates and mixes do not need a hand kernel either.
- `fusion/tune.py` times every variant of a graph in a captured graph, searches each kernel's tile by coordinate descent, and writes
  `fusion/tuned.json` keyed by GPU architecture, the compiled graph's key and the row count. `tune.best` reads it at run time; with
  no entry the caller's default applies. A code-generator change alters the key, so stale tunings never apply to different code.
  Tuning compiles dozens of variants and never runs while serving.

`benchmarks/fusion_tune.py` does all three for a list of cases and prints the scoreboard against the hand-written kernels in the
same harness. RX 6800, fp16, us per call:

| case | what the hand version is | rows | hand | generated | ratio |
|---|---|---|---|---|---|
| hc (layer boundary, 6 launches to 3) | unfused chain, current tiles | 1 | 50.9 | 39.5 | 1.29x |
| | | 4 | 70.4 | 42.9 | 1.64x |
| gdn_tail (4 launches to 1) | fla gated norm, transpose, quantizer | 1 | 10.2 | 3.2 | 3.16x |
| | | 4 | 10.4 | 3.6 | 2.93x |
| rmsnorm_q8 | DeepSeek `rmsnorm_q8_1`, hand-fused | 1 | 6.3 | 3.7 | 1.71x |
| | | 4 | 6.3 | 5.1 | 1.24x |
| combine_norm | Flash-Next `hc_combine_norm`, hand-fused | 1 | 3.4 | 3.3 | 1.04x |
| | | 4 | 3.5 | 3.9 | 0.91x |
| gate_mix | `hc_gate_mix`, hand-tuned tile | 1 | 3.5 | 3.2 | 1.08x |
| | | 4 | 3.5 | 3.2 | 1.08x |
| swiglu_q8 | `silu_and_mul` then quantizer | 1 | 5.9 | 3.2 | 1.85x |
| | | 4 | 5.9 | 3.2 | 1.85x |

About 3.2 us is the floor for one launch in a captured graph here. The tuner also overturned a hand rule: at one row it found the
three-kernel hyper-connection schedule at 39.5 us, where the hand-picked two-kernel one was 45.4.

End to end with the tuned tiles, both fusions on against both off (`FT_HC_FUSE=0 FT_GDN_FUSE=0`), GPU ms per decode step, two runs
each, back to back: 50.74 and 50.73 off, 49.29 and 49.29 on (-1.45 ms, 2.9%). Tokens per second: 45.1 off, 46.4 on (means of
four requests an arm; the sampled requests gained, the greedy ones did not, and four requests do not resolve that).

### Bringing up a new model with it

1. Trace a pure torch glue function with `fusion.trace.trace` (below), or write the graph directly (`fusion/hc.py` and `fusion/gdn.py`).
   Inputs declare their memory layout as named axes. Direct graphs need a `cast` wherever the reference stores a value; traced graphs
   insert those rounding points from torch dtypes. Add `output_q8` explicitly when the next library kernel consumes quantized blocks.
2. Compare `reference.evaluate` with the original torch function first, then use `reference.check` on the generated kernel outputs.
   Checking the kernel against the graph alone cannot catch an incorrectly traced or manually transcribed formula.
3. Add a case to `benchmarks/fusion_tune.py` and run it on the target GPU; commit the `tuned.json` it writes.
4. Call the compiled graph from the layer, behind a row-count limit, with the library kernels as the fallback.

What the compiler does not cover, and a new model still needs from the kernel library or by hand: quantized-weight GEMVs (the ggml
MMVQ/MMQ kernels; a `contract` weight must be dense), attention, rotary embedding, gathers and top-k, convolutions and recurrent
state updates.

### Torch front end (2026-11-14)

`fusion/trace.py` uses torch FX to capture a pure tensor function, then lowers its nodes to the existing IR. No example tensors or GPU
are needed to trace. The input specifications describe the logical torch shapes; the compiled runtime still takes flattened
`[rows, columns]` activations and contiguous weights. The leading `m` dimension remains dynamic, so one graph handles decode and MTP
row counts. Static dimensions and dtypes are part of the graph and must match the supplied tensors.

```python
import torch
from freetoken.fusion import reference
from freetoken.fusion.compile import Unsupported, compile_graph
from freetoken.fusion.trace import TensorSpec, trace

def norm(x, w):
    f = x.float()
    normalized = f * torch.rsqrt(f.square().mean(-1, keepdim=True) + 1e-6)
    return {"y": (normalized * w.float()).to(x.dtype)}

graph = trace(norm, sizes={"h": 4096}, inputs={
    "x": TensorSpec(("m", "h"), torch.float16),
    "w": TensorSpec(("h",), torch.float16),
})
feed = {"x": torch.randn(4, 4096, dtype=torch.float16, device="cuda"),
        "w": torch.ones(4096, dtype=torch.float16, device="cuda")}
torch.testing.assert_close(reference.evaluate(graph, feed)["y"], norm(**feed)["y"])
kernel = compile_graph(graph)
reference.check(graph, kernel(feed), feed)
```

Return a tensor (named `output`) or a dictionary of tensors. Float outputs are flattened in the logical output dimension order.
To emit q8 blocks as well, use `graph.output_q8("xq", graph.outputs["y"])` before compilation. The regular tuner accepts this graph
unchanged; `rmsnorm_q8`, `combine_norm`, and `gate_mix` in `benchmarks/fusion_tune.py` now use traced torch formulas and compare the
graph's evaluator against those formulas before tuning.

Equal-sized `torch.chunk` / `Tensor.chunk` results can also be unpacked or indexed with static integers. For example,
`gate, up = gu.chunk(2, dim=-1)` followed by SiLU and multiplication now traces directly. The `swiglu_q8` tuning case uses this path.
Chunking across tokens or into unequal pieces is rejected; arbitrary tensor slicing remains unsupported.

Supported operations are add/subtract/multiply/divide, negation, square, sigmoid, SiLU, rsqrt, fp32/fp16/bf16 casts, single-dimension
sum/mean with optional keepdim/dtype, unsqueeze, transpose/permute, and `F.linear` with explicit dense weight and optional bias inputs.
Each low-precision torch operation introduces a rounding point, even if the source has no explicit `.to()` at that point. Layout
changes become an IR `permute`: named coordinates stay the same, and stores use the requested order without a separate copy kernel.
Broadcasting is checked positionally before lowering to named axes; equal dimension sizes do not imply equal axis meanings.

This is an opt-in front end for trusted, pure glue functions, not a whole-model importer. Shape-changing reshape/view/slicing,
tensor-dependent control flow, undeclared module attributes, in-place writes, `out=`, unsupported dtypes and operators,
and reductions across tokens raise `Unsupported`. Diagnostics identify the FX node when lowering fails, including unused operations
that could have side effects. Supply weights as function arguments and shape activations at the caller boundary. FX executes Python
with proxy arguments while recording; it does not sandbox arbitrary Python effects.

For an `nn.Module` with direct parameter attributes, `parameters={"weight": TensorSpec(("h",), dtype)}` declares those attributes as
runtime inputs. Shapes and dtypes must match the module parameters at trace time. Nested parameter paths and arbitrary attribute
constants are not imported automatically.

Catch `Unsupported` from both `trace` and `compile_graph` during setup to retain the original implementation. There is no automatic
runtime retry, graph partitioning around unsupported operations, or change to serving defaults. The new entry point uses the same
backend and tuning machinery as manual graphs.

Validation: the full fusion suite passed on the RX 6800 (119 tests), using a temporary package overlay while leaving the serving
checkout unchanged. New cases compare traced expressions and GPU output against independent torch formulas for eager rounding,
normalization/broadcast/layout, and dense linear plus SiLU, including fp16 and bf16. Local CPU validation passed 24 tests and skipped
95 GPU cases. The traced `rmsnorm_q8`, `combine_norm`, and `gate_mix` benchmark cases also passed torch/graph and GPU parity at their
production dimensions with 1 and 4 rows. These are correctness results; this front-end change makes no new throughput claim.

## What this says

Further manually identified opportunities, generic dataflow recognition, scalar
row reductions, clamp support, and comparisons with the existing hand-tuned gate
and activation kernels are documented in [fusion-opportunities.md](fusion-opportunities.md).
Stable softmax pooling, LayerNorm, automatic row tiling, and measured fallback
selection are documented in [fusion-softmax.md](fusion-softmax.md).

### New architecture bring-up: Qwen3-0.6B

The next compiler integration target is the small dense `Qwen/Qwen3-0.6B`, rather than a large offloaded model. The checkpoint was
downloaded on the RX 6800 host at Hugging Face revision `c1899de289a04d12100db370d81485cdf75e47ca`. Use ordinary decoding, no draft model,
and compare reference torch, existing FreeToken kernels, and generated glue. This is a new compiler target; FreeToken already has a
Qwen3 loader and attention implementation, which should be reused.

The installed Transformers `Qwen3RMSNorm.forward` rounds its normalized input before weight multiplication. The existing FreeToken
Triton norm multiplies by the weight before the final rounding. Neither intermediate equality nor identical routes/tokens should be
assumed between these paths. The front end now accepts explicit `parameters={"weight": TensorSpec(...)}` declarations for a module's
direct parameter attributes, keeping weights as runtime inputs and tracing the original torch method without rewriting its formula.

The completed bring-up, reference comparisons, interleaved serving measurements, and reproduction commands are in
[qwen3-fusion-bringup.md](qwen3-fusion-bringup.md). The new integration uses generated decoder/final norms and SwiGLU activations,
reusing the existing Qwen3 loader, projections, rotary embedding, attention, and KV library paths.

First GPU gate completed: `benchmarks/bench_qwen3_fusion.py` reads the checkpoint's first decoder and query norm weights, traces the
installed Transformers norm module, and checks the generated GPU output against that original module. All 12 combinations of the
two norm shapes, fp16/bf16, and 1/4/16 rows passed. Raw timing, errors, and launch configurations are recorded in
`qwen3-fusion-norm-results.json`. The generated hidden norm meets the 10% proximity target at 1 and 4 rows, but misses it at 16 rows;
the query norm meets it at all tested row counts. The hand norm's rounding differs from the reference, as anticipated. These timings
were taken with the LAN server resident and are preliminary kernel evidence, not model-level throughput results.

Reproduce on the test host with its existing `ft-env.sh` environment and the updated fusion package on `PYTHONPATH`:

```bash
python benchmarks/bench_qwen3_fusion.py \
  /home/ajkerchum/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca \
  --json /tmp/qwen3-fusion-norm-results.json
```

Qwen3 integration is now opt-in with `FT_QWEN3_FUSE=1`. Decoder and final norms use the traced Transformers reference, including
the residual addition, for 1-4 GPU rows in fp16/bf16. Other shapes retain the existing library norm. Weights remain the original
loader-managed tensors; no checkpoint conversion or custom GPU kernel was added. The compiler caches the graph by width, epsilon,
dtype, and presence of a residual. The implementation is in `models/qwen3/fusion.py`.

The final combined fusion and Qwen3 suite passed 137 tests on the RX 6800. Boundary tests compare the returned residual and normalized
output with the original Transformers formula, and activation tests preserve the rounding after SiLU. Real FreeToken prefill/decode
matched all 68 checked reference top-1 choices in both baseline and generated arms. Serving output hashes matched across 12 generated
and 12 baseline responses; throughput met the near-hand-tuned target. The integration remains opt-in with its validated shape guards.

- Removing a launch inside a captured graph is worth less than the trace gaps suggest (as with the DeepSeek barrier fusion): the first
  version removed 385 kernels per step and saved nothing, because its fused down GEMV was 8 us slower than the plain one.
- The decision that mattered was where values live (recompute versus store) and loop shape, not the fusion itself. The compiler encodes
  those as rules now.
- Microbenchmarks rank variants correctly but misstate absolute in-model times; confirm with the step timer.

## Reproducing

```
python -m pytest tests/fusion tests/kernels/test_hc_fusion.py tests/models/qwen4_exp/test_skeleton.py
python benchmarks/bench_fusion_hc.py --rows 1 4 [--sweep]
~/fn-chain.sh "A:SKIP=0.12,FT_HC_FUSE=0" "G:SKIP=0.12,FT_HC_FUSE=graph" ...   # bench host, FT_STEP_TIMING=40
```
