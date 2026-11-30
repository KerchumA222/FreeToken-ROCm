# Tuning a hand-written kernel through the compiler's tuner: sparse attention

RX 6800 (gfx1030), Flash-Next Coder IQ1_M, MTP depth 3 with the shortlist draft head, route skip 0.12.

The sparse attention kernel (`kernel/triton/qsa/attend.py`) is the third largest item of a decode step: 14.7 launches and
3.4 ms of a 42 ms profiled step. Its launch settings were a table measured on a GB300. This pass asks what the fusion compiler can
do for it, and the answer is in its tuner rather than its code generator.

## What was measured first

At the live shape (24 query heads over 2 KV heads of 256, 2,051 selected keys a row, TurboQuant 4-bit pages), four rows:

| change | kernel time | note |
|---|---:|---|
| built-in settings (16-key tiles, 32 splits, 4 warps, 2 pipeline stages) | 293 us | |
| every tile width, split count and warp count, 2 stages | 275 us at best | the built-in choice is already the best of these |
| value decode factored out of the dot product | 300 us | an algebraic rewrite a code generator could do |
| key scale applied to the scores instead of the keys | 272 us | same; gone once stages are 1 (205 against 204 us) |
| upper bounds: no code norm, no centroid lookup | 258 to 285 us | |
| dense fp16 pages instead of TurboQuant | 193 us | the cost of decoding at all |
| split-merge launch removed | 285 us | |
| **1 pipeline stage** | **227 us, 204 us tuned** | bit-identical output |

So rewriting the arithmetic is worth a few percent at most, and the one large effect is a launch option nobody had searched:
Triton's loop pipelining (`num_stages`), which stages the next tile's loads ahead of the dot products. That pays on GPUs with
asynchronous copies into shared memory; on RDNA2 it is overhead.

The same option does nothing for generated kernels (they have no `tl.dot` loop to pipeline): the tuned boundary, GDN tail, Q/K,
MTP prologue and activation kernels time the same to 0.1 us at 1, 2 and 3 stages, with identical output.

## What was added

`freetoken.fusion.library`: a hand-written kernel declares its name and the Triton functions it is made of, and gets what
generated kernels have.

- `search` runs coordinate descent over a space of launch settings from the kernel's built-in ones, timing captured graphs with
  the tuner's timer. A candidate must first pass a result check against the built-in settings.
- Entries go in the same `tuned.json`, keyed by GPU architecture, kernel name, a hash of the kernel's source, its shape and the
  row count. Editing the kernel drops its tuning.
- `lookup` returns the settings measured nearest the row count (within 2x), or nothing, in which case the kernel's own profile
  runs. A miss at decode sizes is reported once, like an untuned generated kernel.

The sparse attention kernel uses it: `(block_n, splits, warps, stages)`, searched by
`benchmarks/fusion_tune.py --cases qsa_attend`. `FT_QSA_TUNED=0` ignores the table. Adding another kernel is a `Tunable`, a
`lookup` call where it picks its launch settings, and a case in the benchmark.

## Result on the kernel

`qsa-attend-tuning-rx6800.log`:

| rows | built-in | tuned | | settings |
|---:|---:|---:|---:|---|
| 1 | 133.1 us | 95.2 us | 1.40x | 16-key tiles, 64 splits, 4 warps, 1 stage |
| 2 | 198.1 us | 134.0 us | 1.48x | 16, 64, 4, 1 |
| 3 | 215.2 us | 156.2 us | 1.38x | 16, 32, 2, 1 |
| 4 | 276.4 us | 204.2 us | 1.35x | 16, 32, 4, 1 |

Every chosen setting returns the same bits as the built-in ones on the tuning input.

## A miscompile the search found

On Triton 3.8 / gfx1030, 32-key tiles on 2 warps with 1 stage return wrong values in nearly every element (errors as large as
the output itself), on synthetic and on test-pool data. 16 keys on 2 warps, 32 keys on 4 or 8 warps, and 32 keys on 2 warps with
2 stages are all correct. The search rejected it through its result check; the kernel wrapper now also refuses that combination
(it keeps 2 stages when a tile is wider than 8 keys a warp), and a test covers it. One-warp settings are left out of the search:
they are 10x slower, and a sweep through them ended in a GPU memory fault that could not be reproduced one setting at a time.

This is why the result check is part of the search and not optional: a launch setting is supposed to be a schedule, but on this
toolchain it can change the answer.

## Serving

`qsa-attend-ab-rx6800.json`, fresh servers in the order off, on, off, on:

| arm | ms per step | greedy tok/s | sampled tok/s | drafts accepted | QA |
|---|---:|---:|---:|---:|---:|
| built-in | 50.1 | 57.3 | 51.6 | 0.626 | 20/20 |
| tuned | 48.9 | 58.7 | 52.9 | 0.626 | 20/20 |
| built-in | 50.2 | 57.2 | 51.8 | 0.626 | 20/20 |
| tuned | 48.9 | 58.7 | 52.7 | 0.626 | 20/20 |

1.25 ms a step (2.5%), and 2.4% more tokens a second greedy, 2.1% sampled. Acceptance and tokens per step are the same in all four
arms because the arithmetic is: this is the first change in this series whose tok/s can be read directly.

## What is left here

- **Generating the kernel from the graph IR** would need paged gathers, the TurboQuant decode and an online softmax as ops. The
  measurements above bound what it could return on this GPU: a few percent of the kernel from rewrites, plus folding the query
  rotation (18 us a layer as separate launches) and the split merge (about 7 us) into it, about 0.3 ms a step together.
- **Other hand-written kernels with fixed launch settings** that are visible in the step: the gating delta-rule update
  (72 launches, 1.4 ms, one warp and three stages, tied bit for bit to the state replay kernel), and the block-score and top-k
  kernels of the selection (small at this context length, GB300 settings).
- **Prefill rows** of the attention kernel are not tuned through this path yet; `FREETOKEN_QSA_AMD_PREFILL_TUNING` still decides
  them.
- **RX 7900 XTX**: not measured (in use). Its entries would be `gfx1100|lib:qsa_attend:...`; until then it runs the built-in
  settings and says so once.
