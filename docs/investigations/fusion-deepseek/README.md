# The compiler's new tools on DeepSeek V4.1, and what DeepSeek says is missing

RX 6800 (gfx1030), DeepSeek V4.1 Flash IQ2_XXS through the disk tier, the recorded fast configuration
(`benchmarks/run_dsv41_flash.sh`: route bias 0.3/0.3, graph decode, the seven hand fusions, memory ratio 0.92, 16k context).
Each arm is a fresh server, 12 greedy 128-token decodes (the first two dropped) and the 24-question QA probe
(`serving-rx6800.txt`). The Flash-Next LAN server was stopped for the runs and restarted afterwards.

## Where a step goes

Profiled graph step (`FT_TORCH_PROFILE=6`), before any change: 2,427 kernels, 78.1 ms span, 66.6 ms of it in kernels.

| | ms per step |
|---|---:|
| host wait for experts (`BatchStreamOp`, disk-tier admission) | 26.6 |
| quantized GEMVs (Q5_K dense, IQ2 experts) | 19.0 |
| expert copies to the GPU | 7.9 |
| attention (sparse kernel, two rotations, indexer, pack, top-k) | 6.1 |
| everything else (mHC, norms, router, rope, elementwise) | 4.7 |
| unquantized GEMMs/GEMVs (hipBLASLt) | 2.3 |

The fusion advisor (`advisor.json`) prices all repeated small-kernel chains at 4.5 ms; at the 1.6 to 2.2 us a removed launch
actually saved on Flash-Next and on DeepSeek's barrier fusion, that is about 2 ms. The biggest item is not GPU work at all: the step
waits on the host for experts, which explains why every kernel change below moves tokens per second less than GPU time.

Nothing from the compiler ran on DeepSeek before this pass: its generated kernels are Flash-Next's, and DeepSeek's hand kernels kept
the launch settings they were written with.

## What was applied

**Launch-settings search on the sparse attention kernel** (`fusion.library`, case `dsv41_attend`). The decode split-K kernel was
16-key tiles, 7 splits, 8 warps, 2 pipeline stages. Searched: 16 splits and 1 stage. Kernel-only, at the live shape (64 heads, 512-wide
TurboQuant latent, 128 window + 512 compressed rows): 146 to 92 us, and 69 to 54 us with 75 live compressed rows; the same largest
error against the fp64 reference in both (2.9e-4 and 6.3e-4). Served: 63.1 to 39.5 us a call, 40 calls a step. `FT_DSV41_TUNED=0`
restores the built-in settings.

**A fast Walsh-Hadamard transform for the TurboQuant rotation** (`kernel/triton/hadamard.py`). The rotation is
`diag(signs) H / sqrt(d)`, but it ran as a dense 512 x 512 fp32 product (the tuned `rotate_rows` kernel, 28 and 18 us for the query and
output sides). The transform does `d log d` additions instead and reads nothing but the rows: 2.4 us a call served, 80 calls a step,
1.95 to 0.2 ms. Same error against fp64 as the dense kernel. `turboquant.hadamard_rotation` records its signs on the tensor, and every
rotation site uses the transform when they are there: DeepSeek's attention and pack, Flash-Next's QSA query rotation and the
TurboQuant decode and store. `FT_FAST_HADAMARD=0` restores the dense products. Searching the dense kernel's tiles found nothing
(it was already at its best, 28.9 us); the win was in recognizing the matrix.

**The small-row Triton GEMV for unquantized linears** (`FREETOKEN_SMALL_GEMV=1`). Not in DeepSeek's recipe until now; it replaces
the hipBLASLt GEMMs of the indexer and compressor projections: 2.3 to 1.5 ms a step. Now on in `run_dsv41_flash.sh`.

Profiled step with all three: attention 6.1 to 3.4 ms, unquantized GEMVs 2.3 to 1.5 ms, 3.4 ms less GPU work a step.

Serving, mean tok/s of ten decodes, two interleaved rounds, QA 24/24 in every arm:

| arm | round a | round b |
|---|---:|---:|
| as before | 20.08 | 20.25 |
| fast Hadamard | 21.32 | 20.73 |
| + tuned attention | 20.66 | 20.91 |
| + small GEMV (all) | 20.56 | 20.99 |

About +3% (20.2 to 20.8), with single runs spread from 17 to 22 tok/s by expert faults, so the arms do not separate from each other.
The GPU-time measurement above is the reliable one.

## What DeepSeek showed is missing in the compiler

DeepSeek's mHC sublayer boundary is the largest remaining glue: stage 1, stage 2+3, RMSNorm and `quantize_q8_1`, 80 times a step.
Writing it as fusion graphs (`fusion/mhc.py`, checked against the torch reference to 1e-7) found three compiler defects, now fixed:

1. **Values computed from inputs alone were rejected.** A window of a bias vector or a scalar out of a scale tensor belongs to no
   contraction, and the partitioner raised `Unsupported`. They now go to the earliest kernel that uses them, or to the row kernel ahead
   of the contraction when they reduce over a large axis or only an output reads them.
2. **Values beside a contraction landed in its epilogue.** The layer input and its norm are computed from the streams the gate GEMV
   reads, not from its result, and have the hidden axis; the GEMV epilogue cannot reduce over it. They now run in the row kernel
   beside the streams.
3. **A slice that renames an input axis read the wrong rows.** `sum_i comb[i, s] R[i]` with `R[i]` a renamed slice of `R[s]` loaded
   stream `s` for every term: the code generator reused the destination's index for the source. The kernel compiled and ran, and
   was wrong (CPU reference exact, GPU residual off by up to 5). It now re-indexes the source except for the GEMV epilogue's windows of
   its own output axis, where the shortcut is correct. No existing kernel's source changed (Flash-Next's tuned keys are identical).

With those, the boundary compiles to three kernels (a row kernel for the streams, the statistic, the layer input, its norm and q8
blocks; the gate GEMV; the gate math) and matches the hand kernels (residual and gates to 5e-7, norm bit-identical). It is
0.93x the hand path (20.9 against 19.4 us, `benchmarks/fusion_dsv41_mhc.py`), so it is not wired in. The reasons are the next
features:

- **Split-K for narrow, deep contractions.** The gate GEMV is 24 outputs over 20,480 inputs. The generated GEMV tiles the output axis
  only, so it runs a handful of programs; the hand stage 1 splits the 20,480 over 40 programs and sums the parts in stage 2. The
  compiler needs a split-K schedule (partial sums plus a reduction, where the hand kernel puts the gate math).
- **Epilogues that combine windows of the output axis.** The gate math reads the pre, post and comb windows of the 24 outputs and
  combines them; a GEMV epilogue maps every window onto the same lanes and cannot. With that, gates fold into the GEMV and the
  boundary is two launches.
- **Recognizing structured constant operands.** The Hadamard rotation was found by reading a profile, not by the compiler. A
  contraction with a weight that is constant and structured (Hadamard, permutation, diagonal, block-diagonal) has a cheaper lowering;
  the IR could carry that as a weight kind, the way it carries packed ggml formats.
- **Producer-side q8_1.** 243 `quantize_q8_1` launches a step on DeepSeek (every Q5_K GEMV quantizes its own input). The compiler
  already emits q8 blocks from a row kernel: DeepSeek's sublayer norm with blocks (`FT_DSV41_GENERATED_NORM=1 FT_FUSE_NORM_Q8=1`,
  case `dsv41_norm_q8`, now tuned) is 4.0 against 6.0 us for RMSNorm plus quantize and bit-identical. The q_a norm before q_b, the
  SwiGLU before the shared-expert down projection and the MoE weighted sum are the other producers.
- **Library choice per shape.** The small-GEMV gain above came from a flag nobody had set for this model. The measured backend
  selection Flash-Next uses (`fusion/backend.py`) should decide this per shape instead.

And the hand kernels whose launch settings are still fixed: the indexer logits kernel (88 us, 8 a step; one pipeline stage measured
80 us), the fused TurboQuant pack (10 us, 44 a step), the top-k levels.

## Files

`fusion/library.py` gains per-launch timing (`calls`) for searches that launch several layers' worth per run. Tuning cases
`dsv41_attend`, `dsv41_rotate`, `dsv41_unrotate` and `dsv41_norm_q8` in `benchmarks/fusion_tune.py`. Tests:
`tests/kernels/test_hadamard.py`, `tests/fusion/test_fusion_mhc.py` (including the renamed-slice case). 400 fusion, kernel and DeepSeek
tests pass on the RX 6800.
