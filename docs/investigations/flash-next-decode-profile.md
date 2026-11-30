# Flash-Next decode profile and the DeepSeek fusion flags

Qwen3.8 Flash-Next Coder IQ1_M with the MTP draft head (depth 3), RX 6800, disk tier, 128k context, route bias 0.8.
Measured 2026-11-09 after the DeepSeek V4.1 fusion work (see `deepseek-v41-decode-profile.md`).

## Do the DeepSeek flags apply

No, with one exception that does nothing.

- `FT_FUSE_ROUTER_BIAS`, `SHARED_Q8`, `WO_A`, `NORM_CAST`, `TQ_PACK`, `TQ_ROTATE`, `INDEXER_ROWS`, `NORM_Q8` and `BARRIER` live in
  `models/deepseek_v41` and `kernel/triton/dsv41`. Flash-Next is a different architecture (hyper-connection residuals, QSA sparse
  attention, GDN layers) and never reaches that code. Setting them is a no-op.
- `FT_ADMIT_KERNEL` is shared (the disk-tier graph admission) and Flash-Next uses it. Four coding requests per arm, two greedy and two at
  temperature 0.7, ABA back to back:

  | arm | tok/s per request | mean |
  |---|---|---|
  | base A | 43.2 42.2 37.5 41.5 | 41.1 |
  | `FT_ADMIT_KERNEL=1` | 44.0 41.0 38.1 42.0 | 41.3 |
  | base B | 43.3 43.5 38.0 40.9 | 41.4 |

  Inside the noise, as on DeepSeek. It stays off.

The PLE disk path now runs in wait-sync mode on this runtime (explicit graph memop nodes); the smoke test generated correct text at the
same 38-44 tok/s as before.

## Where a step goes

`FT_STEP_TIMING` (now also covering the verify replay) and `FT_LOOP_TIMING` (now also covering the non-overlap loop that speculative
decoding uses). Greedy request, ms per decode step:

| part | ms |
|---|---|
| verify graph on the GPU (forward plus greedy tail) | 56-60 |
| draft chain launch and run (two chained MTP head steps) | 7-8 |
| scheduling (messages, batch prepare, drain) | about 1 |
| step | about 66 |

About 2.8 tokens per step at 43 tok/s. A sampled step launches for 11.5 ms (the sampler and head pass run eagerly) but waits only 53 ms,
so it takes the same 66 ms; sampled requests are slower per token (38-41 against 43) because fewer drafts are accepted, not because of
host time. The host is not the bottleneck: the 7 ms the step timer reports between verify graphs is the draft chain running on the
GPU. Do not read it as idle.

## What the trace says about fusion

One profiled graph step has 3441 kernels, 2641 of them under 10 us, 57 ms busy and 20 ms idle in 2-5 us gaps. The largest single
kernel is `fast_index_copy_multi`, the expert fetch from the host pool: 13.4 ms of the 57 busy. `benchmarks/fusion_advisor.py` ranks
the fusable segments (profiled milliseconds, of a 77 ms profiled step):

| rank | chain | per step | est. saving |
|---|---|---|---|
| 1 | hyper-connection: combine, norm, GEMV, silu, GEMV, gate mix | 94 x 6 kernels | 3.1 ms |
| 2 | GDN: conv update, gating delta rule, norm, q8 | 36 x 9 kernels | 1.8 ms |
| 3 | router bias terms, router, LRU ensure | 51 x 5 kernels | 1.1 ms |
| 4 | attention input prep (norm, rope, QKV, store) | 13 x 14 kernels | 1.0 ms |
| 5 | QSA index compress, select | 13 x 15 kernels | 1.0 ms |

All thirteen together would save about 10 ms of the profiled step; the DeepSeek calibration (about 6 us per removed kernel, measured
without the profiler) puts a realistic share of that at 2-6 ms of the real 66 ms step, and each single chain at about 1%. A vendored
`hc_combine_norm` kernel already exists in `kernel/triton/hc.py` and is not wired in; it would remove one of the six kernels in chain
1. (2026-11-14: wired in, then superseded by generated boundary kernels; see `fusion-compiler-poc.md`.) The two base arms differed by 0.7% in mean and single requests by several percent, so a 1% change cannot be resolved with four-request A/Bs; none of this was built.

## What would move this model

The levers are the same as on DeepSeek, in order: fewer expert bytes moved (route skip, host-pool hit rate), then fewer draft chain
steps per accepted token, then kernel count. The kernel flags built so far do not reach it.
