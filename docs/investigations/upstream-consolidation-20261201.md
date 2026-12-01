# Consolidating with upstream after the 2026-11-30 merge

The merge of FlashML-org/FreeToken through `1bfb1a9e` kept every overlapping feature on both sides. This pass decided, per
overlap, what stays, measured on the RX 6800 (gfx1030, ROCm 7.14, Triton 3.8). The rule: keep our diff from upstream small, so
the next rebase conflicts less, unless ours is measurably better or upstream cannot serve the case.

## Outcomes

| Area | Decision | Evidence |
|---|---|---|
| DeepSeek V4.1 GGUF | **Upstream's** loader, packed `wo_a` and quantized embedding; ours adds only the earlier ISTA layout | 22.0-23.3 tok/s against 18.1-20.5 pre-merge, QA 24/24; 1073 expert slots against 890 |
| `wo_a` at decode | **Upstream's** one batched ggml `mul_mat` over the groups | part of the line above; `wo_a_groups`, `FT_FUSE_WO_A`, `FT_WO_A_EXACT` and `q5k_gemv` removed |
| TurboQuant row format | **Upstream's** `RowFormat` + `metadata_bytes`; `v41_row_format.py` removed | one table of row formats, code 5 |
| `q8_0` KV cache | **Retired** for upstream's `int8_per_token_head` | `q8_0` served only plain FULL attention on the MHA pool; int8 serves Flash-Next (QSA) at QA 43/44 x2, the same as TurboQuant |
| Per-token-head KV in fp16 | **Upstream's** formats + two small changes | the decode kernel and the QSA wrapper hand the kernels a bf16 query; `--dtype float16` allowed |
| MTP (Qwen3.5, Flash-Next) | **Ours stays** | upstream's `Qwen4ExpMTPDraft` reads only `mtp.*` Strata packs, not llama.cpp `nextn` sidecars, and has no depth-by-batch, draft-head shortlist or sampled drafts |
| DFlash 2 | **Both stay**: ours for Flint, upstream's for Qwen3.5 / Flash-Next | upstream refuses sliding-window targets; ours on Flint: 15.2-15.8 tok/s against 10.7-11.0 plain |
| `attention.py` (Triton) | **Upstream's** plus 3 small edits | the fp16 decode cast, the decode grid fix, `head_dim <= 256` on the sliding-window split rule |

## Merge regressions found on the way

- QSA sparse attention lost its gfx1030 launch tuning: the stored settings are keyed by a hash of the kernel source, which the
  merge changed. Flash-Next decode fell 6% (55.8 -> 52.6 tok/s single stream; the kernel 156 -> 243 us a call). Retuned;
  `dsv41_attend` too. `tests/fusion/test_tuned_sources.py` now fails when a tuned kernel's source has moved on.
- `engine._load_weights` ran freetoken.spec's `prepare_target` for the in-tree drafters: dflash2 and dspark failed at load.
- The KV-format backend check refused in-tree TurboQuant on `dsv41_sparse`.
- The in-tree pool factory refused upstream's KV format names.

How the regression was found: an A/B of the old tree + old library, new tree + new library, and new tree + old library (the
ggml library was not involved), then `FT_TORCH_PROFILE` per-kernel GPU time; the server log said
`no tuning for gfx1030 for the qsa_attend kernel` all along.

## Follow-ups

- MTP: teach upstream's `Qwen4ExpMTPDraft` the llama.cpp `nextn` sidecar layout. Its forward is ours split in two
  (`fc_embedding` and `fc_hidden` are the column halves of `eh_proj`, `hyper_connection_mixer` is `nextn.hc_head_*`); the hard
  part is the quant config, which is keyed to the pack's tensor names. Then A/B it and port depth-by-batch, the draft-head
  shortlist and sampled drafts into the proposer interface, or keep ours.
- DFlash 2 on Flint through upstream's proposer needs upstream's window-free fix for speculative verify.
- `qsa_attend` has no gfx1030 tuning for the bf16 `int8_per_token_head` shape (`24x2x256x2051xdensexbfloat16`).
