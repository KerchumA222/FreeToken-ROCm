# Looped Qwen4-35B-A3B: design (2026-12-05)

Goal: serve the published loop adapter `sliderforthewin/Looped-Qwen4-35B-A3B` on our Qwen4-35B-A3B GGUF (arch `qwen4exp`,
`python/freetoken/models/qwen4_exp/`), with the number of core passes T picked per request from `reasoning_effort`
(default map: none/off/minimal/low/medium -> 1, high -> 2, xhigh/max -> 3). Design only; nothing here has been run.

Notation: T = passes of the core (T=1 is the stock model), T_max = `--loop-max-passes`, N = rows in a forward, `p` = pass
index (0 = the base pass), `lid` = decoder layer id 0..39.

## 0. What the adapter computes (reference: author's vLLM plugin)

| Piece | Where (author's code, `~/models/looped-qwen-src/loopedqwen-next/`) | Our side |
|---|---|---|
| Prelude 0..11 once, anchor = layer-11 output with its MLP combine applied | `modeling_looped_qwen4_exp.py:1031` | `forward_wide_pending`, model.py:173-182 |
| Core 12..27, pass 0 = unmodified base layers | `:1034-1046` | same layers, same caches |
| Pass p>=1: `h = entry_p(anchor, s_prev)`; `h = mixer_p[lid](h, s_prev)` before 15/19/23/27 (`mixer_source=core_exit`); every combine materialized | `:1052-1072` | `LoopAdapter.entry` loop_adapter.py:132, `.mixer` :150 |
| Extra passes are new layer objects sharing weights, cache keyed by prefix `loop_pass_{b,c}.layers.{lid}` (own GDN state, QSA KV + indexer keys) | `:863-866`, `:917` | virtual cache ids, section 1 |
| LoopCD on coda input (omega 0 -> identity) | `:1074-1092` | `LoopAdapter.loop_cd` :163 |
| Coda 28..39 once on the last pass's exit; T<=1 runs the original forward | `:985-986`, `:1094-1108` | unchanged code path at T=1 |

Gate folding depends on (T, p) (`rem_idx = T-1-p`), so T=2 and T=3 use different gate vectors with the same A/B
matrices (loop_adapter.py:111-128). PLE sits on zero-based layer 1 (HF `ple_layer_ids=[2]`), inside the prelude, so it
runs once per forward.

## 1. Virtual layers and cache allocation

### How caches are indexed today

| Cache | Sized by | Indexed by | Reference |
|---|---|---|---|
| QSA K/V (TurboQuant4) | `kv_layer_count` layer ids, dense slabs for the group's `layer_ids` only | `layer_map[layer_id]` | mha_pool.py:43-57, kvcache/__init__.py:281-294 |
| QSA index-key slab + pending ring | `num_index_layers` of the QSA group | `_idx_slot[layer_id]` = position in sorted group ids; slot 0 plans the forward's index writes | qsa_pool.py:128-147, qsa_sparse.py:137-139, :296-305 |
| KV cost per token | sum over the group's layers (+ index slab / ratio) | - | kvcache/base.py:21-43, qsa_pool.py:177-201 |
| GDN conv + recurrent state | `len(linear_group.layer_ids)` x slots | `pool.local_index(layer_id)` | linear_state_pool.py:74-86, :218-219; gdn.py:107, :118, :123, :292 |
| GDN slots (live, 2 ping-pong, locked snapshot, radix cache, padding) + MTP spec slots | `4*mr + max(4, ratio*mr) + 1` + `mr * draft_tokens` | `Req.table_idx` / slot id; every slot covers all GDN layers | linear_state_pool.py:386-397, :344-348 |
| Hybrid radix GDN snapshots | slots of the same pool | `copy_from(src, dst)` copies all layers | linear_state_pool.py:207-213, cache.py:265 |
| Verify scratch (stash + conv window) | `n_layers x max_bs x rows_per_req` | `li` | linear_state_pool.py:287-316, :369-383 |
| VRAM budget | KV reserve pages first, MoE expert slots take the rest; GDN pool + verify scratch are fixed cost | - | engine.py:1023-1043, cache_budget.py:55-95 |

The MTP draft block already uses this pattern: `with_draft_layer` adds layer id 40 (= `num_layers`) to the QSA group and
bumps `num_index_layers` and `num_draft_layers`, and every pool, the budget and the durable prefixes pick it up
(speculative/mtp.py:87-109, applied at engine/config.py:248-251, `kv_layer_count` models/config.py:443-445). inkling2
is a looped model already in tree: one KV id per visit, passed explicitly into the layer (inkling2/config.py:73-89,
:230, :273; inkling2/model.py:208-234; inkling2/attention.py:98-99).

### Proposal: cache-only virtual ids appended after the draft block

- `qwen4_exp/config.py`: `with_loop_layers(config, loop_cfg, max_passes)` returns a config whose QSA group gains the
  virtual QSA ids (and `num_index_layers += 4*(T_max-1)`), whose linear group gains the virtual GDN ids, and whose
  `num_kv_layers = num_layers + 16*(T_max-1)`, so `kv_layer_count` = 40 + 16*(T_max-1) + num_draft_layers. Apply it in
  `EngineConfig.model_config` right after `with_draft_layer` (engine/config.py:251).
- Id map, base `B = num_layers + num_draft_layers` (41 with MTP, 40 without):
  `cache_id(p, lid) = lid if p == 0 else B + (p-1)*16 + (lid-12)`. At T_max=3 with MTP: ids 41..72; QSA virtual ids
  44,48,52,56 (p=1) and 60,64,68,72 (p=2). Assert no id collides with the draft block (must run after `with_draft_layer`).
  The plan object (`LoopPlan`: core range, mixer set, T_max, B, `cache_id`, `moe_order(T)`) lives on `Qwen4ExpArgs`.
- Weight sharing: no new modules. `Qwen4ExpDecoderLayer.forward(..., cache_layer_id=None)` passes it to
  `GatedDeltaNet.forward(hidden, cache_layer_id=None)` (compute `li` once at gdn.py:292 and hand it to
  `_conv_prefill/_conv_decode/_conv_verify`, which recompute it today at :107/:118/:123) and to
  `Qwen4ExpAttention.forward(x, batch, cache_layer_id=None)` (attention.py:180-181 passes it instead of
  `self.layer_id`). The MoE keeps its base `layer_id`, so the extra passes share the expert cache slots and pools of
  layers 12..27. Default `None` keeps Qwen3.5/Flash-Next/GLM behaviour unchanged.
- Rejected: vLLM-style copies of the layer objects with shared tensors (the loader and quant post-processing replace
  tensors, so copies go stale; the MoE id must stay the base id anyway), and a hidden per-pass offset in the global
  context (state nobody sees at the call site; inkling2 passes `visit` explicitly).
- Everything keyed off the group configs follows for free: QSA `_idx_slot` (virtual slots are >= 1, so slot 0 still
  plans once per forward), `kv_cost`/`spec_kv_bytes_per_token`, `state_pool_bytes`, `LinearVerifyScratch`,
  `commit_verify`, `copy_from`, `reset`, `clear_slots`, HostStateSpill, the durable page/state buffers.

### Memory (Qwen4 on the 6800: `--max-running-requests 2`, 2 MTP drafts, 262k-token KV pool, default `linear_state_cache_ratio 2.0`)

Per QSA layer: 1.58 GiB / 10 = 0.158 GiB per 262k tokens. GDN per layer per slot assumes Qwen3.5-35B-A3B's shape (16 k
heads, 32 v heads, 128 dims, conv 4, fp32 SSM): 2.0 MiB recurrent + 48 KiB conv; check against the startup log's
"GDN snapshots spill to host RAM: n x M MiB" line before trusting the GDN rows.

| | today | T_max=2 | T_max=3 |
|---|---|---|---|
| QSA layers in the pool (incl. MTP block 40) | 11 | 15 | 19 |
| KV + index at 262k | 1.74 GiB | 2.37 GiB | 3.00 GiB |
| GDN layers in the state pool | 30 | 42 | 54 |
| GDN bytes per slot | 61 MiB | 86 MiB | 111 MiB |
| GDN pool, 17 slots (13 + 2x2 spec) | 1.02 GiB | 1.43 GiB | 1.84 GiB |
| Verify scratch (2 req x 3 rows) | 13 MB | 18 MB | 24 MB |
| **Extra VRAM vs today** | - | **~1.05 GiB** | **~2.1 GiB** |
| Host RAM for `FT_LINEAR_STATE_SPILL=8` | 0.48 GiB | 0.67 GiB | 0.86 GiB |

The extra VRAM comes out of the GPU expert slots (KV reserve is taken first, cache_budget.py:72-95): about 7.4 of
19.9 GiB of experts are on the GPU today (37%), ~6.4 GiB (32%) at T_max=2 and ~5.3 GiB (27%) at T_max=3. That slows
every request, T=1 included. Every page pays for every virtual layer whatever its request's T, because the pool is one
`[layer, slot]` slab. A separate loop pool with its own page table would avoid that but touches the radix cache and page
tables; leave it for later. Cheaper levers: T_max=2, a smaller `linear_state_cache_ratio`, a smaller KV reserve.

Prefill transients: anchor and `s_prev` are 2 x N x 16 KiB in bf16 (256 MiB at an 8192-token chunk), and the adapter's
fp32 temporaries are ~300 KiB per row (entry concat [N, 16384] fp32 and friends: ~2.4 GiB at N=8192). Call the adapter
on row slices of <= 1024 rows (it is row-wise) and run the `FT_PREFILL_FIT` probe (engine.py:892-895) at T_max so the
chunk cap counts the extra tensors.

## 2. The looped forward

`forward_wide_pending` (model.py:155-190) gets a step schedule built from `batch.loop_passes` (T_batch, below):

```
T_batch == 1 or no adapter  -> today's loop, unchanged (same kernels, same deferrals)
prelude 0..11               -> layer 11 does not defer; anchor = its output
core pass 0, 12..27         -> base cache ids; layer 27 does not defer; s[0]
for p in 1..T_batch-1:
    h = select_T(entry(T, p, anchor, s[p-1]))          # row-sliced in prefill
    for lid in 12..27:
        if lid in {15,19,23,27}: h = select_T(mixer(T, p, lid, h, s[p-1]))
        h, pending = layer[lid].forward(h, batch, pending, defer=..., cache_layer_id=cache_id(p, lid))
    s[p] = h                                            # layer 27 does not defer
coda_in = s[T_row-1] per row; loop_cd (identity at omega 0)
coda 28..39                 -> as today, last layer defers into mix_out
PLE n-gram commit / verify stash once, after the coda (model.py:183-189)
```

| Concern | Today | Looped |
|---|---|---|
| Deferred combine (`fuse_boundaries`, `pending`, MoE tail) | every boundary defers except into a PLE layer (model.py:176, hc.py:59-66) | a layer does not defer when the next step is a hook: end of prelude, end of each pass, and the layer before a mixer in passes >= 1 (14, 18, 22, 26). Elsewhere it defers as today, so pass 0 and the coda keep the fused boundaries. |
| PLE (layer 1) | prefetch before the layers, commit after (model.py:163-168, :183-189) | unchanged: prelude runs once, the commit stays the single writer after the coda |
| `features.wanted_layers` / `final_hidden` | spec feature drafts read layer outputs and the final residual (model.py:170, :181-182, :137-138) | v1 refuses `--loop-adapter` with a freetoken.spec drafter (`engine.spec`); `final_hidden` still gets the post-coda residual |
| MTP hidden | `batch.hidden_states = wide` after the coda (model.py:283) | unchanged |
| GDN verify (stash, replay, conv window) | `_verify` / fused verify per `li`, `commit_verify` replays all pool layers (gdn.py:294-322, linear_state_pool.py:259-316) | virtual layers are pool layers, so the stash and `commit` cover them with no change; the PLE handler is untouched (PLE runs once) |
| Hybrid-radix track snapshots | `_write_track_snapshot(pool, li, ...)` per GDN layer (gdn.py:348-349) | virtual layers write their rows into the same donated slot, so a T=3 snapshot carries every pass |
| Fresh state on prefill | `index_fill_` per `li` (gdn.py:339-340); `reset` zeroes all layers | covers virtual `li` |
| MoE prefill overlap order | `prefill_step` asserts `layer_order[step] == layer_id`; `next_prefill_layer` prefetches the next layer (offload_cache.py:1013-1031, layers/moe.py:437, :474) | the order depends on T: the engine sets `moe_offload_cache.layer_order = plan.moe_order(T)` (`0..27, (12..27) x (T-1), 28..39`) before each prefill forward, `None` at T=1. Layer 0 still appears once (offload_cache.py:198-202). |
| Decode GPU prefetch guess | `nxt = layer_id + 1` (gpu_prefetch.py:129) | wrong at the 27 -> 12 and 27 -> 28 seams; costs speed only ("a guess never changes which experts run"). Pass the next MoE layer explicitly later. |

The adapter is loaded by the model's `load_host_tables` hook (model.py:207, called at engine.py:775-777, before the
expert cache is sized), so its ~25 MB lands in the measured weights.

## 3. Per-request T

**Parsing.** Every route folds effort into `chat_template_kwargs["reasoning_effort"]` through `effort_toggle_kwargs`
(model_meta.py:93-119): OpenAI chat `reasoning_effort` (openai_api.py:73-76, validated :179-185), Anthropic
`output_config.effort` or `FREETOKEN_ANTHROPIC_DEFAULT_EFFORT` (anthropic_api.py:312-315), Responses `reasoning.effort`
(responses_api.py:256-258), or an explicit kwarg. Effort names: tokenizer/effort.py:20-30.

**Carrying it.** Add `loop_passes: int = 1` to `SamplingParams` (core.py:18-34). It already travels
`TokenizeMsg` -> `UserMsg` -> `PendingReq` -> `Req` (message/tokenizer.py:74-81, message/backend.py:73-77), so no
message changes. Resolve it once in `submit_generation` (generation.py:367-384) from the folded kwargs: disabled
thinking -> "off"; no effort -> the map's default (1); an OpenAI extension field `loop_passes` wins (for benches). The
scheduler clamps to `[1, T_max]` on admission (1 when no adapter is loaded). Nothing changes it afterwards, chunked
prefill included.

**Flags.** `--loop-adapter PATH` (dir or `ckpt_best.safetensors`), `--loop-max-passes N` (default: the adapter's
`max_trained_passes`, 3; it sizes VRAM), `--loop-effort-map "low=1,medium=1,high=2,xhigh=3"` (default from
`FREETOKEN_LOOP_EFFORT_MAP`, else the built-in map). All three are `EngineConfig` fields, so they enter the
durable-prefix fingerprint (durable_prefix.py:76-82). Name clash: `FREETOKEN_LOOP_STOP_TOKENS` (env.py:118) is the
repetition-loop stop, unrelated. Pi sends `high` today, so enabling the adapter moves Pi to T=2 unless the map says
otherwise.

**Mixed T in one batch.** Batches are all-prefill or all-decode (scheduler.py:1396-1399). Prefill: a batch holds one T
(the loop at prefill.py:336-366 stops adding at the first request with a different T); cost is at most one extra step when two
prompts of different T are queued together. Decode/verify (sorted by uid, decode.py:38; verify rows step-major,
scheduler.py:751): **v1 runs the batch at T_batch = max T with per-row selection.**

| | Batch max + per-row select (v1) | LoopDuet sub-batch gather/scatter |
|---|---|---|
| Work | lower-T rows ride through the extra passes; at bs 2 that is the bs1 -> bs2 step cost on 32 of 72 layer calls, ~6-7% of a (1,3) step (a bs2 step costs ~1.17x a bs1 step: 46 vs 78 combined tok/s, batched-decode-6800.md) | extra passes on the rows that need them only |
| Code | `batch.loop_rows` int32 per row; `torch.where` on entry/mixer outputs for each candidate T in `p+1..T_batch` and on the coda input. Adapter interface unchanged. | per-pass sub-batch metadata for QSA, FLA, out_loc, positions and the QSA plan; strided rows in a verify; graphs per T composition |
| Graphs | keyed (bs, T_batch); composition is data | keyed per composition (6 at bs 2 sorted, x verify depths) |

Later, without sub-batching: deactivate an inactive row's routes in the extra passes (route_skip's inactive-slot path),
which removes most of the expert reads it costs.

**A T=1 row in a T=3 batch.** It runs passes 1-2 and writes its own virtual caches: virtual K/V at its own token slots,
virtual GDN rows of its own live slot (finite, since `reset` zeroes every layer). Its output never reads them:
(1) its coda input is `s[0]` by row selection; (2) everything in a pass is row-local (GDN state per slot, QSA per
request block table, hyper-connection and MoE row-wise); (3) T never changes for a request, and a T=1 prefix is keyed
apart from T>1 prefixes (section 4), so no later request reads those rows. One cross-row effect stays: with
`FT_ROUTE_SKIP_WINDOW=1` a route-skip decision looks at the whole batch, as it does at bs 2 today.

## 4. Prefix caching

Today the hybrid radix tree is keyed by token ids (packed pairs under `radix_lookahead`, which only freetoken.spec
proposers enable: scheduler.py:101, spec/mtp/proposer.py:124). Durable prefixes get their own subtree by overwriting
`keys[0]` with a negative namespace (cache.py:847-859, durable_prefix.py:104, :204). Every hybrid insert and match goes
through `_keys` (cache.py:185, :534, :550, :566), and `fast_compare_key` needs one key dtype across the tree
(csrc/src/radix.cpp:23).

Proposal: one helper `_req_keys(req, n)` replaces those calls and adds a T tag for T>1:
`keys[0] = -(1 << 30) - (T << 20) - ids[0]`. It stays in int32 range, below every durable namespace (`-1..-#seeds`),
keeps `ids[0]` bound (`keys[1]` binds `ids[1]` under lookahead), and needs `ids[0] < 2^20` (assert; prompts start with
a template token). Effect: each T has its own subtree, its KV pages and GDN snapshots included; one LRU covers all.
Durable prefixes serve T=1 only: `match_req` skips the durable lookup when T>1 (cache.py:192), and seeds are saved
from T=1 requests only. Restoring a file whose layer count differs already fails safe on the shape check
(durable_prefix.py:233-238), and the fingerprint changes with the new `EngineConfig` fields anyway.

## 5. CUDA graphs

Today: `graph_map[bs]`, `verify_graphs[(b, k)]` for k allowed by `spec_depth_cap` (`FREETOKEN_SPEC_DEPTH_BY_BATCH`),
`chain_graphs[b]`, one shared graph pool and one shared output buffer (graph.py:219-228, :237-239, :264-293, :306-374;
scheduler.py:1493). Replay picks `graph_map[padded]` / `verify_graphs[(B, k)]` (graph.py:471-474, :481, :533-545).

| Change | Where |
|---|---|
| Graph set `Ts = {1} ∪ effort-map values` clamped to T_max; capture decode `(bs, T)` and verify `(b, k, T)` for T in Ts | graph.py:264-293, :334-372 |
| `GraphCaptureBuffer.loop_rows` int32 static rows; `copy_from` writes the batch's row T (T_batch when uniform); padded rows get 1 | graph.py:30-68 |
| `can_use_cuda_graph` / `can_replay_verify` / `replay` key on `batch.loop_passes` | graph.py:471-545 |
| Chain graphs (draft head only) stay per `b` | graph.py:380-423 |
| `Batch.loop_passes` and `Batch.loop_rows` set in `_prepare_batch` | scheduler.py:1305, core.py:267-327 |

Count on the 6800 (bs 1..2, MTP depths 1..2, `DEPTH_BY_BATCH=2,1`): today 2 decode + 3 verify + 2 chain = 7 graphs;
with Ts={1,2,3}: 6 + 9 + 2 = 17. A T graph has (40 + 16(T-1))/40 of the T=1 kernel count, so decode+verify graphs carry
~4.2x today's kernel nodes and take ~4.2x the capture time. Activations do not grow much: graphs share the pool, decode
rows are <= 6, and anchor/`s[p]` add N x 16 KiB each. The node count costs device memory per graph exec on ROCm that we
have not measured. Read it from the "Free GPU memory before/after capturing" lines (graph.py:257, :304) and keep it
inside the `(1 - memory_ratio)` headroom (cache_budget.py:55-61). A T_batch=1 graph is captured from today's code path,
so T=1 replays are unchanged.

## 6. MTP speculation

No head change: it reads the post-coda residual (model.py:283), keeps its own KV layer (id 40), and its chain graphs
do not depend on T. Verify at T>1 is a decode batch of (k+1)xB rows through the same looped forward; GDN virtual
layers stash and replay through the same scratch and commit (section 2), and virtual QSA rows of rejected drafts are
rolled back with the page tail like base rows (`rollback_tail`, cache.py:861). The head was trained on T=1 hidden states and
the adapter moves the residual by ~1.5%, so acceptance should hold; measure it per T. Optimal depth per T may differ
(a verify row costs 1.4x/1.8x more at T=2/3); `FREETOKEN_SPEC_DEPTH_BY_BATCH` stays T-blind in v1.

## 7. Correctness checks

| # | Check | Pass bar |
|---|---|---|
| C1 | T=1 bit-identity: same prompts, adapter loaded vs not, all requests T=1; logits from prefill, decode graph, MTP verify graph. Pin `--moe-cache-size` and `--num-pages` to equal values in both arms: route skip/bias (`FT_ROUTE_SKIP=0.1` live) depend on expert residency, which the loop pools change. | bitwise equal |
| C2 | Prefill invariance at T=2 and T=3: last-position (and all-position) logits of one prompt via one prefill, chunked prefill (chunk ends off the page / index-ratio grid), and prefill + token-by-token decode | same tolerance as today's T=1 chunked test |
| C3 | Verify == plain decode at T=2/3: greedy MTP on vs off, plus partial accepts | same tokens as today's MTP parity bar |
| C4 | GDN commit on partial accept: unit test on a pool with virtual ids; after a k-row verify with c accepted, each virtual layer's state equals c sequential decode steps | fp32 rounding |
| C5 | Mixed T: T=1 and T=3 requests decoding together each match their solo runs | as today's bs2 vs bs1 check |
| C6 | Prefix isolation: P at T=2 then P+suffix at T=2 hits (`ReqStats.cache_n` > 0, logits within C2 tolerance); P+suffix at T=1 and T=3 miss the T=2 branch | exact hit/miss |
| C7 | Graph == eager at T=1/2/3, bs 1/2, uniform and mixed | bitwise for the same batch |
| C8 | Quality sanity: NLL of a fixed set of Qwen4's own solved trajectories at T=1/2/3 (the cheap check in `project-looped-qwen4`) | T=2/3 not worse than T=1 beyond noise; a layout or cache bug shows as a large increase |
| C9 | Stream layout: our residual is stream-major (`hidden.repeat(1, hc_count)`, model.py:161), as the training code (`src/looped_qwen_next/model.py:506`) and the adapter's `unflatten(-1, (hc_count, hidden))` assume; our torch HC reference unflattens the same way (hc.py:199-206), and the GGUF loader concatenates hc tensors without a permutation (gguf.py:226-230). Not yet checked: that llama.cpp's converter did not permute streams consistently, which QA would never see. Fetch one HF tensor (e.g. `layers.0.attn_hyper_connection.hc_norm.weight`) by HTTP range from the safetensors shard and compare it with GGUF `blk.0.hc_attn_norm` - 1. | equal; else permute the adapter's per-stream vectors at load |

Tests live with the model's tests (extend `tests/models/qwen4_exp/test_skeleton.py` and `test_mtp.py`; ask before
adding files). C1/C3/C5/C8 need the GPU and the GGUF.

## 8. Work breakdown

| Task | Scope | Interface out | Acceptance |
|---|---|---|---|
| **(a) Eager looped engine** | `with_loop_layers` + `LoopPlan` (qwen4_exp/config.py, engine/config.py:251); `cache_layer_id` in gdn.py / attention.py / model.py; looped schedule in `forward_wide_pending`; adapter load hook; `SamplingParams.loop_passes`, `Batch.loop_passes/loop_rows`, prefill single-T rule, admission clamp; `_req_keys` T tag, durable gating; MoE prefill order; refuse `engine.spec` drafters and the CPU MoE lane with an adapter; `FT_PREFILL_FIT` at T_max. Graphs: `can_use_cuda_graph` returns False when T_batch > 1 (eager), T=1 graphs as today. | `--loop-adapter`, `--loop-max-passes`; T set through `SamplingParams` | C1, C2, C3 (eager verify), C4, C5, C6, C8, C9 |
| **(b) Graphs + MTP at T>1** | graph keys (bs, T) / (b, k, T), static `loop_rows`, capture set from the effort map, verify graphs per T; measure graph memory and capture time; per-T tok/s lone and bs 2 | none new | C7, C3 on graphs; graph memory fits the headroom; decode tok/s per T reported (lone and two concurrent) |
| **(c) Server, bench, docs** | effort -> T in `submit_generation`, `--loop-effort-map` / `FREETOKEN_LOOP_EFFORT_MAP`, OpenAI `loop_passes` extension, loop settings in the startup log and `/v1/models`; bench script (tok/s per T, mixed T, MTP acceptance per T, NLL); docs | public flags | `reasoning_effort` high/xhigh produce T=2/3 on OpenAI, Anthropic and Responses routes; bench numbers on the 6800 (live config changes need the user's OK) |

Risky parts: in (a), the shared GDN op change (every hybrid model goes through it; default `None` must change nothing),
the MoE prefill order under overlap, and the radix tag; in (b), graph memory and capture time on a 16 GB card; in (c),
the live Pi traffic moving to T=2 through `effort=high`.

Expected speed, before measuring: per-token work at T=2/T=3 is 56/40 and 72/40 layer calls, so lone decode roughly
47 and 37 tok/s e2e against 66 today, a bit lower again from the smaller GPU expert share. Prefill slows about as much,
since the extra passes re-run core-layer MoE.

## Open risks

1. **VRAM.** T_max=3 costs ~2.1 GiB at 262k (T_max=2 ~1.05 GiB), taken from GPU expert slots, so T=1 traffic slows too.
2. **Quality may not show.** The step-40 checkpoint's gates are small (entry ~1.5%, mixers ~0.1%) and its val gain is
   0.0075 nats. Hard-task A/B noise is larger than a 1 pp effect, and route skip 0.1 applies inside the extra passes too.
   Run C8 before building (b) and (c).
3. **Stream layout (C9)** is argued, not measured.
4. **GDN dims** in the memory table are assumed (Qwen3.5-35B-A3B shape).
5. **Graph memory and capture time** with ~4x the kernel nodes on ROCm: unmeasured.
6. **Prefill transients**: the adapter's fp32 temporaries need row slicing; chunk-fit must probe at T_max.
7. **Seams in MoE prefetch/order**: prefill overlap needs the per-T order; decode prefetch mispredicts at pass seams
   (speed only). The CPU MoE lane and disk-tier in-graph admission (graph_admit.py) assume one call per layer per step
   in places; v1 refuses the CPU lane, and disk-tier admission needs an audit before use with loops.
8. **Host RAM**: GDN spill snapshots grow 1.8x at T_max=3.
9. **Batch-max waste** grows with `max_running_req`; fine at 2, revisit (route deactivation or LoopDuet) above that.

## Status (2026-12-06)

Task (a) is implemented, plus the effort -> T map of (c) (`--loop-adapter`, `--loop-max-passes`, `--loop-effort-map` /
`FREETOKEN_LOOP_EFFORT_MAP`, the `loop_passes` extension field on chat and completions). Batches with T > 1 run eagerly;
T = 1 batches keep their graphs. Deviations: the disk tier is refused with an adapter as well as the CPU lane (risk 7),
every drafter except in-tree MTP is refused, and the adapter takes ~45 MB of fp32 on the GPU, not ~25 MB. A T = 1 row in
a looped decode batch crosses the hook layers without the deferred combine, so it is not bitwise equal to the same row in
a T = 1 batch.

Measured on the 6800 (UD-Q4_K_XL + MTP, 262k context, adapter `loop/ckpt_best`, T_max 3):

- VRAM: the auto split gives 2703 expert slots instead of 3746 (-1043, ~2.1 GiB, as estimated); KV + state 1.58 -> 2.73 GiB.
- Lone decode (live settings, skip 0.1, 600 tokens): T = 1 64 tok/s with graphs, 25 tok/s eager; T = 2 17-21 and T = 3
  15-16 tok/s eager. Eager launch overhead, not the extra passes, is most of the gap, so (b) is the speed work.
- Prefill (~1.8k-token prompts, GEMM pick off): 1000 / 740 / 590 tok/s at T = 1 / 2 / 3.
- C1: with `FREETOKEN_PREFILL_GEMM_PICK=0` (the pick times kernels per process, so numerics differ between any two
  starts), 169 forwards / 499 logit rows of three greedy T = 1 requests (prefill, eager decode, MTP verify graphs) are
  bitwise equal with and without the adapter.
- C4: the GDN virtual-id verify/commit test passes on the GPU.
- C6: P at T = 2, then P + suffix at T = 2 reuses 1600 tokens; the same request at T = 1 and T = 3 reuses none.
- C9: GGUF `blk.0.hc_attn_norm` - 1 equals HF `layers.0.attn_hyper_connection.hc_norm.weight` in all 8192 values with no
  stream permutation (permuted streams differ by up to 8.5).
- C2, C3, C5 are limited by a pre-existing noise floor: the same prompt sent twice to one server already gives logits
  up to 3.6 apart at T = 1 (2.4 / 2.8 at T = 2 / 3), so greedy text diverges between repeats. Within it: chunked vs one
  prefill of 4856 tokens differs by 3.8 / 2.0 / 2.5 at T = 1 / 2 / 3 (same argmax); prefill vs decode at the same
  position by 2.8 (T = 1) and 2.3 (T = 3); greedy text with MTP on vs off diverges after 12-67 chars at T = 1 and 66-296
  chars at T = 2 / 3; T = 1 + T = 3 pairs diverge from their solo runs after 24-462 chars (T = 1 pair: 138-186).
- C8: NLL of 35 Qwen4-written assistant texts (64.7k tokens): 1.3256 / 1.3305 / 1.3277 nats/token at T = 1 / 2 / 3;
  per text T = 2 is +0.0051 (se 0.0020) and T = 3 +0.0022 (se 0.0023). No layout or cache bug shows, and no gain either.

Task (b) is implemented: with an adapter, decode graphs are keyed (bs, T) and MTP verify graphs (requests, depth, T)
for T in {1} | effort-map values | {T_max} (`EngineConfig.loop_graph_passes`, {1, 2, 3} by default), under the same
depth cap; chain graphs stay per batch size. The T = 1 graphs keep their keys and capture as before (no `loop_rows`), so
nothing changes without an adapter. A T > 1 graph reads each row's count from a static `loop_rows` buffer that
`copy_from` fills (padding rows 1), so one graph serves uniform and mixed batches of its largest count. In-tree MTP
verifies now report timings and draft counts per request (`timings_per_token`). `benchmarks/loop_bench.py` measures
lone, pair and mixed tok/s and MTP acceptance per T over HTTP.

Measured on the 6800 (same model and adapter; live-like: skip 0.1, auto split 2703 slots, MTP depth 2 alone / 1 paired;
all but the C7 mixed runs before 65c291e6, which changes only KV positions nothing wrote):

- Graph memory and capture time: T = 1 graphs only (the unified build): 0.33 GiB, 4 s; T = 1/2/3: 0.44 GiB, 8.2 s
  (3 + 6 verify graphs and the chain graphs), leaving 2.15 GiB free. Plain decode (SPEC=0, pinned 4097 pages): 6 decode
  graphs take 0.34 GiB in 6.7 s (T = 1 only, no adapter, in the (a) run: 0.30 GiB). Nothing needed trimming.
- Decode tok/s (`loop_bench.py`, 256 tokens, 2 runs, server time from the first to the last committed token: decode
  forwards and scheduling, no prefill or HTTP; pair and mixed are the sum of both requests):

  | | T = 1 | T = 2 | T = 3 | mixed 1 + 3 |
  |---|---|---|---|---|
  | lone, graphs | 72.0 | 49.0 | 33.6 | |
  | lone, eager T > 1 (before) | 71.8 | 19.7 | 15.5 | |
  | pair, graphs | 95.6 | 64.8 | 45.6 | 45.7 |
  | pair, eager T > 1 (before) | 95.3 | 30.8 | 24.7 | 24.7 |

  MTP acceptance is unchanged by graphs: 65 / 66 / 67 % lone (depth 2) and 91 / 87 / 90 % paired (depth 1) at
  T = 1 / 2 / 3, 92 % mixed. A mixed pair runs at the T = 3 rate for both requests (batch max).
- C1 (new code, adapter vs none, T = 1, GEMM pick off, pinned cache and pages): 170 forwards / 500 logit rows bitwise
  equal, 165 of them from verify graphs.
- C7 (logits probe, GEMM pick off, 40 tokens): uniform lone and pair batches at T = 1 / 2 / 3 are bitwise equal graph vs
  eager, in one process (graph runner toggled per segment) and across processes, through decode graphs and MTP verify
  graphs. Mixed pairs needed a fix: a row past its own pass count runs the spare passes on virtual-layer KV its prefill
  never wrote, and the turboquant KV buffers were `torch.empty`, so those reads saw recycled fp16 bits that differ
  between processes. With the buffers zeroed (65c291e6), a fresh eager server and a fresh graph server given the same
  requests agree bitwise on all 4 mixed plain-decode pairs (1+3, 3+1, 3+2, 2+3; 312 rows) and on 2 of 3 MTP pairs; the
  MTP 3+2 pair still differs in its T = 3 verify rows (up to 0.78, same argmax and text), cause not found. Within one
  process the higher-T row of a mixed pair still depends on history: two eager repeats differ by exactly the values an
  eager and a graph repeat do (up to 1.2), and the eager2 vs graph2 runs are equal. The lower-T row's spare passes
  read the stale virtual GDN/KV state its slot kept from earlier requests (a prefill zeroes only the layers it runs),
  and some cross-row path, probably expert residency, carries that into the other row. 0b0936f3 now zeroes the
  live slot's GDN state of the spare passes at prefill. Two history terms remain (GPT review): MTP snapshot slots
  keep virtual-layer state from earlier verifies and a rollback copies it back, and a reused page keeps an earlier
  request's virtual QSA K/V. Both only feed passes whose output is dropped, so they move the other row by batch-
  composition noise (the class every batched forward has), not by a wrong value; left as is.
- Final validation (orchestrator, ea2a788e, same probe setup): across processes the MTP mixed pairs 1+3, 3+2 and 2+3
  are now all bitwise equal graph vs eager (248/248 rows; 3+2 failed before 0b0936f3), and plain 3+2, 3+1, 2+3 too.
  Plain 1+3 differed in 8 of 78 rows (up to 2.4, same text) in one run; three fresh servers on it (eager, eager,
  graph) split into two classes, the graph server bitwise equal to one eager server and both differing from the
  other eager server by the same values, so this is per-process nondeterminism of the mixed forward, not graphs.
  Within one process mixed pairs still vary run to run (remaining history terms above). loop_bench repeat: lone
  72.0 / 48.9 / 33.6 tok/s, pair 95.4 / 65.0 / 45.6, mixed 1+3 46.0; MTP accept 65 / 66 / 67 % lone.
- C3 on graphs: greedy MTP on vs off (40 tokens) gives the same text in 15 of 28 requests across T = 1 / 2 / 3; the
  others diverge after 12-96 chars, identically for eager and graph runs, so this is the noise floor of (a), not graphs.
- Graph safety: the adapter and `_per_row` are pure tensor ops with Python-int indexing (no host sync, no
  shape-dependent allocation); decode and verify batches have at most 6 rows, so `_row_chunks` never splits them.
