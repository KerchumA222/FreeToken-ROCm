# DASLab pruned Flash-Next evaluation

Evaluation started on 2026-10-02 UTC, on `192.168.1.61`.

## Checkpoints

Candidate: [ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF),
revision `5348543e0147355ac9cbcb031184a3546350988e`.
Both `IQ1_M/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-0000N-of-00002.gguf` shards
were downloaded to `/home/ajkerchum/models/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF`.
Their verified sizes are 29,608,446,496 and 28,800,138,432 bytes. No vision projector
was downloaded; this is a text-only evaluation.

Reference: the existing three-shard checkpoint at
`/home/ajkerchum/models/Qwen3.8-Flash-Next-UD-IQ3_XXS/UD-IQ3_XXS/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00003.gguf`.

| GGUF metadata | Existing IQ3 | DASLab pruned |
| --- | ---: | ---: |
| Expert count per layer | 512 | 256 |
| Experts selected per token | 10 | 10 |
| Layers | 48 | 48 |
| Vocabulary entries | 248,320 | 248,320 |
| All shard bytes | 81,961,823,936 | 58,408,584,928 |

All `tokenizer.*` metadata matches exactly. The SHA-256 of the JSON-encoded vocabulary
is `8bfe390ebcafdb6eedaf2ab4ff4a5aab8073130146af100cd1370eea0c92b53c` for both.

The candidate is mixed precision despite its `IQ1_M` directory name. Its actual tensor
types include BF16, F16, F32, IQ2_S, IQ3_S, IQ3_XXS, IQ4_NL, IQ4_XS, Q2_0,
Q4_K, Q5_K, Q6_K, and Q8_0. The model card describes retained weights averaging
about 3.5 bits. The nominal filename includes the compression from pruning.
Our comparison measures pruning and different quantization together; the existing
IQ3 checkpoint is not a matched-precision or BF16 reference.

## Hardware and software

- AMD Radeon RX 6800, approximately 16 GiB VRAM, gfx1030.
- AMD Ryzen 9 3900X; the OS reports 20 logical CPUs.
- 38.16 GiB usable system RAM; Linux `7.0.0-34-generic`.
- PyTorch `2.11.0+rocm7.1`, HIP `7.1.52802`.
- Unmodified serving code at `/home/ajkerchum/ft-mtp/python`.
- Python `/home/ajkerchum/.venvs/ft/bin/python`.

No production code was changed for this evaluation. The unfinished integer MoE
accumulation prototype in the test checkout was not used.

Serving-source SHA-256 checksums:

```text
moe/fused_q4_0.py             4ee869f0d65d61f9cc821380c06fbf54f2b013b1f890d85b55c8aedb96ac1af6
kernel/triton/moe_prefill.py  fff6fe29aa323c39e4a394b94d1567770d62280a2503ff88d3c8b827f623de06
models/qwen4_exp/gguf.py      f47cef3d14a20a78fc475ae0f4757df0522330fff860307dd0bed91507c1fa0b
```

## Admission-path caveat

The initial default-ROCm spin-admission baseline crashed before completing its first
request while the download was active. After the download finished, an IQ3 rerun
completed all checks. The pruned checkpoint subsequently hit the same failure during
its third request with no download active:

```text
TimeoutError: disk-tier admission kernel waited over 5.0 s for the host poller
RuntimeError: disk-tier expert admission failed inside a graph replay
```

This is not established as a checkpoint-quality failure or as download contention.
The comparison was restarted with the existing `FT_ADMIT_SPIN=0` graph-host-node
fallback for both arms. Results with that fallback are not directly comparable to
earlier default-spin TG numbers. No timeout guard was weakened.

## Quality protocol

Reuse `/tmp/qeval.py`, the previous pruning/routing-bias harness: six raw greedy
continuations, 20 simple QA prompts, and eight tool-call checks (four prompts at
temperature 0 and 0.6). QA uses `reasoning_effort=low`, temperature 0, and a
1,500-token cap. QA scoring is the original lenient substring test on final content;
tool scoring checks function names and argument substrings. Tools are not executed.
This is a sanity check, not SWE-bench, LiveCodeBench, or an actual repository review.

Quality and KL use FP16 KV, a 16,384-token allocation, routing bias 0, no expert
remapping, no integer accumulation, and no QSA GEMM path. Both use expert offload,
automatic GPU cache sizing, 2,048 host expert slots, disk PLE, and one active request.

## KL protocol

Four 300-token candidate trajectories were sampled at temperature 0.6, top-p 0.95,
top-k 20, with EOS ignored. Prompts cover hash tables, TCP, a lighthouse story, and
the 2008 financial crisis; these are the earlier harness's prompts, not a coding
benchmark. Both arms are evaluated from fresh servers on the same saved trajectories.

The evaluation-only callback replaces the sampled next token with the saved token
ID after the forward. It captures the entire 248,320-entry FP32 logits vector,
without changing logits. Both arms therefore prefill the same prompt and decode
the same token IDs. All 1,200 positions can be compared without text re-tokenization
or top-256 truncation. KL is computed with FP64 log-softmax and summation, in nats;
both directions and top-1 agreement are recorded.

Each step checks its current GPU input IDs against the expected saved prefix, plus
the committed CPU history. Overlap scheduling leaves CPU history one token behind
the GPU, so checking only the complete CPU prefix is invalid. The first smoke test
correctly failed that overly strict host check; the corrected GPU/host checks
passed a 64-position real-model smoke test, in addition to CPU sanity checks
covering token replacement, unchanged logits, and rejection of incorrect inputs.

An independent fresh-server IQ3 repeat measures run-to-run KL on the same
1,200 prefixes. This comparison is conditional on candidate-generated prefixes;
it is not a perplexity measurement on an external reference corpus.

An earlier separate-prefill scorer was stopped after 95 requests (its partial
artifacts remain in `/tmp/daslab-coder-pruned-score-a`). Those results are not used
for the main cross-model KL comparison because the teacher-forced method gives
matching forward paths and broader coverage with fewer expensive disk-tier prefills.

## Results

| Sanity check | Existing IQ3 | DASLab pruned |
| --- | ---: | ---: |
| Simple QA | 20/20 | 20/20 |
| Tool-call formatting/arguments | 8/8 | 8/8 |

The default-spin IQ3 run also passed 20/20 QA and 8/8 tool checks. Both models
completed all six raw greedy continuations in the fallback runs; these have no
automated correctness score. Equal sanity-check scores do not establish equal
coding quality.

At these 16k quality settings, automatic GPU cache sizing yielded 3,318 of 24,576
expert slots for IQ3 (13.5%), and 2,949 of 12,288 for the candidate (24.0%). Both
used 2,048 host slots. Fewer physical GPU slots are needed to cover a larger share
of the candidate's smaller expert set.

Full-vocabulary shared-prefix results, across all 1,200 positions:

| Distribution comparison | Mean KL, nats | Median | p95 | Maximum |
| --- | ---: | ---: | ---: | ---: |
| IQ3 -> pruned | 0.461749 | 0.178253 | 1.916387 | 6.143165 |
| Pruned -> IQ3 | 0.473100 | 0.179831 | 1.864806 | 7.205604 |
| IQ3 run 1 -> fresh IQ3 run 2 | 0 | 0 | 0 | 0 |

Top-1 agreement is 73.0833%. This is agreement between conditional token
distributions, not the percentage of correct answers or retained coding ability.
Mean IQ3 -> pruned KL by prompt is 0.182510 (hash tables), 0.779837 (TCP),
0.362894 (story), and 0.521756 (financial crisis). Four candidate-sampled
trajectories are too small and too narrow to establish general quality retention.
These full-vocabulary values are not directly interchangeable with the earlier
top-256/floored KL approximation used in pruning experiments.

The fresh-server repeat control also has 100% top-1 agreement. Every paired logit
vector was finite. The cross-model distribution shift is measurable in this
short-prefix protocol, rather than being explained by the repeat-run noise seen
in earlier large-prefill probes. This does not establish long-prefill determinism.

Performance with 128k requested KV capacity, TurboQuant, and bias 0.8:

| Metric | Existing IQ3 | DASLab pruned | Interpretation |
| --- | ---: | ---: | --- |
| Warmed short-prompt TG, mean of 3 trials | 17.05 tok/s | 20.10 tok/s | +17.9%, exploratory |
| Short-prompt TG trial range | 14.99-19.60 | 18.28-21.13 | Noticeable run-to-run variation |
| TG after 32,762 input tokens, 1 trial | 16.170 tok/s | 16.184 tok/s | Effectively unchanged |
| 32,762-token time to first sampled forward, 1 trial | 95.68 s | 86.02 s | 10.1% lower, exploratory |
| GPU expert slots | 2,745 / 24,576 | 2,448 / 12,288 | 11.2% vs 19.9% coverage |

All five requests in each performance arm produced 300 captured sampled-forward
timestamps, spanning 299 timed decode steps. API usage reported 299 completion
tokens. The short prompt had 64 input tokens; the warmup is excluded from its mean.
Both requested a 131,072-token reservation. Automatic cache budgeting resolved
131,136 allocated tokens for IQ3 and 131,072 for the candidate; both logged
1.63 GiB of KV memory. The extra unused 64-token page is not a different input length.

The checkpoint is 28.7% smaller overall, rather than 50% smaller: the large PLE
shard remains. Expert counts halve, but selected experts per token remain 10.
The measured benefit is smaller storage, increased expert-cache coverage, a
short-context TG improvement, and a possible prefill improvement. There is no
measured 32k TG improvement. Different retained-weight formats and the unchanged
active-expert count make a twofold decode-speed expectation inappropriate.

The equal QA/tool scores are encouraging but do not establish coding-quality
parity, especially given the measured distribution shift. No coding-suite,
repository-review, or filled-128k-context quality test was run. Results cannot
isolate the effect of pruning from the changed quantization.

The serving source checksums were unchanged at the end. All evaluation servers
were stopped; a final GPU check showed 17,135,828,992 of 17,163,091,968 bytes free.
No commit or production-code change was made.

## Artifacts and commands

Evaluation helpers reside on the test host and locally in `/tmp`:
`download_daslab_coder.py`, `inspect_daslab_coder.py`, `daslab_capture_cli.py`,
`eval_daslab_coder.py`, `compare_daslab_coder.py`, and `run_daslab_followups.py`.
The teacher-forced runs use `eval_daslab_teacher.py` and `run_daslab_scored.py`.
The original quality harness remains unchanged.

The serving command and relevant environment are recorded in each run's
`command.json`; server output is in `server.log`. Quality runs also retain full
request/response pairs in `requests.jsonl`, rather than only truncated answers.

```bash
PYTHONPATH=/home/ajkerchum/ft-mtp/python \
  /home/ajkerchum/.venvs/ft/bin/python /tmp/eval_daslab_coder.py baseline quality --tag c
PYTHONPATH=/home/ajkerchum/ft-mtp/python \
  /home/ajkerchum/.venvs/ft/bin/python /tmp/eval_daslab_coder.py pruned quality --tag b
```

Artifact directories: `/tmp/daslab-coder-baseline-quality-c` and
`/tmp/daslab-coder-pruned-quality-b`. Failed runs are retained separately as
`baseline-quality-a` and `pruned-quality-a`, with the same directory prefix.

```bash
PYTHONPATH=/home/ajkerchum/ft-mtp/python \
  /home/ajkerchum/.venvs/ft/bin/python /tmp/run_daslab_scored.py
```

This runs the candidate and IQ3 teacher-forced arms, a fresh IQ3 repeat, the two
full-vocabulary KL comparisons, then both performance arms. Trajectories are in
`/tmp/daslab-coder-pruned-generate-a/trajectories.json`. Teacher-forced artifacts are
`/tmp/daslab-coder-pruned-teacher-a`, `/tmp/daslab-coder-baseline-teacher-a`, and
`/tmp/daslab-coder-baseline-teacher-control`; each contains the exact forced-token
file, logits, paired-position metadata, full responses, and server log.

Performance uses the same offload/PLE/admission configuration, but 131,072 tokens
of KV capacity, `turboquant_4bit_nc`, and routing bias 0.8. Timing-only capture
replaces full-logit dumping for these arms. One 300-token warmup and three
300-token short-prompt trials are followed by one fresh approximately 32k-token
repeated-sentence prompt with 300 generated tokens. EOS is ignored and sampling
is greedy. Decode timing spans the first through last sampled forward; TG is the
number of intervening decode tokens divided by that interval. The long-prompt
first-forward time is reported separately; it includes request/tokenization
overhead and is not pure kernel execution time. Long-context prefill has only one
measured trial per arm, so it is exploratory, not a statistically established gain.

Completed performance artifacts: `/tmp/daslab-coder-baseline-perf-a` and
`/tmp/daslab-coder-pruned-perf-a`. KL outputs: `/tmp/daslab-coder-kl.json` and
`/tmp/daslab-coder-control-kl.json`. The saved trajectory SHA-256 is
`62582718ff36c39a53ef0933bd74c16b8279537615e9654f9080ffd0dc047af4`.

Small results, server logs, input trajectories, and the evaluation helper sources
were copied locally to `/tmp/daslab-coder-results.UwTbtK`. Full-vocabulary tensor
dumps remain on the GPU host in the teacher/generation artifact directories.
Helpers refuse to overwrite existing run directories; choose new tags for reruns.
