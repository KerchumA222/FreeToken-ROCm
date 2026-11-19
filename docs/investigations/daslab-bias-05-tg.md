# DASLab Flash-Next: decode bias 0.5 TG

Tested on 2026-10-02 local time (2026-10-03 UTC) on the RX 6800 at
192.168.1.61. After 32,762 actual input tokens, bias 0.5 achieves 14.09 tok/s
with 128k KV capacity and 11.98 tok/s with 256k capacity. Quality was not tested.

## Configuration and protocol

The DASLab half-expert checkpoint, stable `/home/ajkerchum/ft-mtp` serving
checkout, and settings match the [previous comparison](daslab-unbiased-256k.md).
Checkpoint:

```text
/home/ajkerchum/models/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/IQ1_M/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf
```

Both fresh servers use `FT_ROUTE_BIAS=0.5`, `FT_ROUTE_BIAS_PREFILL=0`,
`turboquant_4bit_nc`, memory ratio 0.90, automatic GPU expert sizing, 2,048 host
expert slots, disk PLE, one running request, graph batch size 1, and
`FT_ADMIT_SPIN=0`. Expert remapping, integer accumulation, and QSA GEMM are off.
The 128k and 256k reservations leave 2,061 and 1,404 GPU expert slots respectively.

Each arm runs one excluded short warmup, three timed short requests, then three
requests with the identical 32k prompt. Generation is greedy, `max_tokens=300`,
and EOS is ignored. Forward timestamps verify a single request and consecutive
sequence lengths. TG counts 299 decode intervals, excluding prefill and the first
sampled forward. The API reports 299 completion tokens for these requests.

The prompt is repeated filler using the checkpoint's chat template, not source
code. Its SHA256 is
`b6d722d9612e96a125cea8381c6f8993b72f96903a6d0860871ddc850291232a`,
identical to the previous control. Short input is 64 tokens; long input is 32,762.
The first long request has zero prefix reuse. Repeats reuse 32,704 prompt tokens
and prefill the remaining 58, but decode still sees the entire 32k sequence.
These repeats characterize warmed TG, not repeated uncached prefill throughput.

Exact benchmark command:

```bash
PYTHONPATH=/home/ajkerchum/ft-mtp/python /home/ajkerchum/.venvs/ft/bin/python /tmp/daslab-bias05.lvuVUj/bench_bias05.py
```

The harness launches the exact server commands recorded in each arm's
`command.json`. Servers run sequentially, 128k then 256k, without another
FreeToken process present at launch.

## Results

| Measurement | 128k capacity, bias 0.5 | 256k capacity, bias 0.5 |
| --- | ---: | ---: |
| TG after 32,762 input tokens, trial 1 | 14.08 tok/s | 12.22 tok/s |
| TG after 32,762 input tokens, trial 2 | 14.03 tok/s | 11.87 tok/s |
| TG after 32,762 input tokens, trial 3 | 14.17 tok/s | 11.86 tok/s |
| Mean 32k TG | 14.09 tok/s | 11.98 tok/s |
| Short TG, mean of 3 | 17.71 tok/s | 15.55 tok/s |
| Short TG range | 16.71-19.27 | 12.67-18.17 |
| First long request, time to first sampled forward | 85.35 s | 91.44 s |
| Repeated long request, time to first sampled forward | 2.13-2.24 s | 2.16-2.21 s |

Time to first sampled forward includes prefill and sampling, not time to first
visible API text. Short results, especially at 256k, show substantial variability.

Compared with the previous same-prompt results:

| KV capacity | Bias 0, previous single trial | Bias 0.5, new mean of 3 | Bias 0.8, previous single trial |
| --- | ---: | ---: | ---: |
| 128k | 10.00 tok/s | 14.09 tok/s | 16.30 tok/s |
| 256k | 9.18 tok/s | 11.98 tok/s | Not measured |

Bias 0.5 is about 41% faster than the previous bias-0 measurement at 128k and
31% faster at 256k. At 128k it is about 14% slower than the prior bias-0.8 result.
Doubling reservation at bias 0.5 reduces measured mean 32k TG by about 15%.
Historical controls were not rerun or interleaved; they have only one long trial,
so these are exploratory comparisons, not confidence intervals or kernel-level
causal estimates. Natural greedy continuations may differ and change expert
accesses; this is not a teacher-forced benchmark.

No capability measurement or Claude Code review was run at bias 0.5. These numbers
do not establish whether pruning makes routing bias more harmful or whether 0.5
preserves quality better than 0.8. No production code changed and no commit was
made.

## Artifacts and cleanup

Local and remote artifacts: `/tmp/daslab-bias05.lvuVUj`. Arm directories `131072/`
and `262144/` contain `command.json`, `server.log`, `perf.json`, the exact prompt,
and `logits/timing.jsonl` (timestamps only, no captured logits).

Both arms completed successfully. The harness stopped its servers. A final
process check found no FreeToken process; ROCm SMI showed only 17,182,720 bytes
used of 17,163,091,968 VRAM bytes. The server remains stopped.
