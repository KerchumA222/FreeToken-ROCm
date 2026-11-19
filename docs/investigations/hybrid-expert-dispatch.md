# Avalon-inspired hybrid expert dispatch investigation

## Finding

No production A/B was run. The requested Qwen3.8-Flash-Next Coder GGUF cannot
use FreeToken's current CPU/hybrid executor, so a hybrid result cannot be
compared with offload on the same checkpoint. The file's `IQ1_M` name describes
the model quantization, not its routed expert tensors. The 48 routed layers use
seven `(gate/up, down)` GGML type pairs:

| Gate/up | Down | GGML ids |
|---|---|---:|
| IQ3_XXS | IQ4_NL | (18, 20) |
| IQ3_XXS | Q2_0 | (18, 42) |
| IQ3_S | IQ4_NL | (21, 20) |
| IQ3_S | Q2_0 | (21, 42) |
| IQ2_S | IQ4_NL | (22, 20) |
| IQ2_S | Q2_0 | (22, 42) |
| IQ4_XS | IQ4_NL | (23, 20) |

The per-layer types were read from the checkpoint with FreeToken's canonical
GGUF parser on the RX 6800. Type 42 is FreeToken's custom Q2_0 layout (64 values
per 18-byte block). The model loader can retain these types for GPU expert
dispatch, but `CpuMoeExecutor` only accepts the generic CPU formats BF16,
NVFP4, MXFP4, DS-FP4, and GGUF Q4_0/Q4_0 or Q4_K/Q5_1. Its GGUF executor takes
one supported type pair and rejects the target pairs before dispatch. The
existing bounded host-slot machinery solves residency; it does not add CPU
decoders for packed quant types.

Full checkpoint support still requires four gate/up dot formats and two down
dot formats, including custom Q2_0, with correct per-layer selection through
the bounded host-slot remap. A later feasibility follow-up tested the
IQ3_XXS/IQ4_NL pair, which covers only 10 of 48 layers; it does not enable the
production comparison or full checkpoint support. Results are recorded below.

## Dispatch comparison

FreeToken's current hybrid path splits each layer's routed experts by GPU-cache
residency and a fixed `--moe-hybrid-max-fetch` cap, or by the configured
bandwidth-derived fetch fraction. GPU hits and fetched misses use the GPU GEMM;
overflow misses use CPU GEMV. The `recency` policy ranks which misses cross the
cap, while `frequency` uses a per-layer warmup histogram and frozen frequency
ranking. These policies choose *which* experts go to the GPU; they do not
predict the layer's CPU/GPU completion time. `decode_miss_stats()` exposes
active, missing, fetched, and CPU-routed counts, including aggregate rates.

For an unbounded resident host bank, FreeToken submits CPU work before the GPU
copy and GEMM. For a bounded disk-backed host pool, it queues GPU copies before
the CPU admission callback because that callback may evict a source slot. CPU
GEMV then overlaps the later GPU expert GEMM. Thus the bounded path does not
overlap slot admission with GPU copies. On ROCm, the CPU task uses the
`cudaLaunchHostFunc` submit/sync handshake; HIP stream memops are disabled for
graph replay by the existing safety policy documented in
`cpu-moe-rocm-graph-replay.md`.

At pinned Avalon revision
`1367e118c73d24e103c8418a2d319f254dac1fa1`,
`ggml/src/ggml-cuda/moe-cache.cu` has a more direct makespan dispatcher for
hosted MoE layers with at least two tokens. It estimates CPU time from the
number of distinct experts, CPU rows, and tensors copied concurrently; models
the arrival of copied experts over PCIe; and models GPU work before and after
the moved experts arrive. It predicts the full CPU-only window, tries every
single expert and pair, then adds experts while each addition shortens the
predicted window. Its CPU model scale is calibrated once after 500 warmup
layers using 2,000 timed layers. The source comments say its other model terms
were fitted on a different machine and workload. It is therefore a useful
design reference, not evidence that those constants transfer to the RX 6800.

The Avalon policy is materially different from FreeToken's miss cap: it can
promote particular CPU-routed experts to GPU based on estimated critical-path
reduction, including repeated rows served by one expert. A timing model would
only be justified here after collecting matched RX 6800 measurements for the
target format. Since the target format is unsupported, no adaptive model was
implemented or tuned.

## Measurements and limits

No offload/hybrid serving samples, output hashes, quality probe, overlap timing,
or target miss/reuse counts were collected. The required end-to-end A/B cannot
be formed without all six CPU dot paths and the correct per-layer selection.
The isolated pair timing below is a microbenchmark only; no serving speedup,
full-model quality parity, or CPU/GPU overlap fraction is claimed. Plain decode
was not measured separately.

## IQ3_XXS / IQ4_NL CPU prototype (corrected)

The initial native result was invalid for two independent wrapper bugs. Both are
fixed in the standalone probe; no production executor code was changed.

### Diagnosis

The wrapper linked Avalon ggml's pinned CPU archives at revision
`3cf03257f219afbe7334045ff7c6a06ac68c627d`. The declarations in
`ggml-cpu/quants.h` matched the calls: `n` is the vector length, `bs` is the
output stride, `bx`/`by` are packed row strides, and `nrc=1` requests one dot.
The host archive exports both the CPU entry points and `_generic` variants;
the first-block tests showed matching dispatched and generic results. Its
CMake cache had `GGML_NATIVE=ON`, `GGML_CPU_ALL_VARIANTS=OFF`, AVX/AVX2/FMA
options off, and OpenMP off. This standalone binary therefore exercised the
host archive's compiled CPU path, not FreeToken's runtime backend selection.
The exported `ggml_cpu_init()` symbol is internal to ggml and initializes the
fp16 conversion table; it is called once by the wrapper because normal ggml
graph setup is bypassed.
The per-row dimensions and bytes are:

- IQ3_XXS gate/up: 2,560 values, 10 x 256-value blocks, 98 bytes per weight
  block and 980 bytes per row.
- IQ4_NL down: 640 values, 20 x 32-value blocks, 18 bytes per weight block
  and 360 bytes per row.
- Input quantization: Q8_K for the 2,560-wide input (10 x 292-byte blocks),
  then Q8_0 for the 640-wide SwiGLU result (20 x 34-byte blocks).

The first broken operation was scale conversion in the IQ3 dot. The standalone
program called ggml's vec-dot functions without `ggml_cpu_init()`, which
initializes the fp16-to-fp32 lookup table used by the CPU quantized kernels.
The resulting block dots were exactly zero despite nonzero Q8_K scales. The
wrapper now initializes ggml CPU tables and the IQ3_XXS quantization state once
before calling the native functions.

The second bug was in Python's packed gate/up split. The packed buffer is a
2-D NumPy array with 1,280 rows, but the wrapper sliced it using
`INTER * GU_ROW_BYTES` as a row index. That selected all rows for gate and an
empty/out-of-bounds pointer for up. The native caller now splits at row `INTER`
and asserts shape `(2 * INTER, GU_ROW_BYTES)` before dispatch.

A real first IQ3 block was then checked both ways. Avalon dispatch and generic
dots returned `-0.072827183`; dequantizing the same IQ3 block and dotting its
values against the reconstructed Q8_K activation in FP32 returned
`-0.07282719` (absolute difference `7.45e-9`). A full gate row matched between
generic and dispatched dots as well. This isolates the prior near-100% RMS
failure to wrapper initialization and pointer arithmetic, not incompatible
quantization scales or native dot semantics.

### Correctness validation

The checked checkpoint is
`Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/IQ1_M`, layer 0, type pair `(18, 20)`.
Its gate/up and down expert shapes are `[640, 2560]` and `[2560, 640]`.
The tested expert IDs were 17, 42, 129, and 250, manually selected rather
than taken from a route trace. Batch 4 routes one row to each distinct expert.
All tests use top-k 1 and finite activations.

| Check | CPU native vs dequantized FP32 | CPU native vs packed GPU |
|---|---:|---:|
| Zero input, expert 129 | exact zero output | exact zero output |
| Ramp from -3 to 3, expert 17 | 0.9999% relative RMS | 0.8424% relative RMS |
| Impulses 8, -4, 0.25, expert 42 | 0.8108% relative RMS | 0.6626% relative RMS |
| Seeded normal, expert 17, 1 row | 1.1255% relative RMS | 1.3610% relative RMS |
| Seeded normal, experts 17/42/129/250, 4 rows | 1.2924% relative RMS | 1.5985% relative RMS |

The GPU comparison uses BF16 input, packed GGUF weights, and FreeToken's
`fused_experts_gguf` kernel. The CPU comparison uses FP32 input quantized to
Q8_K/Q8_0. The dequantized CPU reference uses FP32 input. These numbers are
consistent with activation quantization and BF16 input precision for these
blocks and activation ranges; they are observed tolerances for this probe, not
a model-quality or full-checkpoint guarantee.

For expert 17 and one seeded row, stage relative RMS errors were 0.689% for
gate, 0.682% for up, and 0.779% for down. The native SwiGLU stage agreed with
the FP32 SiLU-and-multiply calculation within `1.5e-9` RMS. The probe asserts
less than 2% error for edge inputs and individual linear stages, less than
2.5% for full CPU-vs-dense outputs, and less than 3% CPU-vs-GPU output error.
All assertions passed on the RX6800 run.

### RX6800 timing

Host: RX 6800 (`gfx1030`), Ryzen 9 3900X guest exposing 20 CPUs, Python 3.12
in `~/.venvs/ft714`. CPU parallelism is a Python thread pool invoking one
single-threaded native expert call per row. Warm measurements use 20 warmups
and 100 timed samples; table values are median / p90 microseconds. CPU times
include Q8 activation quantization, both projections, SwiGLU, and the Python
thread-pool scheduling for multiworker rows. GPU times include pinned H2D
copies of the selected packed experts and the input, packed expert compute, and
synchronization. Samples are warm steady-state; no CPU/GPU overlap was run.

| Rows / distinct experts | CPU workers | CPU native (us) | GPU copy + expert (us) |
|---|---:|---:|---:|
| 1 / 1 | 1 | 456 / 471 | 219 / 235 |
| 1 / 1 | 4 | 509 / 521 | same GPU sample |
| 1 / 1 | 8 | 726 / 770 | same GPU sample |
| 4 / 4 | 1 | 1,815 / 1,876 | 487 / 505 |
| 4 / 4 | 4 | 855 / 943 | same GPU sample |
| 4 / 4 | 8 | 905 / 972 | same GPU sample |

CPU is 2.1x slower for one row with one worker. Four workers reduce the
four-row CPU time by about 2.1x versus serial CPU, but remain 1.75x slower than
the matched GPU copy-plus-compute sample. Eight workers did not improve on four
workers. This single pair is not a useful latency candidate for the RX6800
under these conditions. No overlap benefit or request-level speedup is claimed.

The first batch-1 packed GPU call took 1.661 seconds, excluding PyTorch device
initialization and including lazy kernel setup/first invocation. The first
batch-4 invocation took 13.7 ms with the extension already initialized. These
first-use values are separated from the warm table. Before this GPU run,
`amd-smi process` showed only the pre-existing PID 637685 with zero VRAM and
`amd-smi metric` showed 0% activity; after the run `amd-smi process` reported
no running processes and activity remained 0%. The unrelated process was left
untouched.

### Scope and next integration path

The prototype reuses the host's pinned Avalon/ggml CPU library; no upstream
source was copied, so there is no imported source license notice to carry. Its
`ggml_cpu_init()` dependency is an internal ggml symbol and the `.a` archives
are not a production FreeToken dependency. Production use would require a
supported build/link strategy, explicit initialization ownership, and a
thread-safe executor API. That integration is not justified by these timings.

This only covers the `(IQ3_XXS, IQ4_NL)` pair, which occurs on 10 of the 48
routed layers in the inspected checkpoint. The other six observed pairs,
including FreeToken custom GGML type 42 Q2_0 (64 values per 18-byte block),
remain unsupported by this CPU prototype. No full checkpoint hybrid support,
quality parity, route-level performance, CPU/GPU overlap, or serving A/B is
claimed. A production hybrid path still needs all per-layer format pairs,
proper bounded-host-slot remapping, graph-replay validation, and a matched
end-to-end comparison.

## Is hybrid dispatch worth it while decode is compute-bound? (analytic bound)

Decode on this setup is not bus-bound: PCIe expert copies are 0.8 ms of about 24 ms per
plain token, and 94% of four-row route entries already hit the GPU cache at bias 0.8
([verify-expert-overlap.md](verify-expert-overlap.md)). Hybrid dispatch therefore cannot
save copies; it could only move compute onto the CPU in parallel with the GPU. Bound,
using only measurements already in this repo:

- GPU: one four-row layer-call (40 routes, about 23 distinct experts) costs about 249 us,
  so about 6 us per route (assuming cost linear in routes, which overstates the saving).
- CPU: 456 us per route on one worker; 855 us for four routes on four workers
  (214 us per route); eight workers did not improve on four. Perfect scaling over 12
  physical cores would be about 38 us per route.
- Balancing CPU and GPU so both finish together moves a fraction f of routes with
  f x 40 x t_cpu = (1 - f) x 249 us:

| CPU cost per route | Routes moved | GPU time saved per layer | Per round (48 layers) |
|---|---:|---:|---:|
| 214 us (measured, 4 workers) | 2.9% | about 7 us | about 0.3 ms |
| 38 us (ideal, 12 cores) | 14% | about 36 us | about 1.7 ms |

Against a 62-66 ms MTP round that is at most 0.5% (measured scaling) to about 2.7%
(ideal scaling, no synchronization cost, all 48 layers supported). The ideal row also
assumes the CPU threads are free, but they run the host admission pollers and the
scheduler. Only 10 of 48 layers have a supported CPU format pair today.

Conclusion: the CPU is about 35x slower per route than the GPU kernel, so with a 94%
resident cache there is no slack for it to absorb. Hybrid pays off when the GPU lacks
the experts (low residency, bus-bound, or models much larger than VRAM); re-evaluate if
that regime applies, not for this checkpoint. This is an estimate from isolated
microbenchmarks, not a serving measurement, and it did not change the earlier verdict
that no end-to-end A/B was run.

### Reproduction

The host-side wrapper compile used the exact pinned source and static archives:

```bash
g++ -O3 -fPIC -shared \
  -I/home/ajkerchum/strata-v0.2.7.1/build-dsv41-rx6800/_deps/strata_llamacpp-src/ggml/include \
  -I/home/ajkerchum/strata-v0.2.7.1/build-dsv41-rx6800/_deps/strata_llamacpp-src/ggml/src \
  -I/home/ajkerchum/strata-v0.2.7.1/build-dsv41-rx6800/_deps/strata_llamacpp-src/ggml/src/ggml-cpu \
  /tmp/hybrid_iq3_iq4_native.cpp \
  /home/ajkerchum/strata-v0.2.7.1/build-dsv41-rx6800/ggml/src/libggml-cpu.a \
  /home/ajkerchum/strata-v0.2.7.1/build-dsv41-rx6800/ggml/src/libggml-base.a \
  -lm -lpthread -o /tmp/libhybrid_iq3_iq4_native.so
```

The Python probe is `docs/investigations/hybrid_format_prototype.py`; the
native wrapper is `docs/investigations/hybrid_iq3_iq4_native.cpp`. The final
GPU command was run on the RX6800 host after the workload check:

```bash
source ~/.venvs/ft714/bin/activate
export PYTHONSAFEPATH=1
export PYTHONPATH=/home/ajkerchum/ft-pack-canon/python:/home/ajkerchum/ft-pack-canon/.deps
export LD_LIBRARY_PATH=/home/ajkerchum/ft-pack-canon/.lib
export CPATH=/home/ajkerchum/ft-pack-canon/.inc
export TORCH_HOME=/tmp/ft-hybrid-torch
export TORCH_EXTENSIONS_DIR=/tmp/ft-hybrid-torch-extensions
export XDG_CACHE_HOME=/tmp/ft-hybrid-xdg
export TRITON_CACHE_DIR=/tmp/ft-hybrid-triton
export TVM_FFI_CACHE_DIR=/tmp/ft-hybrid-tvm-private
cd /tmp
python hybrid_format_prototype.py
```

The exact remote invocation used `ssh -F /dev/null -o BatchMode=yes 192.168.1.61`.
The script performs 20 warmups and 100 samples, reports median and p90, and
asserts packed-block, edge-input, stage, dense-reference, and GPU-reference
error bounds. This local syntax check also passed:

```bash
rtk python3 -m py_compile docs/investigations/hybrid_format_prototype.py
```
