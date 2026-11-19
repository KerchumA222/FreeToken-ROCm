# Flash-Next prewarm I/O and page-cache pressure

**Date:** 2026-10-30  
**Host:** `192.168.1.61`, RX 6800 (`gfx1030`), ROCm 7.14.1, Linux 7.0.0-38, 40.0 GiB RAM, 4.0 GiB swap  
**Source:** `/home/ajkerchum/ft-pack-canon`; its `host_tier.py` and `disk_store.py` SHA-256 hashes matched this checkout before the probe. The GGUF shards are on ext4 over the guest's LVM volume on a QEMU virtual disk (`sda`, reported rotational).

## Implementation path

`Engine` enables prewarm with `FT_TIER_PREWARM=1`. With `FT_TIER_PACK=1`,
`PartitionedHostCache.prewarm()` walks layers in order, claims free slots, and calls
`admit_free()`. `fill_claims()` submits expert-bank reads to the shared thread pool;
the default is eight workers (`FT_TIER_READ_WORKERS`). `GgufExpertStore.read_expert()`
uses buffered `os.preadv` into the pinned slot, requires the requested byte count, and
raises on a short read. Open file descriptors receive `POSIX_FADV_RANDOM`, which
disables readahead. Normal reads do not issue `POSIX_FADV_DONTNEED`.

## Host measurements

There were no other FreeToken/GPU jobs before the runs. `rocm-smi` reported 0% GPU
busy and 16 MiB VRAM used. Initial `/proc/meminfo` showed 38.7 GiB `MemAvailable`,
7.6 GiB `Cached`, and 98 MiB swap already used. The pre-existing swap is not counted
as new I/O below.

The full serving benchmark was attempted with the plain runner, one decode token,
one measured run, bias 0.8, packed host/GPU caches, 9,500 widest-type host slots,
0.96 memory ratio, 128k KV reservation, and `FT_TIER_PREWARM=1`. It exited before
engine initialization: the guest's Transformers package has no
`transformers.integrations.ggml.convert_gguf_tokenizer`. No model prewarm or decode
ran in that attempt. To isolate the requested path without changing the guest
environment, the measurements below call the matching `PartitionedHostCache` and
`GgufExpertStore` directly.

Each successful arm used the two-shard IQ1_M model, 256 experts x 48 layers,
`FT_TIER_PACK=1` geometry, pinned buffers, a 9,500 widest-slot budget (12,288 actual
packed expert slots), and eight read workers. The pool was 25,146,163,200 bytes
(23.42 GiB). No caches were dropped and swap was not changed. The sample files record
one-second `/proc/meminfo` and `/proc/vmstat` readings. The saved probe and outputs are
in [`prewarm-io-results/`](prewarm-io-results/).

| Arm | Start `MemAvailable` / `Cached` | Peak `Cached` | Minimum `MemAvailable` | `prewarm()` time | Swap I/O delta |
|---|---:|---:|---:|---:|---:|
| Buffered | 38,700,328 / 12,530,628 kB | 37,316,820 kB | 12,604,008 kB | 7.223 s | `pswpin=0`, `pswpout=0` pages |
| Buffered + `POSIX_FADV_DONTNEED` after each layer | 38,670,008 / 12,029,184 kB | 37,281,940 kB | 12,686,968 kB | 7.250 s | `pswpin=0`, `pswpout=0` pages |

Starting page-cache totals differed by 501,444 kB; the candidate's peak was only
34,880 kB lower, and its minimum available memory was 82,960 kB higher. One pass per
arm cannot distinguish those small differences from run and sampling variation.
Prewarm itself took about seven seconds. `MemAvailable` stayed below 20 GiB for 14 s
in the buffered arm and 16 s in the advice arm, then was above 30 GiB by the next
samples. At process exit, the buffered arm ended at 38,204,560 kB available; the
advice arm ended at 37,611,352 kB. These direct probes include import, GGUF header
scan, and process teardown in the sample windows; the seven-second figure times only
`prewarm()`.

The kernel did reclaim pages during both arms. Over the full sample windows,
`pgscan_kswapd` / `pgsteal_kswapd` increased by 6,088,642 / 6,082,859 pages for the
buffered arm and 6,160,466 / 6,160,432 for the advice arm. `workingset_refault_file`
rose by 3,408,679 and 5,766,785 pages, respectively. These are host-wide counters,
not attribution to this model file; the sample windows also include Python startup
and teardown. `Cached` peaked near 37.3 GB in both arms, then fell as the pinned
process exited. The large file-refault counts plus the cache rise/fall show file-cache
churn. The matched arms had no new swap-in or swap-out. The earlier isolated probe
had a small swap-counter increase (about 5 MiB out and 2 MiB in), which was not
reproduced by the matched pair. This does not reproduce the earlier serving-startup
observation in [the pinned-pool notes](flash-next-pinned-expert-pool.md), where swap
was reported full for about two minutes.

For context, one intermediate sample in that unpaired probe, while its process RSS was
33,944,820 kB, showed 4,638,988 kB `MemAvailable`, 37,038,528 kB `Cached`, and
4,088,284 kB `SwapFree`. Its first sample had 38,664,500 kB available, 7,810,268 kB
cached, and 4,094,096 kB swap free. The host-wide `pswpout` / `pswpin` counters rose
by 1,251 / 531 pages between those samples. This higher-pressure observation was not
reproduced in the later pair, whose minimum available memory stayed near 12.6 GiB.

After the probes, no investigation process remained. The host reported 38,742,896 kB
`MemAvailable`, 4,093,804 kB `SwapFree`, 0% GPU busy, and 16 MiB VRAM used.

## Buffered advice and O_DIRECT

The opt-in candidate measured `POSIX_FADV_DONTNEED` on page-aligned ranges for the
experts just read, after the layer's parallel reads had joined. It retained the same
buffered `preadv` data path. It did not reduce peak cache or reclaim; the candidate
had more file refaults and essentially the same prewarm time. The candidate patch was
discarded, so there is no runtime flag or production source change. The existing
range-advice helper and disk-store suite passed 9 tests with one expected read-only
mmap warning while the candidate was under evaluation; that temporary test/helper
were removed with the candidate. The existing `disk_store.py` comment records a prior
5% decode slowdown from per-read
`DONTNEED` in the ordinary disk tier. `POSIX_FADV_NOREUSE` was not measured.

O_DIRECT is a poor fit for these source extents. GGUF `general.alignment` is 32 bytes.
The ext4 filesystem reports 4 KiB blocks; its virtual disk reports 512-byte logical
and physical sectors. Of the 36,864 routed-expert extents, zero file offsets were
512-byte aligned, all lengths were 512-byte multiples, and only 9,984 lengths were
4,096-byte multiples. A tiny pinned PyTorch buffer had a 4,096-aligned base pointer,
but expert slot strides need not preserve that alignment. Each source extent therefore
needs at least a sector-rounded read-around for a general destination; writing directly
to a slot is valid only when that slot's address matches the source offset modulo 512.
The existing host-bank reader demonstrates the bounce-buffer shape, but the GGUF tier
has no O_DIRECT fallback or short-read retry. An O_DIRECT implementation would need
per-thread bounce buffers, looping aligned `preadv` calls, explicit EOF/error handling,
and buffered fallback for unsupported filesystems or alignment failures. A read-only
probe used eight workers and sector-aligned bounce buffers for 12 unaligned extents
(8,320,000 requested bytes): ext4 accepted O_DIRECT, all 12 matched buffered `pread`
byte for byte, and no short reads occurred. This did not exercise short-read retry or
unsupported-filesystem fallback, and it did not measure the extra copies, read
amplification, or throughput. No O_DIRECT candidate was implemented. The probe is
preserved as [`direct_io_probe.py`](prewarm-io-results/direct_io_probe.py); its output
is in [`direct_io_probe.out`](prewarm-io-results/direct_io_probe.out). Existing
`test_disk_store.py` coverage also verifies buffered reads against the GGUF mmap bytes.

## Reproduction and limitations

The serving attempt used:

```bash
cd /home/ajkerchum/ft-pack-canon
source /home/ajkerchum/.venvs/ft714/bin/activate
MODEL=/home/ajkerchum/models/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/IQ1_M/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf \
BIAS=0.8 DECODE=1 RUNS=1 RESULTS=/tmp/prewarm-io-baseline.jsonl \
bash benchmarks/run_flash_next_coder.sh plain
```

The isolated probes used the saved [`probe.py`](prewarm-io-results/probe.py) with
`PYTHONPATH=/home/ajkerchum/ft-pack-canon/python`. The buffered arm ran with the
candidate advice disabled; the second arm loaded candidate modules from a temporary
`/tmp` overlay and enabled `FT_TIER_PREWARM_DONTNEED=1`. The temporary overlay did not
modify the host checkout. Raw files: [`buffered.csv`](prewarm-io-results/buffered.csv),
[`dontneed.csv`](prewarm-io-results/dontneed.csv), and each arm's captured summary
output. Run the alignment/byte comparison with:

```bash
cd /home/ajkerchum/ft-pack-canon
source /home/ajkerchum/.venvs/ft714/bin/activate
PYTHONPATH="$PWD/python" python /path/to/direct_io_probe.py
```

This isolates pinned-pool allocation and prewarm reads; it does not include full
engine initialization, GPU model placement, the later service lifetime, or a matched
cold-cache server startup. The host was not cache-cleared. The full server path remains
unmeasured because of the tokenizer dependency failure. No throughput or quality
claim follows from these measurements.
