# Pi + Flash-Next attempts database

Goal: a database of Pi agent attempts by Flash-Next on agentic coding tasks in C#, TypeScript, Rust and Go, graded by
each task's own tests, for adapter training later. The first use is rejection-sampling fine-tuning: keep the passing
attempts and train on their turns. The same tasks serve GRPO later. Collection started 2026-11-21. Code is in
`benchmarks/pi_attempts/`.

## Tasks

- **SWE-rebench V2.1 (Harbor):** [`ibragim-bad/SWE-rebench-V2.1-harbor`](https://huggingface.co/datasets/ibragim-bad/SWE-rebench-V2.1-harbor),
  CC-BY-4.0. Real GitHub issues with the merged fix as reference, the repository tests as verifier, and public images
  pinned by digest. It has Go 2,269, TS 1,798, Rust 1,129 and C# 22. `select_tasks.py`:
  - drops tasks that overlap Multi-SWE-bench, SWE-PolyBench or SWE-bench Multilingual
    ([agentleak](https://github.com/raimondasl/agentleak) `overlap_v2.csv`, 61 tasks), and `weak_f2p` tasks;
  - keeps easy and medium tasks that touch at most 4 files, at most 3 per repository;
  - holds out about 10% of repositories as an `eval` split, chosen by a hash of the repo name;
  - takes 160 train tasks per language plus the eval tasks.
- **SWE-rebench V2 C# not in V2.1:** `v2_to_harbor.py` renders 151 more from
  [`nebius/SWE-rebench-V2`](https://huggingface.co/datasets/nebius/SWE-rebench-V2), using a V2.1 C# task's `test.sh` and
  `grade.py` as the template; 42 are queued, at most 10 per repository (kiota alone has 119). They are unrepaired: the
  oracle check filters them, and the images were not audited for leaked fixes as V2.1's were.
- **Synthetic C# (`csharp_synth.py`):** SWE-smith-style single-site bugs, for example a flipped comparison, `&&`/`||`,
  a dropped negation, an integer off by one, a negated `if` or a removed statement, injected with tree-sitter into the
  library code of MoreLINQ, FluentValidation, CsvHelper, Markdig, YamlDotNet, Scriban, GuardClauses, Serilog and Polly.
  - A candidate is kept when it builds, 1-30 baseline tests now fail and nothing else breaks.
  - The image has the repository's history squashed to one commit. `setup.sh` amends the bug into that commit at
    container start and expires the reflog, so git shows no trace.
  - Grading restores the test project first, so agents cannot pass by editing tests.
  - The statement either lists the failing tests with the first failure, or says a test run shows N failures with an
    example.
  - Checked by hand on MoreLINQ #1: unfixed 0 (F2P 0/29), fixed 1 (F2P 29/29, P2P 1565/1565).
- **Not used:** harness-hub's scale800 (Go and Python SWE-smith tasks) and TermGrade sets. Their evaluation trajectories
  carry canary strings and the authors ask that they stay out of training data.

## Running an attempt (`runner.py`)

- **Oracle first:** each task is checked with its reference patch (the "oracle") in our environment before the model
  sees it, and only passing tasks get attempts.
- **Container:** the attempt runs in the task's image with `--network=none`, 8 GB memory (+8 GB swap), 6 CPUs and
  `--oom-score-adj=1000`.
  - **CPU view (from 2026-11-27 ~13:00, attempt ids above 964):** before this the containers had 4 GB (+4 GB swap)
    and only a `--cpus 6` share, so tools inside saw all 32 host CPUs. In hyperformula-1508, jest 26 started 31 workers
    in 4 GB; the container sat at 100% memory with 127 OOM kills, the agent's own 600 s test call never returned, and
    grading ran into the test script's 30 min limit.
  - Rootless podman has no cpuset controller here, so `--cpuset-cpus` fails. Instead the runner pins the thread that
    starts the container to a free block of 6 host CPUs (`pin_cpus`, shared across processes through
    `~/attempts/cpusets/`), and the `podman exec` processes inherit it: `nproc` and Node's `availableParallelism` see 6.
  - For tools that count CPUs in `/proc` or `/sys` (`os.cpus()` in older Node, `os.cpu_count()`, `getconf`), the
    container gets 6-CPU copies of `/proc/stat`, `/proc/cpuinfo` and `/sys/devices/system/cpu/online` mounted over the
    real ones (`cpu_view`). That copy of `/proc/stat` is a static snapshot.
  - The policy label did not change, so the `unsolved2` rerun continues under its label. Its first 8 attempts ran with
    the old container.
  - Pi 1.5.2 and node 24 come from read-only host mounts.
  - Pi runs non-interactively: `pi -p --mode json --thinking medium`, with no skills, prompt templates or themes, and a
    40 min wall limit.
- **Network (`gateway.py`):** the container gets two Unix sockets, mapped onto loopback ports by `fwd.js` inside.
  - One forwards raw TCP to the assigned model server.
  - The other is an HTTP proxy that only reaches package registries: Go module proxy, crates.io, npm, NuGet, PyPI and
    Debian/Ubuntu mirrors. It does not reach GitHub, so agents cannot fetch upstream fixes. Every decision is logged
    (`proxy.log`).
- **Grading:** the task's own Harbor verifier (`tests/test.sh` + `grade.py`) runs in the same container after Pi exits.
- **Saved per attempt (`~/attempts/runs/<task>/<server>-<time>/`):**
  - `session.jsonl`: Pi's session, with the system prompt sections, the tools and every message with its usage;
  - `pi-events.jsonl.gz`: the event stream;
  - `patch.diff`: the final diff, including files the agent created;
  - `verifier/`: reward, test output and report;
  - `proxy.log`.
- **Database (`~/attempts/attempts.db`, SQLite):** `tasks` has the oracle result, split and language. `attempts` has
  status, reward, turns, tool calls and errors, tokens, max context, wall time, timeouts and proxy denials.
  `status.py` prints a summary, and the watchdog writes it to `~/attempts/status.txt` every 5 min.
- **Attempts per task (`~/attempts/attempts_per_task`, re-read on every pick):** a default count, then optional
  per-split lines such as `eval 3`. The picker takes tasks with the fewest attempts first, so every task gets attempt
  n before any gets n+1. From 2026-11-23 ~19:30 the file is `1` / `eval 3`: training tasks had all been attempted once,
  and the 45 eval tasks get 3 attempts each for a base-model baseline. A single attempt per eval task leaves the solve
  rate uncertain by about ±7 points either way.

## Servers (policy recorded per attempt)

| server | model | config | agents |
|---|---|---|---|
| rx6800 (bench host, live :8000) | hybrid: Coder dense + Q2_0 experts | skip 0.12, MTP 3, 262k ctx; `FT_LINEAR_STATE_CACHE_RATIO=8` while it ran 2 agents | 2, then 1 |
| rx7900 (this WSL machine, 127.0.0.1:8118), to 2026-11-25 01:26 | Coder IQ1_M (same dense weights, IQ3 experts) | skip 0.12, MTP 3, 131k ctx, grouped MoE GEMV off, clean HEAD export `~/ft-local-head` | 1 |
| rx7900, from 2026-11-25 02:12 | the same hybrid as the rx6800 | skip 0.12, MTP 3, 262k ctx, grouped MoE GEMV on, loop stop 256 | 1 |

The hybrid on the 7900 XTX, `route_skip_eval.py` (640 tokens; one run per arm, so small gaps are noise): IQ1_M 49.3 tok/s
greedy / 43.2 at T=1; hybrid 58.3 / 49.7; with the grouped GEMV 57.6 / 50.0; also at 262k context 57.0 / 57.1. Retrieval,
reasoning and QA probes all correct in every arm. Coding was 16/16 on IQ1_M and 8/16 on each hybrid arm, because one of its two
replies came back empty. Twelve more coding replies on the 262k arm: 11 fully correct, 1 a greedy repetition loop cut by
the loop stop. Retrieval was also 8/8 at 36k and 114k prompt tokens. The grouped kernel showed no speed gain here.

Until then the 7900 ran the configuration proven on that card, from `~/fn-local-att.sh`, which stops with SIGTERM only. A
SIGKILLed GPU process can wedge `/dev/dxg` until `wsl --shutdown`.

**One agent per card (from 2026-11-21 ~17:00).** Two agents on the 6800 got about 17 tok/s each, so the 30 min limit
bought far fewer tokens: 12 of 38 Go/Rust/TS attempts there timed out against 2 of 20 on the 7900. Turns and output
tokens per attempt were about the same.
- **Measurement:** output tokens over the time Pi spent in model calls (the sum of each assistant message's
  `durationMs` in `pi-events.jsonl.gz`), with tool execution left out. That time still includes prefill, and with
  two agents it includes waiting behind the other agent's request (`max_running_req=1`).
- **Per-agent medians:**

  | Setup | Attempts | Median tok/s | Middle half |
  |---|---|---|---|
  | 6800, two agents (2026-11-21 00:52-16:55, after the snapshot-cache fix) | 67 | 17.0 | 10.3-20.8 |
  | 6800, one agent (the next 24 h) | 106 | 42.5 | 40.6-44.9 |
  | 7900, two-agent window | 59 | 23.7 | 20.1-26.6 |

- **Two agents produced less in total than one:** about 29 tok/s against 38. This is the server's output over the
  time any 6800 attempt was running, so tool gaps count here; that only lowers the one-agent figure. Taking turns
  alone would have kept the total near the one-agent rate, so about a quarter to a third of throughput went
  elsewhere. Candidates, none tested:
  - the two contexts evicting each other's hot experts from the expert cache;
  - the 334 expert-cache slots given up for `FT_LINEAR_STATE_CACHE_RATIO=8`;
  - restoring the other agent's cached state at every switch.
- **Correction (2026-11-27):** this paragraph used to give "about 13 output tok/s against the 7900's 23.5". That was
  output tokens over the whole attempt's wall time, tool execution included. The agent count is read from
`~/attempts/slots` (`rx6800 1`) before each pick. The 6800 went back to its everyday config (`SKIP=0.12`, no ratio env),
which also matches the harness prefix-cache fingerprint again. The 10 failed two-agent 6800 timeouts whose task no
other attempt solved were marked `superseded` (rows and artifacts kept, `error` says why), so the runner retried those
tasks with one agent.

**Socket-path bug (fixed 2026-11-21 21:40).** For long task ids the gateway's socket path under `runs/<task>/<server>-<time>/sock`
went over the 108-byte AF_UNIX limit, so Pi could not reach the model and the attempt ended after about 15 s with
`Connection error` (6 TypeScript attempts). The gateway now binds relative names inside the socket dir; those 6 attempts
were marked `superseded` and retried.

**Missing task files (found 2026-11-22).** The initial `hf download` of the Harbor task dirs had silently skipped 129
of the queued tasks, and the oracle failed 22 of them with `/tests/test.sh: No such file`. They were downloaded and the
22 oracle results reset to pending; the running runner had already claimed them, so they rerun after its next restart.
The oracle now leaves a task pending when its files are missing. Also, Pi reads a prompt argument starting with `@` as
a file to attach (`swc-project__swc-9560` ended at once with `File not found`); the runner now prefixes such statements
with a newline. Both fixes load on the runner's next restart; then mark the swc attempt `superseded`.

**Snapshot-cache finding.** With two agents on one `max_running_req=1` server, the hybrid radix cache's 4-slot GDN
snapshot cache (`max(4, 2.0 x max_running_req)`) kept only the most recent agent's snapshot. The other agent matched
only the shared 1,728-token prefix and re-prefilled its whole context, up to 53k tokens, every turn. Both of the first
6800 attempts hit the 40 min limit. `FT_LINEAR_STATE_CACHE_RATIO=8` gives 8 cache slots (12 in total, about 113 MB
each) at the cost of 334 expert-cache slots (3,480 to 3,146), and both agents now hit their own prefixes.

## Safety on the unattended weekend

- **Watchdog (`watchdog.sh`):**
  - restarts the 6800 server after 15 min unreachable, at most 3 times;
  - puts the 6800 on hold (`hold-rx6800`: no new attempts) when the host's kernel log says the GPU is lost, or when a
    running attempt has had no Pi event for 6 min and two 1-token requests in a row fail. The second case also counts
    as down; a lost GPU is not restarted, since only a hypervisor reboot brings it back;
  - never restarts the 7900; the runner's 7900 worker just waits;
  - watches `/` and `C:` separately. The WSL disk image lives on `C:` and is not sparse, so it grows with task-image
    churn (rust images are 6-8 GB) even while `/` has room: about 50 GB in the first 5 h. Under 60 GB on `/` or 100 GB
    on `C:` it removes idle `swerebenchv2/*` images, never other images; still under 25 GB on `/` or 60 GB on `C:`, it
    touches `STOP` so the runner drains, leaving Windows room;
  - logs the 6800 host's free space (68 GB at the start; nothing of ours grows there) and adds a disk line to
    `status.txt`.
- **Runner checks (2026-11-24):** before each attempt the server must generate 1 token (`/v1/models` also answers while
  the model loads or after the GPU is gone). An attempt with no model output is recorded as `superseded` and retried,
  and 2 attempts in a row that end in a model error write `hold-<server>`. Remove that file once the server is fixed.
- **`oom-adj-loop.sh`:** keeps every process in `att-*`/`csyn-*` containers at `oom_score_adj` 1000. The server
  inherits 800 from the session and cannot be lowered without root, so a global OOM kill lands on a task container,
  not the GPU process.
- **Run as systemd user units** (`att-runner`, `att-watchdog`, `att-oom`, `fn-att-7900`; the user has linger on).
  The first launch used `nohup` from the agent session, and everything, including the 7900 server, got SIGTERM at
  02:31 when that session ended; it was restarted as units at 08:44. `fn-att-7900` has `SendSIGKILL=no`. Its server
  runs at `oom_score_adj` 200 under the user manager instead of the session's 800.
- **Stopping:** `touch ~/attempts/STOP` makes the runner finish its running attempts and exit.
  `touch ~/attempts/STOP_WATCHDOG` stops the watchdog and the OOM loop.

## RX 6800 lost from the PCIe bus (open)

| loss (EST) | up before it | state of the card |
|---|---|---|
| 2026-11-07 15:13 and 16:32 | hours | not recorded; the user then changed the passthrough setup on the hypervisor |
| 2026-11-23 19:13:56 | 16 days | idle about 23 s after the last token (5 W, 53 C, link clean) |
| 2026-11-24 01:20:09 | 1 h 46 min | idle about 17 s (a tool call); seen as the next request arrived |
| 2026-11-24 11:21:40 | 1 h 16 min | 52 min near 190 W, then the server was stopped; idle about 20 s, new server starting |
| 2026-11-24 13:52:30-41 | 1 h 29 min | load ended 13:52:36 and the server was stopped; lost within 5 s |
| 2026-11-25 00:56:58 | 10 h 34 min | slot at Gen3, perf level `high`; a turn ended 00:56:54, idle about 4 s (a tool call) |
| 2026-11-25 17:02:34 | 5 h 55 min | same settings, thinking-budget arm; last thought ended 17:02:20, about 14 s before (a tool call) |
| 2026-11-25 23:38:55 | 4 h 07 min | same settings, thinking-budget arm; last thought ended 23:38:50, server idle 23:38:51, gone by the 23:39:01 sample |
| 2026-11-26 17:17:50 | 4 h 41 min | same settings, skip sweep; during a server restart (old server stopped, new one not yet loaded) |
| 2026-11-26 18:40:36 | 33 min | same settings, about a minute idle after a server restart (skip sweep back to 0.12) |

Every recent loss falls within about 25 s of the card going from busy to idle, never under sustained load. The same
load-to-idle stop was survived at 12:53 and 13:22 on 2026-11-24, so it fails only sometimes. The kernel logs `device lost from bus`, an SDMA ring timeout
and a failed reset. Only a hypervisor reboot restores the card.

- **GFXOFF is not the cause:** the third loss came with it disabled through debugfs `amdgpu_gfxoff`. The boot parameter
  `amdgpu.ppfeaturemask=0xfff73fff` (`/etc/default/grub.d/99-amdgpu-gfxoff.cfg`) was set.
- **Not fwupd:** it was running at the 11:21 loss but not at the 01:20 one. **Not the guest kernel:** the guest ran the
  same kernel (7.0.0-43) for the whole 16 clean days and at the first new loss; later losses were on 7.0.0-44.
- **The physical link drops.** On the hypervisor (Proxmox, read-only check at 12:20, the card still lost) root port
  `00:03.1` has no data link (`DLActive-`), and the card's own upstream port `08:00.0` reads all ones. The clean
  `16GT/s x16` the guest sampler logged is the internal link behind that port, not the slot, so it said nothing here.
- **The host logs nothing:** that root port has no AER capability. Its lane-error bits are not usable either (healthy NVMe
  ports show them too). ASPM is off on it, `disable_idle_d3=1` has been set since Nov 7, and the host kernel
  (6.8.12-43-pve) is the same in every boot since Nov 6.
- **PCIe DPM is not the cause either:** the 13:52 loss came with GFXOFF and PCIe DPM off
  (`amdgpu.ppfeaturemask=0xfff73ffb`, `DPM_LINK` disabled, slot link 16 GT/s x16 at idle), and the root port again had no
  data link. Left: the card's power delivery or the supply (load drops from 120-190 W to 5 W), the slot or signal
  integrity, or the card. Next: power cables and reseating, PCIe Gen3 in the BIOS, and
  `power_dpm_force_performance_level=high` with a power cap, to shrink the load step.

- **Gen3 plus perf level `high` did not prevent it** (from 2026-11-24 14:22: 10.5 h, then the fifth loss). One run cannot
  say whether it delayed the loss. The software-side settings tried so far are used up; the hardware checks are next.
- **New GPU power cable, XMP on** (2026-11-26 ~20:15; the BIOS had reset and XMP, 3600 MT/s, was turned on with it, so two
  things changed): no loss in 14 h at Gen3 under attempt load. Back to Gen4 on 2026-11-27 10:52 (root port target speed
  set with VM 103 off). A loss from here points at Gen4 first, then XMP.

The 24 attempts of the 01:20 loss (588-611) are `superseded`: `/v1/models` kept answering and nothing noticed for 8 h.
The checks above close that gap: at the 11:21 loss the watchdog held the server within 4 min and no attempt ran.

## Repetition loops

48 turns in 37 of the first 551 attempts ran to the 16,000-token cap. Pi's `argumentsError` keeps the text of a tool call
that never closed, so all of them can be read: 44 end in an exactly repeating unit (tabs, `//` lines, import lines), and 36
are Go. A loop in thinking ends Pi's run (19 of 19; 14 failed); one in a tool call costs time only (29 of 29 continued). 37
more turns hold a loop that broke off by itself. Leave all of them out of training.

- **Loop stop (940d5c47):** `FREETOKEN_LOOP_STOP_TOKENS=256` with `FREETOKEN_LOOP_STOP_RETRY=1` (in `fn-lan-serve.sh` from
  2026-11-24). Over 22,901 turns it catches 45 of 48 after a median of 682 tokens; every other turn it flags is a loop.
- **Replay (`~/attempts/loop-replay`):** 45 of 48 prompts rebuild token for token. 27 loops are cut about 25 tokens before
  the onset (3 samples each) and inside the loop (1 each), 300 tokens per sample. Ranges are 95% bootstraps over the 27
  prompts, against the current setup:

  | arm | near the onset | inside | difference near the onset |
  |---|---|---|---|
  | current (skip 0.12, MTP 3) | 39/81 | 17/27 | |
  | temperature 0.7 | 46/81 | 19/27 | -2 to +20 points |
  | MTP off | 33/81 | 19/27 | -21 to +6 |
  | skip off | 33/81 | 17/27 | -20 to +4 |
  | both off | 30/81 | 17/27 | -25 to +1 |

  Neither MTP nor skip is the main cause: with both off, 37% of samples still loop. A modest contribution is possible. The
  quantized weights and the 4-bit KV cache are untested.

## Injected prompt probe (2026-11-24)

24 recorded train-split turns (6 per language, prompts rebuilt exactly, original output 500-4,000 tokens), one sample of
the next turn with each text appended to the system prompt, medium effort (`~/attempts/prompt-probe`).

| text | median tokens | mean | tokens vs none (geometric mean, 95%) | shorter than none |
|---|---|---|---|---|
| none | 493 | 687 | | |
| commit to the first working fix | 558 | 726 | 1.15 (0.86-1.56) | 11/24 |
| think briefly | 470 | 769 | 1.02 (0.72-1.52) | 12/24 |
| commit, and do not question the code's syntax | 442 | 785 | 1.01 (0.72-1.48) | 16/24 |

No text shortens the turn measurably; a small effect either way would not show at this size. The turns were picked for
length, so their fresh samples are shorter than the originals (median 792) without any text.

## Thinking: where it goes (2026-11-25)

Goal set by the user: less thinking time, thinking kept on. All 679 graded attempts (before the budget arms):

- Thinking is about 75% of the output (by characters) and the model's turns take 92% of the session time.
- In solved attempts 5% of the turns hold 38% of the thinking (each over about 1,000 tokens); half of all turns use under
  about 110. Failed attempts think more (median 15.4k tokens against 10.3k).
- Three passes on the same eval task: the longest used 1.8x the thinking of the shortest (median). Log sd within a task 0.52;
  the shorter of two passes has 24% less thinking than their mean, the shortest of three 33%.
- **The long thoughts are not verbatim repetition** (2,014 blocks of 1,000-15,000 tokens). 13% of their words lie in an 8-word run
  already used in the block (4-16% by size and language), including code quoted twice. Paragraphs close to an earlier one
  (bag-of-words cosine 0.6) hold 20% of the text. Only blocks over 4,000 tokens and loops (12% of all thinking) repeat
  heavily, and the loop stop covers the exact loops.
- **They mostly delay looking something up:** 73% are followed by a read or a look-around command (grep, ls, cat) and 18% by an
  edit, write or script. 31% mention an upstream or original fix, 15% mention hidden tests or a grader.
  A hand reading of four: simulating code instead of running it, reopening a decision already taken, drafting the same code
  again.

**Budget arms (`budget_arms.py`, started 2026-11-25 16:43):** 24 solved train tasks (6 per language, fixed seed), on the 6800, with no
budget, 1,000 and 500 tokens per turn, arms rotating within a task. The server runs with
`FREETOKEN_THINKING_BUDGET=1000000`, so only requests that carry `thinking_budget` are cut (pressure from 75% of the budget, first
line break after that closes the thought, forced at the budget). Results go into `attempts.db` with `thinkbudget` in the policy.
Compare the arms only with each other: the tasks were picked for having passed once. The no-budget arm was dropped after one task (it repeats the
old passes); instead each arm is compared with the task's first pass, against a calibration from the old data: another attempt
on a task that passed once with 4-30k thinking solves 95% and thinks 0.97x as much. A second set of 24 tasks
(`--exclude budget-arms-tasks-6.json`) ran the 500 arm on the 7900.

| Arm | Solved | Thinking vs first pass | Solved only | Turns | Output tokens |
|---|---|---|---|---|---|
| 1000, 6800 | 21/24 | 0.95x | 0.89x | 1.07x | 1.03x |
| 500, 6800 | 20/24 | 0.69x | 0.76x | 1.03x | 0.85x |
| 500, 7900 (other tasks) | 23/24 | 0.78x | 0.77x | 1.14x | 0.90x |
| 500, both | 43/48 | 0.73x | 0.76x | 1.08x | 0.87x |

On the same 24 tasks the 500 arm thought 0.72x as much as the 1000 arm. Per-turn thinking stays under the budget (longest turn
about 620 tokens at 500, 1030 at 1000). Over 1,348 thoughts the server counted 89% ending on their own, 8% at the line break
in the pressure window and 2% forced. Four of the five 500-arm failures are early give-ups (6-21 turns, under two minutes),
the fifth ran 56 turns; the 1000 arm's three failures include a timeout. 1000 changes nothing; 500 cuts about a quarter of
the thinking with a solve rate (90%) a little under the calibration.

**Skip and temperature probe (2026-11-26, `~/attempts/skip-probe/`):** one Pi turn rebuilt from its session
(`build.py`: pion__interceptor-195, attempt 536, turn 4; 9,213 prompt tokens, about 4,000 thinking tokens in the original),
sent 8 times per setting after one warm request, a server restart per skip value, on the 6800 at T=1.0:

| `FT_ROUTE_SKIP` | Thinking mean (median) | Decode | Time per turn mean (median) |
|---|---|---|---|
| 0 | 2,533 (2,156) | 34 tok/s | 75 s (66 s) |
| 0.04 | 2,461 (2,270) | 36 tok/s | 69 s (65 s) |
| 0.08 | 1,787 (1,772) | 45 tok/s | 40 s (41 s) |
| 0.12 | 2,014 (1,532) | 52 tok/s | 40 s (31 s) |
| 0.2 | 2,014 (1,618) | 54 tok/s | 38 s (31 s) |

Thinking spreads 3-5x within each setting (about 950 to 5,100) and shows no rise with skip; decode speed is the clear effect
and flattens after 0.12. Every setting ends on the same kind of call (one or two bash/read lookups: git history, the rtcp
type, the tests). Skip 0.1 on the 7900 (12 samples, fresh server) against its 12 at 0.12 (T=1.0 from the temperature run): thinking 1,927 (1,686) against 2,097 (1,996), the same lookups, the same decode speed on outputs over 2,000 tokens (52.1 tok/s each); its short outputs ran slower (about 43 tok/s), likely a cold expert cache after the restart.

Temperature sweep on the 7900 at skip 0.1 (same turn, round-robin; 1.0 from the fresh-server run above):

| T | n | Decode, outputs over 2,000 tokens | Time per turn mean (median) | Thinking mean (median) | Loops |
|---|---|---|---|---|---|
| 0 | 3 | 59.7 tok/s | 37 s (45 s) | 2,100 (2,622) | 0 |
| 0.2 | 8 | 60.1 | 38 s (36 s) | 2,157 (1,978) | 1 |
| 0.4 | 8 | 57.0 | 29 s (27 s) | 1,612 (1,514) | 1 |
| 0.6 | 12 | 56.9 | 34 s (29 s) | 1,799 (1,495) | 0 |
| 0.8 | 8 | 55.5 | 42 s (40 s) | 2,231 (2,088) | 0 |
| 1.0 | 12 | 52.1 | 40 s (37 s) | 1,927 (1,686) | 0 |

Decode speed rises as temperature falls (better MTP acceptance), about 15% from 1.0 to 0.2; thinking shows no trend.
The two loops (0.2 and 0.4) repeat a comment line until the loop stop ends them at 1.4-2.3k tokens. T=0 is not deterministic
here (three different outputs). All other samples end on the same kinds of lookup. Temperature 0.6 against 1.0 on the 7900 at skip 0.12, alternating, 12 each:
thinking 2,229 (2,373) against 2,083 (1,845), the same spread and the same mix of lookups; 0.6 decodes about 8% faster
(57 against 52.5 tok/s, better draft acceptance). Lower temperature does not shorten thinking here.

Whole attempts at the new defaults (skip 0.1, T=0.6, no thinking budget), 6800 only, 2026-11-26/27, on the 24 tasks of the
budget arms (each solved before at T=1.0, skip 0.12): 24/24 solved, against 21/24 at budget 1000 and 20/24 at budget 500 on
the same tasks (those at T=1.0, skip 0.12, so this compares settings, not temperature alone). Against each task's first
pass: thinking 0.79x, turns 0.93x, agent time 0.89x. The plain repeat at T=1.0 (calibration above) gave 95% and 0.97x.
Single tasks still swing 0.4x to 2.2x. The loop stop never fired. Two attempts (blade-formatter-916, synckit-208) hit the
1,860 s limit after under 30 turns: their patches were already written (both pass), and the last bash call never
returned (a build and a sync-worker script). Pi's bash tool has no default timeout (`resolveTimeoutMs(undefined)` is
undefined), so one hanging command takes the rest of the attempt. Across the database, 15 of 70 timeouts have under 40
turns, and timed-out attempts hold 37 of the 154 agent hours.

Bash default timeout (`bash_timeout.ts`, 600 s, 0 = none), checked 2026-11-27 on the 10 tasks whose latest timeout came in
under 40 turns (tag `hungretry`, 6800, T=0.6): 9/10 solved, 2 hit the attempt limit (90 and 78 turns, against 25-37 before).
The default fired 7 times in 6 attempts; each time the model read "Command timed out after 600 seconds" and went on. No call
sent `timeout: 0`; one task set explicit timeouts (35 of 100 calls). The tasks were picked for having timed out, so the
solve rate is not comparable with their old attempts. Across all sessions, 30 of about 32,600 completed bash calls took
120-600 s and 11 longer, so the 600 s default costs 10 minutes per hang, about a third of the attempt limit.

## Unsolved training tasks rerun (2026-11-27/28)

Every training task with no solved attempt (110: Go 36, Rust 30, TS 25, C# 19) got one more attempt on the 6800, tag
`unsolved2` (`rerun.py --ids ~/attempts/unsolved-train-20261127.json`), 2026-11-27 10:58 to 2026-11-28 10:58.
- **Setup:** the current 6800 policy (skip 0.1, T=0.6, MTP 3, loop stop 256, bash default 120 s) with the durable `pi-att`
  prefix. Earlier attempts at these tasks ran with T=1.0 (62 on the 6800 hybrid at skip 0.12, 49 on the 7900 IQ1_M
  build). The first 8 attempts used the old 4 GB container; from attempt 965 on, the 8 GB one with a 6-CPU view.
- **Result: 48/110 solved (44%).**

  | Language | Solved |
  |---|---|
  | Go | 21/36 |
  | TS | 12/25 |
  | Rust | 10/30 |
  | C# | 5/19 |

- **Timeouts:** 13/110 (12%), against 15 of the 111 earlier attempts at the same tasks (14%). Median 141 turns, fewest
  63. That one was hyperformula-1508: jest thrashing in the old 4 GB container, which led to the container change. The
  rest were long agent loops, not hung commands. 4 of the 13 still passed: casbin-1491, ueli-1321, btcpayserver-6386
  and genji-499.
- **Speed (model time, tools excluded):** median 45-46 tok/s per attempt, middle half about 43-47.
- **Retry baseline:** a second try solves some tasks by chance at T>0. The only same-task repeat data at the old
  settings is the eval x3 baseline: of 13 eval tasks whose first attempt failed, 6 were solved by one of two more
  attempts, about 27% per extra attempt. 44% after one retry is above that, but the baseline is 13 eval tasks, so this
  does not separate the setting changes from a plain retry.
- **Asking instead of doing:** at least 2 failures ended with an offer rather than a fix ("Want me to apply that
  patch?", volkovlabs-dynamictext-panel-280; "If you want, I can draft the actual module + route patch",
  gotenberg-812). 10 failures ended in under 200 s, several with an explanation and no edit. Nobody answers in these
  runs, so a prompt line such as "implement the fix; no one will answer questions" is the next thing to try.
