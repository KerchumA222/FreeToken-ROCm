# Pi first-turn prefix warming

Measured on the live RX 6800 Flash-Next Coder IQ1_M service with the existing
hybrid radix cache. The request fixture came from Pi in an empty directory
with the built-in read, bash, edit and write tool schemas. The long case adds
generated toy code to the system message. Both arms use the same real-turn
user text, tools and output budget. A nonce at the beginning of each arm's
system message prevents cross-trial hits. The warmup and its real turn share
the nonce. Timing is HTTP request to first meaningful streamed delta.

| prompt | warmup method | cached tokens | cold median | primed median |
|---|---|---:|---:|---:|
| 1.54k tokens | chat with a different user message | 0 | 2.67 s | 2.67 s |
| 6.65k tokens | chat with a different user message | 6,592 | 11.20 s | 0.92 s |
| 1.54k tokens | aligned raw prefix | 1,472 | 2.76 s | 0.88 s |

Three alternating pairs per case. The HTTP usage block does not report cache
hits on this deployment. Cached-token counts come from the scheduler log.
Aligned warmup itself took about 2.6 s. All bodies were synthetic.
[Raw measurements](pi-prefix-warm-6800.json).

The hybrid cache needs a matching KV prefix and linear-attention state.
The prefill forward saves the deepest interior snapshot per chunk. The
short chat warmup's 1,536-token snapshot included the dummy user turn.
Repeating the exact short request hit at 1,536. Changing the user text
missed. System-only chat warmups also varied with the rendered length.

`benchmarks/bench_prefix_warm.py` can instead render a captured first-turn
request with the deployed checkpoint's tokenizer, find its common leading
tokens across different user messages, and seed one token past the last
shared page boundary via raw completions. The extra token makes the
boundary interior and supplies the radix lookahead key when required. The
primer checks that its decoded text re-encodes to the exact chosen IDs and
that the server reports the expected prompt length.

```bash
PYTHONPATH=python python benchmarks/bench_prefix_warm.py first-turn.json \
  --url http://192.168.1.61:8000/v1/chat/completions \
  --tokenizer-model /path/to/the/deployed-checkpoint.gguf --page-size 64 \
  --prime-only
```

The fixture must contain the original first-turn system messages, tools,
and template settings. Use the actual prompt assembly for each harness.
Cache hits require identical leading tokens. Changes to tool schemas,
workspace instructions, template options, or prompt order can shorten or
invalidate the match. Run priming before the request reaches the server or
reuse it across sessions. The cache is in memory and entries can be evicted.
This server's scheduler shows eight linear-state slots, which makes warming
only the active harness/workspace combinations a sensible starting policy.

## Durable prefixes across server restarts

Keep a small disk catalog of explicitly selected prefixes. Build the entries
with the same model and prefill code during an idle window. On a new request,
render and tokenize normally, find the longest matching saved boundary, and
restore it into the existing hybrid radix cache. The request then prefills
the remainder. This works across local clients and API formats whenever the
rendered token prefix is identical. A shared collection of stable project
instructions, reference docs, and examples is a good candidate for longer
entries. Each harness still needs its own boundary where its template or
tools produce different leading tokens.

Store the TurboQuant K/V codes and scales, QSA compressed index pages, and
draft KV used by MTP. Each terminal boundary also needs the recurrent and
convolution state plus every model-defined slot state, including PLE
history. Restore these into newly allocated pages and a fresh state slot.
Publish the node to the radix tree after all copies complete. Persist data
in logical token order so it can be restored under different physical page
and slot IDs. Use the existing page-aligned boundaries and include the
required lookahead token for an MTP key.

The catalog key hashes the exact rendered tokens and a compatibility
fingerprint for the checkpoint, tensor formats, state layout, topology,
and prefill settings that change the result. The catalog can index hashes
at the saved page boundaries. Editing a document or changing a tool schema
can still hit the longest earlier boundary with identical tokens. Contents
after the first changed token must run as prefill. Intermediate snapshots
need their own recurrent state, even if the disk layout shares their K/V
pages with a longer entry.

Keep curated disk entries without a time-to-live, and skip incompatible
entries on lookup. Set a disk quota and report when a new entry exceeds it.
Reserve GPU residency for the active requests and let the existing cache
evict restored entries in the usual way. Limit persistence to approved
system and workspace context. The tensor files encode that context and
should be treated as private workspace data.

### Storage measurements on the RX 6800 host

The live `/v1/cache/status` reports 7,644 bytes per KV token, including draft
KV and QSA index data, and 115,642,376 bytes per recurrent state slot. The
sizes below estimate one terminal snapshot. Direct I/O timed uncompressed
sequential reads from a separate temporary synthetic file on the same ext4
volume as the server's home directory. Three reads per size, using 4 MiB
buffers with `O_DIRECT` after a synchronized write.

| prefix tokens | estimated MiB | direct read median |
|---:|---:|---:|
| 1,472 | 121.0 | 32.18 ms |
| 6,592 | 158.3 | 40.39 ms |
| 32,768 | 349.2 | 85.42 ms |
| 65,536 | 588.0 | 148.63 ms |
| 98,304 | 826.9 | 195.62 ms |

Restore latency also includes validation, host-to-device copying, page
scatter, and replay of the remaining prompt. The first end-to-end check
should export an aligned Pi fixture, start a fresh server, restore at
different physical IDs, and compare its continuation with both cold
prefill and an in-memory hit. Repeat with MTP depth 3 to cover draft KV,
and replay after evicting and reloading the entry. Include a near-match
case (changed tool or context document) to prove it falls back at the right
boundary. Start with one long entry plus a short fallback per active
harness/workspace, then measure hit rates before adding more checkpoints.

The server's context limit still includes the saved tokens. A 64k prefix
on the current 131,072-token configuration leaves roughly 64k for the
session and output. Extra context still affects decode attention and
model behavior. Choose the long prefix based on tasks where those docs
or examples improve the result.

### Harness-only implementation

The opt-in disk cache accepts a local GGUF hybrid QSA model on one GPU
(any `--max-running-requests` since 2026-11-28; it was 1 only before), including the in-tree GPU MTP path.
The scheduler only records an aligned warmup whose token count and hash
were registered in `seeds.json`. Regular prompts can read matching
snapshots. Project content stays outside the disk cache.

1. Create an owner-only directory for the cache. Render a first-turn harness
   fixture with `benchmarks/bench_prefix_warm.py --prime-only --register-only`
   using the URL, checkpoint and page size from the example above. Redirect
   the JSON output to `seeds.json` in that directory. The registration stores
   a hash and token count. Combine the JSON arrays to register multiple
   harnesses.
2. Start the server with `FT_DURABLE_PREFIX_DIR` set to that directory and
   `FT_DURABLE_PREFIX_REVISION` set to an identifier for the server build.
   Change the revision when the model kernels or prefill implementation
   change. Checkpoint file identity, runtime settings and GPU/software
   versions also participate in compatibility. The default quota is 4 GiB
   across all compatibility directories, overridable with
   `FT_DURABLE_PREFIX_MAX_BYTES`.
3. Send the registered warmups with `--prime-only`. On a first write, the
   server prefills from token zero with the runtime expert bias and route
   skipping disabled for every chunk. It preserves the checkpoint's own
   routing. The one-token completion lets the scheduler finish the request
   and save the snapshot just before the lookahead token.

Each registered prefix has a separate radix branch so an approximate
in-memory prefix cannot supply state for its snapshot. Later requests can
reuse the saved prefix from memory or restore it from disk at admission.
The uncached suffix follows the serving configuration's routing policy.

Files have no time-based expiration. When the quota is full the server
declines new writes. The launcher reads registrations at startup. Restores
validate the tensor layout and checksum, then publish the radix node after
the GPU copies finish. MTP uses a lookahead-aware radix key when this mode
is enabled. Keep the directory private to the account that runs inference.

A possible project tier can admit only repeat matches and evict by
frequency under a separate quota. That policy can reuse the same payload
format while keeping the registered harness snapshots pinned.

The isolated RX 7900 XTX restart check used Flash-Next IQ1_M, TurboQuant
4-bit KV, GPU MTP depth 3, `FT_ROUTE_BIAS_PREFILL=0.8`, and
`FT_ROUTE_SKIP=0.12`. The Pi warmup crossed a 1,472-token chunk boundary
with one lookahead token in the final chunk. The 121 MiB snapshot restored
all 1,472 tokens into a fresh process with different GPU cache capacities.
The in-memory and disk hits produced the same 32-token greedy continuation.

### Rollout on the live Flash-Next server (2026-11-17)

Enabled by default in `~/fn-lan-serve.sh` on the bench host (`DURABLE=0` turns it off). Four prefixes, built from first-turn requests
captured from the real clients (pi, opencode, Claude Code, Codex CLI) with isolated configs and no project files, each captured three
times with a different working directory and prompt, then cut at the last page boundary the three share
(`benchmarks/harness_prefixes.py`):

| harness | API | prompt | registered prefix | file |
|---|---|---:|---:|---:|
| pi | chat completions | 1.5k | 1,472 | 121 MiB |
| opencode | chat completions | 5.5k | 5,376 | 149 MiB |
| Claude Code | messages | 18.4k | 14,912 | 219 MiB |
| Codex CLI | responses | 6.6k | 5,696 | 152 MiB |

642 MiB in `~/ft-durable-prefix` (quota 4 GiB), revision `88a0df5-dp1`. After each server start `benchmarks/fn_prime_prefixes.py`
sends the four raw prefixes: the first time they prefill with exact routing and are saved (3.0 / 9.2 / 25.7 / 9.6 s), afterwards each
restores from disk in 0.4-0.5 s. Replaying each captured request (different directory and prompt from the registered ones) on a restarted
server: cached tokens 1,472 / 5,376 / 14,912 / 5,696; time to the 4-token reply 0.8 / 1.7 / 6.3 / about 4-7 s (Codex includes a 77-token
reasoning reply), against about 2.7 / 9+ / 26+ / 10 s cold. What does not match the registered boundary re-prefills: a harness config with
other tools, skills, MCP servers, context files or flags renders different leading tokens (Claude Code without
`--exclude-dynamic-system-prompt-sections` puts the working directory and environment in the system prompt, which ends the shared part earlier).

**Pi launched by T3 Code (2026-11-18).** T3 adds ~55 MCP tool schemas (`mcp__t3-code__*`) to Pi's four built-in tools, which the chat template
renders at the top of the system turn, so the 18k-token request shared only 737 tokens with the plain Pi prefix and re-prefilled in 36 s. The request
was rebuilt from Pi's saved session (it tokenizes to exactly the 18,037 tokens the server prefilled) and registered as `pi-t3`: 16,960 tokens
(245 MiB), cut where the three variants' working directory (`<cwd>`, after the tools and docs) and prompt start to differ. Replaying it with other
working directories and prompts: 16,960 cached, 1,051-1,078 new tokens, 3.2-3.5 s. The prefix holds as long as T3's tool schemas do; a T3 update
that changes them needs `harness_prefixes.py` again.

**Pi prefixes regenerated (2026-11-27)** for the bash default-timeout extension (`benchmarks/pi_attempts/bash_timeout.ts`, which
changes the bash tool's `timeout` description). Fixtures: plain Pi 1.6.1 requests captured with a local endpoint that records the
body and answers 400, and `pi-t3` rebuilt from the newest T3-launched Pi session (system = the session's `sections` joined by blank
lines, tools = `toolsAdded`; this reproduces a captured request exactly), bash tool swapped for the extension's. Pi's `<docs>`
section names its install path (`~/.pi/agent/install/releases/<version>/...`, `/opt/pi/...` in the attempt containers), so one
fixture per harness uses a different path and the shared part ends at `<docs>`: `pi` 1,153 tokens (also matched by the attempts
runner's Pi 1.5.2), `pi-t3` 18,177 (T3 now sends 84 tools). Neither breaks on a Pi update. The previous registration had
not been saving since the last restart: stale fingerprint directories filled the 4 GiB quota ("Durable prefix disk quota
reached"); deleting them and restarting saved all five entries (882 MiB). First attempt request after the restart: 1,152 cached
tokens. Fixtures and the capture/rebuild helpers are kept on the 6800 in `~/ft-durable-prefix-fixtures/`.
