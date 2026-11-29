## Live default (2026-11-28)

The 6800 server now runs `--max-running-requests 2 --cuda-graph-max-bs 2` with `FREETOKEN_SPEC_DEPTH_BY_BATCH=3,1`
(`fn-lan-serve.sh` defaults; `RUNNING=1 DEPTH_BY_BATCH=` gives the old setup). Durable prefixes used to refuse more than
one running request. Nothing in them depended on it: each request exports its own pages and state slot, and a restore
writes into newly allocated pages. The one gap was the exact-routing switch for a seed prefill, which only looked at
the first request of a prefill batch, so it now covers any seed in the batch. All six prefixes saved and restored at
batch 2. Smoke test on the live server: one request 50-59 tok/s, QA 43/44 on both concurrent streams.

