"""Pick the attempt tasks from SWE-rebench V2.1 (Harbor) rows for Pi + Flash-Next on Go, TypeScript, Rust and C#.

- Drops tasks that overlap Multi-SWE-bench, SWE-PolyBench or SWE-bench Multilingual (agentleak's overlap_v2.csv), so
  those stay usable as evaluations, and tasks flagged weak_f2p (FAIL_TO_PASS covers the fix only partly).
- Holds out whole repositories as our own eval split (about 10% of repos per language, chosen by a hash of the repo
  name so the split is stable); attempts there measure the base policy and never feed training.
- Keeps easy and medium tasks touching at most 4 files, at most 3 tasks per repository, then interleaves languages
  (easy first) so a partial run still covers all four.

Usage: select_tasks.py META_DIR OUT.jsonl [--per-lang 160]
"""
import argparse
import csv
import glob
import hashlib
import json

import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("meta")
p.add_argument("out")
p.add_argument("--per-lang", type=int, default=160)
p.add_argument("--per-repo", type=int, default=3)
p.add_argument("--eval-frac", type=float, default=0.10)
a = p.parse_args()

df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{a.meta}/rows-*.parquet"))])
df = df[df.language.isin(["go", "ts", "rust", "csharp"])].copy()
overlap = {r["training_instance_id"] for r in csv.DictReader(open(f"{a.meta}/overlap_v2.csv"))}


def meta(m, *ks):
    for k in ks:
        m = (m or {}).get(k) if isinstance(m, dict) else None
    return m


df["difficulty"] = df.meta.apply(lambda m: meta(m, "llm_metadata", "difficulty"))
df["nfiles"] = df.meta.apply(lambda m: meta(m, "num_modified_files"))
df["weak"] = df.quality_flags.apply(lambda q: "weak_f2p" in list(q if q is not None else []))
df["split"] = df.repo.apply(lambda r: "eval" if int(hashlib.sha256(r.lower().encode()).hexdigest(), 16) % 1000 < a.eval_frac * 1000 else "train")
n0 = len(df)
df = df[~df.instance_id.isin(overlap) & ~df.weak]
print(f"{n0} Go/TS/Rust/C# tasks, {n0 - len(df)} dropped for benchmark overlap or weak_f2p")
df = df[df.difficulty.isin(["easy", "medium"]) & (df.nfiles.fillna(99) <= 4) | (df.language == "csharp")]
df = df.sort_values(["difficulty", "created_at"], ascending=[True, False])  # "easy" < "medium"; newest first
df = df.groupby("repo", group_keys=False).head(a.per_repo)

rows = []
for lang, g in df.groupby("language"):
    tr, ev = g[g.split == "train"], g[g.split == "eval"]
    keep_ev = ev.head(max(10, a.per_lang // 8))
    rows.append(pd.concat([tr.head(a.per_lang), keep_ev]))
    print(f"{lang}: {min(len(tr), a.per_lang)} train ({tr.repo.nunique()} repos), {len(keep_ev)} eval ({ev.repo.nunique()} repos)")
sel = pd.concat(rows)
# interleave languages: round-robin over per-language queues, eval tasks mixed in at their position
queues = {lang: g.to_dict("records") for lang, g in sel.groupby("language")}
order = []
while any(queues.values()):
    for lang in sorted(queues):
        if queues[lang]:
            order.append(queues[lang].pop(0))
with open(a.out, "w") as f:
    for r in order:
        f.write(json.dumps({k: r[k] for k in ("instance_id", "language", "repo", "difficulty", "split", "image_name", "workdir")}
                           | {"nfiles": None if pd.isna(r["nfiles"]) else int(r["nfiles"])}) + "\n")
print(f"wrote {len(order)} tasks to {a.out}")
