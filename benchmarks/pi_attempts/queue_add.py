"""Merge new task lines into BASE/tasks.jsonl, interleaved (one new task every EVERY positions) starting just past the
tasks that already have attempts, so new tasks come up soon without starving the rest. The runner re-reads the file.

Usage: queue_add.py BASE NEW.jsonl [NEW2.jsonl ...] [--every 3]
"""
import argparse
import json
import sqlite3
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("base")
p.add_argument("new", nargs="+")
p.add_argument("--every", type=int, default=3)
a = p.parse_args()
base = Path(a.base)
cur = [json.loads(l) for l in open(base / "tasks.jsonl") if l.strip()]
have = {t["instance_id"] for t in cur}
new = []
for f in a.new:
    for l in open(f):
        if l.strip():
            t = json.loads(l)
            if t["instance_id"] not in have:
                have.add(t["instance_id"])
                new.append(t)
started = {r[0] for r in sqlite3.connect(base / "attempts.db").execute("SELECT DISTINCT instance_id FROM attempts")}
oracled = {r[0] for r in sqlite3.connect(base / "attempts.db").execute("SELECT instance_id FROM tasks WHERE oracle IS NOT NULL")}
frontier = max([i for i, t in enumerate(cur) if t["instance_id"] in started | oracled] or [-1]) + 1
out, rest = cur[:frontier], cur[frontier:]
while rest or new:
    for _ in range(a.every):
        if rest:
            out.append(rest.pop(0))
    if new:
        out.append(new.pop(0))
tmp = base / "tasks.jsonl.tmp"
tmp.write_text("".join(json.dumps(t) + "\n" for t in out))
tmp.replace(base / "tasks.jsonl")
print(f"{len(out)} tasks, frontier at {frontier}")
