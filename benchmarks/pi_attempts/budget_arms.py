"""Thinking-budget arms: each task once per arm on one server, the arms of a task back to back in rotating order.

Needs a server that honors a request's thinking_budget (FREETOKEN_THINKING_BUDGET set far above any turn). Pi sends the
budget with every request of the arm (models.json samplingParamsByThinkingLevel); arm 0 sends none (the control).
Each attempt goes into attempts.db with "thinkbudgetN" or "thinkbudget-control" in its policy.

Tasks: solved train tasks, the same number per language, drawn with a fixed seed among those whose first pass used 4-30k
thinking tokens on the hybrid with no turn cut at the 16,000-token cap. They are picked for having passed once, so only compare
the arms with each other, never with the old attempts. Resumable: an arm with a done attempt is skipped. Keep the runner's
slot for this server at 0; touch STOP_BUDGET in BASE to stop after the running attempt.

Usage: budget_arms.py BASE [--server rx6800] [--arms 0,1000,500] [--per-language 6] [--exclude budget-arms-tasks-6.json] [--list]
--exclude draws a fresh set that leaves out the tasks of earlier lists, e.g. for a second server.
"""
import argparse
import json
import random
import time
from pathlib import Path

import runner


def thinking_tokens(session):
    """Output tokens spent thinking (a turn's output split by characters) and whether any turn hit the token cap."""
    total, capped = 0.0, False
    for line in open(session, errors="replace"):
        d = json.loads(line)
        m = d.get("message") or {}
        if d.get("type") != "message" or m.get("role") != "assistant":
            continue
        th = other = 0
        for c in m.get("content", []):
            th += len(c.get("thinking") or "")
            other += len(c.get("text") or "") + len("".join(map(str, (c.get("arguments") or {}).values())))
        total += ((m.get("usage") or {}).get("output") or 0) * th / max(1, th + other)
        capped |= m.get("stopReason") in ("length", "error")
    return total, capped


def pick(db, base, per_language, exclude=()):
    rows = db.q("SELECT a.instance_id, t.language, a.artifacts, a.timed_out FROM attempts a JOIN tasks t USING(instance_id) WHERE "
                "a.status='done' AND a.reward=1 AND t.split='train' AND a.policy LIKE 'hybrid%' AND a.policy NOT LIKE '%thinkbudget%' "
                "ORDER BY a.id")
    pools, seen = {}, set()
    for tid, lang, art, timed_out in rows:
        if tid in seen or tid in exclude or timed_out or not (Path(art) / "session.jsonl").exists():
            continue
        seen.add(tid)
        th, capped = thinking_tokens(Path(art) / "session.jsonl")
        if not capped and 4000 <= th <= 30000:
            pools.setdefault(lang, []).append(tid)
    rng = random.Random(20261125)
    chosen = {}
    for k in sorted(pools):
        ids = sorted(pools[k])
        rng.shuffle(ids)
        chosen[k] = ids[:per_language]
    return [t for group in zip(*chosen.values()) for t in group], {k: len(v) for k, v in pools.items()}


def models_json(base, budget):
    d = json.loads((base / "pi-models.json").read_text())
    if budget:
        m = d["providers"]["flash-next"]["models"][0]
        m.setdefault("samplingParamsByThinkingLevel", {})["medium"] = {"thinking_budget": budget}
    return json.dumps(d)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("base")
    p.add_argument("--server", default="rx6800")
    p.add_argument("--arms", default="0,1000,500")
    p.add_argument("--per-language", type=int, default=6)
    p.add_argument("--exclude", default="", help="task lists (JSON files in BASE, comma-separated) whose tasks to leave out")
    p.add_argument("--list", action="store_true")
    a = p.parse_args()
    base = Path(a.base)
    arms = [int(x) for x in a.arms.split(",")]
    runner.ARGS = argparse.Namespace(attempts=1)
    db = runner.DB(base / "attempts.db")
    tasks = {t["instance_id"]: t for t in runner.load_tasks(base, db)}
    cfg = runner.SERVERS[a.server]
    excluded = [f for f in a.exclude.split(",") if f]
    exclude = {t for f in excluded for t in json.loads((base / f).read_text())}
    chosen_file = base / (f"budget-arms-tasks-{a.per_language}" + "".join(f"-not-{Path(f).stem}" for f in excluded) + ".json")
    if chosen_file.exists():  # the pool grows with new attempts: keep the first draw
        ids = json.loads(chosen_file.read_text())
    else:
        ids, sizes = pick(db, base, a.per_language, exclude)
        chosen_file.write_text(json.dumps(ids))
        runner.log(f"pools {sizes}")
    runner.log(f"{len(ids)} tasks x arms {arms} on {a.server}")
    if a.list:
        print("\n".join(ids))
        return
    images = runner.Images(db)
    label = {b: cfg["policy"] + (f" thinkbudget{b}" if b else " thinkbudget-control") for b in arms}

    def finished(tid, b):
        return db.q("SELECT COUNT(*) FROM attempts WHERE instance_id=? AND policy=? AND status='done'", (tid, label[b]), one=True)[0] > 0

    def tries(tid, b):
        return db.q("SELECT COUNT(*) FROM attempts WHERE instance_id=? AND policy=?", (tid, label[b]), one=True)[0]

    stop = base / "STOP_BUDGET"
    for b in arms:  # this server's arms only: another server may be running its own
        db.q("UPDATE attempts SET status='interrupted' WHERE status='running' AND policy=?", (label[b],))
    for i, tid in enumerate(ids):
        order = arms[i % len(arms):] + arms[:i % len(arms)]
        todo = [b for b in order if not finished(tid, b)]
        if not todo:
            continue
        task = tasks[tid]
        images.acquire(task["image"])  # kept across the arms
        try:
            for b in todo:
                while not finished(tid, b) and tries(tid, b) < 3:
                    while not stop.exists() and not (base / "STOP").exists() and (
                            (base / f"hold-{a.server}").exists() or not runner.server_up(cfg)):
                        time.sleep(60)
                    if stop.exists() or (base / "STOP").exists():
                        return
                    runner.attempt(task, a.server, base, images, db, policy=label[b], models=models_json(base, b))
        finally:
            images.release(task["image"], done=True)
        runner.log(f"task {i + 1}/{len(ids)} finished: {tid}")
    runner.log("all arms finished")


if __name__ == "__main__":
    main()
