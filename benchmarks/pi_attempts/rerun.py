"""Rerun a fixed list of tasks once each on one server, outside the runner's queue (e.g. to check a harness change on
the tasks it targets). Each attempt goes into attempts.db with the server's policy plus " TAG".

Picks, unless --ids names a JSON list in BASE: --low-turn-timeouts N takes the N most recent done attempts that hit the
agent time limit in under 40 turns (one per task), the pattern of a bash call that never returned. The chosen ids are
saved to BASE/rerun-TAG.json and reused, so the run resumes. --parallel N runs N attempts at once on the server (it
must allow that many running requests). Keep the runner's slot for this server at 0; touch STOP_RERUN in BASE to stop
after the running attempts.

--policy replaces the server's policy label (another model on that server); --expect-model SUBSTR holds every attempt
until the server's /v1/models root path contains SUBSTR, so a watchdog restart onto the usual model never runs under it.

Usage: rerun.py BASE --tag hungretry [--server rx6800] [--parallel 1] [--ids FILE.json | --low-turn-timeouts 15]
       [--policy LABEL] [--expect-model SUBSTR] [--agent-timeout SECS] [--thinking LEVEL]

--agent-timeout raises or lowers the agent's wall-clock limit, e.g. to give a slower server arm the same token budget.
--thinking sets Pi's thinking level (default: the runner's "medium"; BASE/pi-models.json maps it to the request's
reasoning_effort, e.g. "xhigh" stays "xhigh").
"""
import argparse
import json
import threading
import time
import urllib.request
from pathlib import Path

import runner


def low_turn_timeouts(db, n):
    rows = db.q("SELECT instance_id FROM attempts WHERE status='done' AND timed_out AND turns < 40 "
                "AND policy LIKE 'hybrid%' ORDER BY id DESC")
    ids = []
    for (tid,) in rows:
        if tid not in ids:
            ids.append(tid)
    return ids[:n]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("base")
    p.add_argument("--tag", required=True)
    p.add_argument("--server", default="rx6800")
    p.add_argument("--ids", default="")
    p.add_argument("--low-turn-timeouts", type=int, default=15)
    p.add_argument("--parallel", type=int, default=1)
    p.add_argument("--policy", default="")
    p.add_argument("--expect-model", default="")
    p.add_argument("--agent-timeout", type=int, default=0, help="seconds an agent may run (default: runner.AGENT_TIMEOUT)")
    p.add_argument("--thinking", default="", choices=["", "off", "minimal", "low", "medium", "high", "xhigh"],
                   help="Pi's --thinking level (default: the runner's)")
    a = p.parse_args()
    if a.agent_timeout:
        runner.AGENT_TIMEOUT = a.agent_timeout
    if a.thinking:
        runner.PI_ARGS[runner.PI_ARGS.index("--thinking") + 1] = a.thinking
    base = Path(a.base)
    runner.ARGS = argparse.Namespace(attempts=1)
    db = runner.DB(base / "attempts.db")
    tasks = {t["instance_id"]: t for t in runner.load_tasks(base, db)}
    cfg = runner.SERVERS[a.server]
    chosen = base / f"rerun-{a.tag}.json"
    if chosen.exists():
        ids = json.loads(chosen.read_text())
    else:
        ids = json.loads((base / a.ids).read_text()) if a.ids else low_turn_timeouts(db, a.low_turn_timeouts)
        chosen.write_text(json.dumps(ids))
    label = f"{a.policy or cfg['policy']} {a.tag}"
    runner.log(f"rerun {len(ids)} tasks on {a.server} as '{label}', {a.parallel} at a time")
    images = runner.Images(db)
    db.q("UPDATE attempts SET status='interrupted' WHERE status='running' AND policy=?", (label,))
    stop = base / "STOP_RERUN"

    def finished(tid):
        return db.q("SELECT COUNT(*) FROM attempts WHERE instance_id=? AND policy=? AND status='done'", (tid, label), one=True)[0] > 0

    def tries(tid):
        return db.q("SELECT COUNT(*) FROM attempts WHERE instance_id=? AND policy=?", (tid, label), one=True)[0]

    def right_model():
        if not a.expect_model:
            return True
        try:
            with urllib.request.urlopen(f"http://{cfg['host']}:{cfg['port']}/v1/models", timeout=15) as r:
                roots = [m.get("root", "") for m in json.load(r).get("data", [])]
        except Exception:
            return False
        ok = any(a.expect_model in root for root in roots)
        if not ok:
            runner.log(f"rerun waits: {a.server} serves {roots}, not {a.expect_model!r}")
        return ok

    def stopped():
        return stop.exists() or (base / "STOP").exists()

    def run(i, tid):
        """One task until it has a done attempt (3 tries at most); False when told to stop."""
        task = tasks[tid]
        while not finished(tid) and tries(tid) < 3:
            while not stopped() and ((base / f"hold-{a.server}").exists() or not runner.server_up(cfg) or not right_model()):
                time.sleep(60)
            if stopped():
                return False
            images.acquire(task["image"])
            try:
                runner.attempt(task, a.server, base, images, db, policy=label)
            finally:
                images.release(task["image"], done=True)
        runner.log(f"rerun {i + 1}/{len(ids)} finished: {tid}")
        return True

    queue, qlock = list(enumerate(ids)), threading.Lock()

    def worker():
        while True:
            with qlock:
                if not queue:
                    return
                i, tid = queue.pop(0)
            if not run(i, tid):
                return

    threads = [threading.Thread(target=worker) for _ in range(a.parallel)]
    for th in threads:
        th.start()
        time.sleep(5)  # stagger the first image pulls and container starts
    for th in threads:
        th.join()
    if stopped():
        return
    runner.log("rerun finished")


if __name__ == "__main__":
    main()
