"""Summarize the attempts database: oracle results, attempts per language and server, solve rates, timing.

Usage: status.py BASE
"""
import sqlite3
import sys
import time

c = sqlite3.connect(f"{sys.argv[1]}/attempts.db")
q = lambda s, a=(): c.execute(s, a).fetchall()  # noqa: E731
print(time.strftime("%Y-%m-%d %H:%M"), "status")
print("oracle:", dict(q("SELECT COALESCE(oracle,'pending'), COUNT(*) FROM tasks GROUP BY 1")))
print("attempts by status:", dict(q("SELECT status, COUNT(*) FROM attempts GROUP BY 1")))
print("\nlanguage  split  attempts solved  rate  tasks>=1  median_agent_min  timeouts")
for lang, split, n, solved, tasks_ok, timeouts in q("""
    SELECT t.language, t.split, COUNT(*), SUM(a.reward), COUNT(DISTINCT CASE WHEN a.reward=1 THEN a.instance_id END), SUM(a.timed_out)
    FROM attempts a JOIN tasks t USING(instance_id) WHERE a.status='done' GROUP BY 1, 2 ORDER BY 1, 2"""):
    mins = [r[0] / 60 for r in q("SELECT agent_secs FROM attempts a JOIN tasks t USING(instance_id) WHERE a.status='done' "
                                  "AND t.language=? AND t.split=? ORDER BY agent_secs", (lang, split))]
    print(f"{lang:8} {split:6} {n:8} {solved or 0:6} {100 * (solved or 0) / n:5.0f}% {tasks_ok:8} {mins[len(mins) // 2]:17.1f} {timeouts:9}")
print("\nserver  attempts solved  mean_turns  mean_out_tok  per_hour(last 6h)")
for srv, n, solved, turns, out in q("SELECT server, COUNT(*), SUM(reward), AVG(turns), AVG(output_tokens) FROM attempts "
                                    "WHERE status='done' GROUP BY 1"):
    recent = q("SELECT COUNT(*) FROM attempts WHERE status='done' AND server=? AND finished > ?", (srv, time.time() - 6 * 3600))[0][0]
    print(f"{srv:7} {n:8} {solved or 0:6} {turns or 0:11.1f} {out or 0:13.0f} {recent / 6:10.1f}")
errs = q("SELECT instance_id, server, substr(error, -120) FROM attempts WHERE status='error' ORDER BY id DESC LIMIT 5")
if errs:
    print("\nrecent errors:")
    for e in errs:
        print("  ", *e)
