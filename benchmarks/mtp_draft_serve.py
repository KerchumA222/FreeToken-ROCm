import hashlib, json, os, random, re, runpy, signal, statistics, subprocess, sys, time, urllib.request
def mtp_counters(text):
    """``(verify steps, accepted drafts)`` from each cumulative ``MTP:`` line the server printed (every 256 steps). The accepted
    count comes from the acceptance fraction and the draft depth (``tokens per step = 1 + acceptance * depth``)."""
    out = []
    for m in re.finditer(r'MTP: (\d+) verify steps, ([\d.]+) of drafts accepted, ([\d.]+) tokens per step', text):
        rounds, acc, tps = int(m.group(1)), float(m.group(2)), float(m.group(3))
        depth = round((tps - 1) / acc) if acc else 0
        out.append((rounds, acc * depth * rounds))
    return out


def phase_tokens_per_step(before, after):
    """Tokens per verify step of the requests between two reads of the server log: the difference of the cumulative counters.
    A phase that printed fewer than two lines of its own has no estimate."""
    new = after[len(before):]
    points = ([before[-1]] if before else []) + new
    if len(points) < 2 or points[-1][0] == points[0][0]:
        return None
    return 1 + (points[-1][1] - points[0][1]) / (points[-1][0] - points[0][0])


