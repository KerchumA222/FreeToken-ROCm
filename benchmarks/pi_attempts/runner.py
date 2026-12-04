"""Collect Pi + Flash-Next attempts on Harbor tasks into a SQLite database.

Each task is first checked with its reference patch (the "oracle"), so broken environments never reach the model.
Attempts then run Pi (non-interactive, JSON events) inside the task's own image with ``--network=none``; a host gateway
(gateway.py) gives the container one Unix socket to its model server and one to a registry-only HTTP proxy. After Pi
exits (or hits the wall-clock limit) the Harbor verifier runs in the same container and its reward is recorded with
the Pi session (system prompt, tools, every message), the event stream, the final diff and the verifier logs.

Restartable: unfinished attempts from a previous run are marked interrupted and retried; leftover att-* containers are
removed. Stop with SIGTERM/SIGINT (finishes nothing, cleans its containers) or touch STOP in the base directory to stop
taking new work after the running attempts finish.

Agents per server: BASE/slots (lines "rx6800 1"), re-read before each pick, up to the server's thread count; else the
SERVERS default. A worker above the current count finishes its attempt and then idles.

A server takes no new attempts while BASE/hold-<server> exists. The runner writes it after 2 attempts in a row that end
in a model error; watchdog.sh writes it when the GPU is lost or the server stops generating. Remove it once fixed. An
attempt whose model calls all failed (no output at all) is recorded as superseded, so its task is tried again.

Usage: runner.py BASE [--attempts 2] [--servers rx6800,rx7900] [--oracle-workers 1]
"""
import argparse
import fcntl
import gzip
import json
import os
import shutil
import signal
import sqlite3
import subprocess
import threading
import time
import urllib.request
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODE = "/home/ajkerchum/.nvm/versions/node/v24.3.0"
PI_RELEASE = "/home/ajkerchum/attempts/pi-release-1.5.2"  # own copy: the Pi updater prunes old releases from ~/.pi (1.5.2 went at 1.6.1, 2026-11-26 14:26)
PYG = "/home/ajkerchum/.local/share/uv/python/cpython-3.13-linux-x86_64-gnu"

BASH_TIMEOUT = 120  # default seconds for a bash call that sets none (bash_timeout.ts), in the policy label
SERVERS = {
    # the live 6800 serves Qwen4-35B-A3B since 2026-12-04 (before: "twobank(Coder dense+Coder experts Q2_0+other 256 IQ1_M gate/up)
    # margin1.5 skip0.1 t0.6 mtp3 ...", and "hybrid(Coder dense+Q2_0 experts) skip0.1 ..." before 2026-12-02); Pi still asks for
    # the model as qwen3.8-flash-next, which the server does not check
    # from 2026-12-04 ~13:00 the server default temperature is Qwen4's recommended 1.0 (was 0.6) and BASE/pi-models.json declares
    # a 262144 context window (was 131072: Pi compacted at ~114k) and 32768 max tokens per response (was 16000)
    "rx6800": dict(host="192.168.1.61", port=8000, slots=2,
                   policy=f"qwen4(35B-A3B unsloth UD-Q4_K_XL, all experts pinned) skip0.1 t1.0 mtp2,1 ctx262k piwin262k maxtok32k loopstop256 bashto{BASH_TIMEOUT} @rx6800 live server"),  # agents: 2 until 2026-11-21 ~17:00, then 1 (BASE/slots)
    "rx7900": dict(host="127.0.0.1", port=8118, slots=1,
                   policy=f"hybrid(Coder dense+Q2_0 experts) skip0.1 t0.6 mtp3 ctx262k loopstop256 bashto{BASH_TIMEOUT} @rx7900 (ft-local-head)"),
}
PI_ARGS = ["-p", "--mode", "json", "--model", "flash-next/qwen3.8-flash-next", "--thinking", "medium", "--offline",
           "--no-skills", "--no-prompt-templates", "--no-themes", "--approve", "-e", "/opt/att/bash_timeout.ts"]
AGENT_TIMEOUT = 1800
VERIFY_TIMEOUT = 2500
BASE_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
PROXY_ENV = {k: "http://127.0.0.1:3128" for k in ("HTTPS_PROXY", "HTTP_PROXY", "https_proxy", "http_proxy")} | {
    "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost"}

stop_event = threading.Event()
db_lock = threading.Lock()


def log(msg):
    print(time.strftime("%m-%d %H:%M:%S"), msg, flush=True)


def sh(args, timeout=None, check=False, **kw):
    return subprocess.run(args, capture_output=True, text=True, errors="replace", timeout=timeout, check=check, **kw)


class DB:
    def __init__(self, path):
        self.c = sqlite3.connect(path, check_same_thread=False, timeout=60)
        self.c.execute("PRAGMA journal_mode=WAL")
        self.c.executescript("""
        CREATE TABLE IF NOT EXISTS tasks(instance_id TEXT PRIMARY KEY, ord INTEGER, language TEXT, repo TEXT, difficulty TEXT,
          split TEXT, image TEXT, workdir TEXT, nfiles INTEGER, oracle TEXT, oracle_secs REAL, oracle_note TEXT);
        CREATE TABLE IF NOT EXISTS attempts(id INTEGER PRIMARY KEY AUTOINCREMENT, instance_id TEXT, server TEXT, policy TEXT,
          status TEXT, started REAL, finished REAL, agent_secs REAL, verify_secs REAL, pi_exit INTEGER, timed_out INTEGER,
          reward INTEGER, turns INTEGER, tool_calls INTEGER, tool_errors INTEGER, input_tokens INTEGER, output_tokens INTEGER,
          max_context INTEGER, stop_reason TEXT, patch_bytes INTEGER, proxy_denied INTEGER, artifacts TEXT, error TEXT);
        """)

    def q(self, sql, args=(), one=False):
        with db_lock:
            cur = self.c.execute(sql, args)
            rows = cur.fetchall()
            self.c.commit()
        return (rows[0] if rows else None) if one else rows


# ---------------------------------------------------------------- images
class Images:
    """Pulls on demand, one pull per image at a time; removes an image when no task still needs it."""

    def __init__(self, db):
        self.db = db
        self.locks = {}
        self.users = {}
        self.mu = threading.Lock()

    def acquire(self, image):
        with self.mu:
            lock = self.locks.setdefault(image, threading.Lock())
            self.users[image] = self.users.get(image, 0) + 1
        with lock:
            if sh(["podman", "image", "exists", image]).returncode != 0:
                for i in range(3):
                    r = sh(["podman", "pull", "-q", image], timeout=1800)
                    if r.returncode == 0:
                        break
                    log(f"pull failed ({i + 1}/3) {image}: {r.stderr.strip()[-200:]}")
                    time.sleep(30)
                else:
                    self.release(image)
                    raise RuntimeError(f"pull failed: {image}")

    def release(self, image, done=False):
        with self.mu:
            self.users[image] = self.users.get(image, 1) - 1
            idle = self.users[image] <= 0
        if idle and done and not image.startswith("localhost/"):  # locally built bases are shared by many tasks
            sh(["podman", "rmi", "-f", image], timeout=300)


# ---------------------------------------------------------------- containers
CPUS = 6  # per container: a block of this many CPUs, and the CPU count tools see


def pin_cpus(base, name):
    """Pin this thread to a free block of CPUS host CPUs. Every podman call the thread makes inherits it, and so do the
    processes those calls start in the container, so nproc and Node's availableParallelism see CPUS. Rootless podman has
    no cpuset controller here, so --cpuset-cpus is not an option; --cpus alone left tools seeing all host CPUs (jest
    started 31 workers in a 4 GB container and thrashed). Blocks are shared across processes through BASE/cpusets."""
    d = base / "cpusets"
    d.mkdir(exist_ok=True)
    blocks = [range(i, i + CPUS) for i in range(0, os.cpu_count() - CPUS + 1, CPUS)]
    with open(d / ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        live = set(sh(["podman", "ps", "-a", "--format", "{{.Names}}"], timeout=120).stdout.split())
        used = set()
        for f in d.glob("[!.]*"):
            if f.name in live or time.time() - f.stat().st_mtime < 900:  # a fresh file's container may not exist yet
                used.add(int(f.read_text()))
            else:
                f.unlink()
        i = next((i for i in range(len(blocks)) if i not in used), 0)
        (d / name).write_text(str(i))
    os.sched_setaffinity(0, blocks[i])


def cpu_view(base):
    """Files mounted over /proc/stat, /proc/cpuinfo and /sys/devices/system/cpu/online that show CPUS CPUs, for tools
    that count CPUs there rather than by affinity (os.cpus() in older Node, which jest 26 uses; os.cpu_count())."""
    d = base / f"cpuview{CPUS}"
    if not (d / "online").exists():
        d.mkdir(exist_ok=True)
        stat = Path("/proc/stat").read_text().splitlines()
        (d / "stat").write_text("\n".join(l for l in stat if not (l[:3] == "cpu" and l[3:4].isdigit() and int(l.split()[0][3:]) >= CPUS)) + "\n")
        (d / "cpuinfo").write_text("\n\n".join(Path("/proc/cpuinfo").read_text().strip().split("\n\n")[:CPUS]) + "\n\n")
        (d / "online").write_text(f"0-{CPUS - 1}\n")
    return ["-v", f"{d / 'stat'}:/proc/stat:ro", "-v", f"{d / 'cpuinfo'}:/proc/cpuinfo:ro",
            "-v", f"{d / 'online'}:/sys/devices/system/cpu/online:ro"]


def start_container(name, task, base, sock, pihome=None):
    pin_cpus(base, name)
    mounts = cpu_view(base) + ["-v", f"{sock}:/run/att", "-v", f"{NODE}:/opt/node:ro", "-v", f"{HERE / 'fwd.js'}:/opt/att/fwd.js:ro",
              "-v", f"{HERE / 'bash_timeout.ts'}:/opt/att/bash_timeout.ts:ro",
              "-v", f"{PYG}:/opt/pyg:ro", "-v", f"{base / 'grader'}:/opt/harbor-grader:ro"]
    if pihome:
        mounts += ["-v", f"{PI_RELEASE}:/opt/pi:ro", "-v", f"{pihome}:/root/.pi/agent"]
    r = sh(["podman", "run", "-d", "--init", "--name", name, "--network=none", "--oom-score-adj=1000", "--memory", "8g", "--memory-swap", "16g",  # 4g/8g until 2026-11-27 13:00
            "--cpus", str(CPUS), "--pids-limit", "4096", *mounts, task["image"], "sleep", "infinity"], timeout=600)
    if r.returncode != 0:
        raise RuntimeError(f"podman run: {r.stderr.strip()[-400:]}")
    sh(["podman", "exec", "-d", name, "/opt/node/bin/node", "/opt/att/fwd.js"], timeout=60)


def exec_env(extra=None):
    env = PROXY_ENV | (extra or {})
    out = []
    for k, v in env.items():
        out += ["-e", f"{k}={v}"]
    return out


def container_path(name):
    r = sh(["podman", "exec", name, "sh", "-c", "echo $PATH"], timeout=60)
    return r.stdout.strip() or BASE_PATH


def run_setup(name, task_dir):
    """Run a task's environment/setup.sh (synthetic tasks apply their bug there) before anyone sees the repository."""
    if (task_dir / "environment" / "setup.sh").exists():
        sh(["podman", "cp", str(task_dir / "environment"), f"{name}:/setup"], timeout=300)
        r = sh(["podman", "exec", name, "bash", "/setup/setup.sh"], timeout=900)
        sh(["podman", "exec", name, "rm", "-rf", "/setup"], timeout=60)
        if r.returncode:
            raise RuntimeError(f"setup.sh failed: {(r.stdout + r.stderr)[-300:]}")


def run_verifier(name, task_dir, rdir):
    sh(["podman", "exec", name, "rm", "-rf", "/tests"], timeout=60)
    sh(["podman", "cp", str(task_dir / "tests"), f"{name}:/tests"], timeout=300)
    t0 = time.time()
    try:
        r = sh(["podman", "exec", *exec_env(), name, "bash", "/tests/test.sh"], timeout=VERIFY_TIMEOUT)
        out = r.stdout + r.stderr
    except subprocess.TimeoutExpired as e:
        out = f"VERIFIER TIMEOUT\n{e.stdout or ''}"
    secs = time.time() - t0
    (rdir / "verifier").mkdir(exist_ok=True)
    (rdir / "verifier" / "test_sh.out").write_text(out[-200000:] if isinstance(out, str) else str(out))
    sh(["podman", "cp", f"{name}:/logs/verifier/.", str(rdir / "verifier")], timeout=300)
    try:
        reward = int((rdir / "verifier" / "reward.txt").read_text().strip() or 0)
    except (FileNotFoundError, ValueError):
        reward = 0
    for f in ("test_output.log",):
        p = rdir / "verifier" / f
        if p.exists() and p.stat().st_size > 2_000_000:  # keep the head and tail of very long logs
            b = p.read_bytes()
            p.write_bytes(b[:500_000] + b"\n...[cut]...\n" + b[-1_000_000:])
    return reward, secs


class Gateway:
    def __init__(self, sock, host, port):
        sock.mkdir(parents=True, exist_ok=True)
        self.p = subprocess.Popen(["python3", str(HERE / "gateway.py"), str(sock), host, str(port)],
                                  stdout=subprocess.DEVNULL, stderr=open(sock.parent / "gateway.err", "w"))
        for _ in range(50):
            if (sock / "proxy.sock").exists():
                break
            time.sleep(0.1)

    def close(self):
        self.p.terminate()
        try:
            self.p.wait(10)
        except subprocess.TimeoutExpired:
            self.p.kill()


def remove_container(name):
    sh(["podman", "rm", "-f", "-t", "5", name], timeout=120)


# ---------------------------------------------------------------- oracle
def oracle(task, base, images, db):
    tdir = base / "harbor" / "tasks" / task["instance_id"]
    rdir = base / "oracle" / task["instance_id"]
    if not (tdir / "tests" / "test.sh").exists():  # task files not downloaded: leave it pending instead of failing it
        log(f"oracle skip {task['instance_id']}: no {tdir}/tests/test.sh")
        return
    shutil.rmtree(rdir, ignore_errors=True)
    rdir.mkdir(parents=True)
    name = f"att-oracle-{uuid.uuid4().hex[:8]}"
    t0 = time.time()
    images.acquire(task["image"])
    gw = Gateway(rdir / "sock", "127.0.0.1", 9)  # no model needed
    try:
        start_container(name, task, base, rdir / "sock")
        run_setup(name, tdir)
        sh(["podman", "cp", str(tdir / "solution"), f"{name}:/solution"], timeout=300)
        r = sh(["podman", "exec", *exec_env(), name, "bash", "/solution/solve.sh"], timeout=900)
        (rdir / "solve.out").write_text(r.stdout[-50000:] + r.stderr[-50000:])
        reward, _ = run_verifier(name, tdir, rdir)
        note = "" if reward else (rdir / "verifier" / "test_sh.out").read_text()[-300:]
        db.q("UPDATE tasks SET oracle=?, oracle_secs=?, oracle_note=? WHERE instance_id=?",
             ("pass" if reward else "fail", time.time() - t0, note, task["instance_id"]))
        log(f"oracle {'pass' if reward else 'FAIL'} {task['instance_id']} {time.time() - t0:.0f}s")
    except Exception as e:  # noqa: BLE001
        db.q("UPDATE tasks SET oracle='error', oracle_secs=?, oracle_note=? WHERE instance_id=?",
             (time.time() - t0, str(e)[-500:], task["instance_id"]))
        log(f"oracle ERROR {task['instance_id']}: {str(e)[-200:]}")
    finally:
        remove_container(name)
        gw.close()
        if (rdir / "sock" / "proxy.log").exists():
            shutil.copy(rdir / "sock" / "proxy.log", rdir / "proxy.log")
        shutil.rmtree(rdir / "sock", ignore_errors=True)
        failed = db.q("SELECT oracle FROM tasks WHERE instance_id=?", (task["instance_id"],), one=True)[0] != "pass"
        images.release(task["image"], done=failed)


# ---------------------------------------------------------------- attempts
def session_stats(session_file):
    turns = tool_calls = tool_errors = inp = out = maxctx = 0
    stop = None
    for line in open(session_file):
        d = json.loads(line)
        if d.get("type") != "message":
            continue
        m = d["message"]
        if m.get("role") == "assistant":
            turns += 1
            u = m.get("usage") or {}
            inp += u.get("input", 0) or 0
            out += u.get("output", 0) or 0
            maxctx = max(maxctx, (u.get("input", 0) or 0) + (u.get("cacheRead", 0) or 0))
            stop = m.get("stopReason")
            if stop == "error" and "repetition loop" in (m.get("errorMessage") or ""):
                stop = "repetition"  # the server stopped a loop (FREETOKEN_LOOP_STOP_TOKENS): the model's fault
            tool_calls += sum(1 for c in m.get("content", []) if isinstance(c, dict) and c.get("type") == "toolCall")
        elif m.get("role") == "toolResult" and m.get("isError"):
            tool_errors += 1
    return dict(turns=turns, tool_calls=tool_calls, tool_errors=tool_errors, input_tokens=inp, output_tokens=out,
                max_context=maxctx, stop_reason=stop)


def attempt(task, server, base, images, db, policy=None, models=None):
    """One attempt. ``policy`` and ``models`` (a Pi models.json text) replace the server's policy label and BASE/pi-models.json."""
    cfg = SERVERS[server]
    policy = policy or cfg["policy"]
    tid = task["instance_id"]
    tdir = base / "harbor" / "tasks" / tid
    rdir = base / "runs" / tid / f"{server}-{time.strftime('%Y%m%d-%H%M%S')}"
    rdir.mkdir(parents=True)
    aid = db.q("INSERT INTO attempts(instance_id, server, policy, status, started, artifacts) VALUES(?,?,?,?,?,?) RETURNING id",
               (tid, server, policy, "running", time.time(), str(rdir)), one=True)[0]
    name = f"att-{server}-{aid}"
    pihome = rdir / "pihome"
    pihome.mkdir()
    (pihome / "models.json").write_text(models or (base / "pi-models.json").read_text())
    shutil.copy(base / "pi-settings.json", pihome / "settings.json")
    gw = None
    status, err, reward, vsecs, asecs, pexit, timed_out = "error", None, None, None, None, None, 0
    images.acquire(task["image"])
    try:
        gw = Gateway(rdir / "sock", cfg["host"], cfg["port"])
        start_container(name, task, base, rdir / "sock", pihome=pihome)
        run_setup(name, tdir)
        wd = task["workdir"]
        before = sh(["podman", "exec", "-w", wd, name, "git", "status", "--porcelain", "--untracked-files=all"], timeout=300).stdout
        instruction = (tdir / "instruction.md").read_text()
        if instruction.startswith("@"):  # Pi reads an "@..." argument as a file to attach, not as the prompt
            instruction = "\n" + instruction
        path ="/opt/node/bin:" + container_path(name)
        t0 = time.time()
        cmd = ["podman", "exec", "-w", wd, *exec_env({"PATH": path, "PI_OFFLINE": "1", "ATT_BASH_TIMEOUT": str(BASH_TIMEOUT)}), name,
               "/opt/pi/node_modules/.bin/pi", *PI_ARGS, instruction]
        with open(rdir / "pi-events.jsonl", "w") as fo, open(rdir / "pi-stderr.txt", "w") as fe:
            p = subprocess.Popen(cmd, stdout=fo, stderr=fe)
            try:
                pexit = p.wait(AGENT_TIMEOUT)
            except subprocess.TimeoutExpired:
                timed_out = 1
                sh(["podman", "exec", name, "sh", "-c",
                    'for p in /proc/[0-9]*; do grep -qa /opt/pi/ $p/cmdline 2>/dev/null && kill ${p#/proc/}; done'], timeout=60)
                try:
                    pexit = p.wait(60)
                except subprocess.TimeoutExpired:
                    p.kill()
                    pexit = -9
        asecs = time.time() - t0
        # the final diff: tracked changes plus files the agent created (not ones the image already had untracked)
        after = sh(["podman", "exec", "-w", wd, name, "git", "status", "--porcelain", "--untracked-files=all"], timeout=300).stdout
        new = sorted({l[3:] for l in after.splitlines() if l.startswith("?? ")} - {l[3:] for l in before.splitlines() if l.startswith("?? ")})
        if new:
            sh(["podman", "exec", "-w", wd, name, "git", "add", "-N", "--", *new[:2000]], timeout=300)
        diff = sh(["podman", "exec", "-w", wd, name, "git", "diff", "HEAD", "--binary"], timeout=300).stdout
        (rdir / "patch.diff").write_text(diff)
        if new:
            sh(["podman", "exec", "-w", wd, name, "git", "reset", "-q", "--", *new[:2000]], timeout=300)
        reward, vsecs = run_verifier(name, tdir, rdir)
        status = "done"
    except Exception as e:  # noqa: BLE001
        err = str(e)[-800:]
        log(f"attempt ERROR {tid} on {server}: {err[-200:]}")
    finally:
        remove_container(name)
        if gw:
            gw.close()
        denied = 0
        plog = rdir / "sock" / "proxy.log"
        if plog.exists():
            text = plog.read_text(errors="replace")
            denied = text.count(" DENY ")
            (rdir / "proxy.log").write_text(text)
        shutil.rmtree(rdir / "sock", ignore_errors=True)
        sessions = sorted(pihome.glob("sessions/*/*.jsonl"))
        stats = {}
        if sessions:
            shutil.copy(sessions[-1], rdir / "session.jsonl")
            stats = session_stats(rdir / "session.jsonl")
        if status == "done" and stats.get("stop_reason") == "error" and not stats.get("output_tokens"):
            status, err = "superseded", "no model output: every model call failed"
        note_model_result(base, server, status, stats.get("stop_reason"))
        shutil.rmtree(pihome, ignore_errors=True)
        ev = rdir / "pi-events.jsonl"
        if ev.exists():  # the session file has every message; the event stream (token deltas) is kept compressed
            with open(ev, "rb") as fi, gzip.open(str(ev) + ".gz", "wb") as fo:
                shutil.copyfileobj(fi, fo)
            ev.unlink()
        patch_bytes = (rdir / "patch.diff").stat().st_size if (rdir / "patch.diff").exists() else None
        db.q("""UPDATE attempts SET status=?, finished=?, agent_secs=?, verify_secs=?, pi_exit=?, timed_out=?, reward=?, turns=?,
                tool_calls=?, tool_errors=?, input_tokens=?, output_tokens=?, max_context=?, stop_reason=?, patch_bytes=?,
                proxy_denied=?, error=? WHERE id=?""",
             (status, time.time(), asecs, vsecs, pexit, timed_out, reward, stats.get("turns"), stats.get("tool_calls"),
              stats.get("tool_errors"), stats.get("input_tokens"), stats.get("output_tokens"), stats.get("max_context"),
              stats.get("stop_reason"), patch_bytes, denied, err, aid))
        left = db.q("SELECT COUNT(*) FROM attempts WHERE instance_id=? AND status='done'", (tid,), one=True)[0]
        images.release(task["image"], done=left >= attempts_wanted(base, task.get("split", "train")))
        log(f"attempt {status} {tid} on {server}: reward={reward} turns={stats.get('turns')} agent={asecs and round(asecs)}s"
            f"{' TIMEOUT' if timed_out else ''}")


MODEL_ERRORS = {}  # server -> consecutive attempts that ended in a model error


def note_model_result(base, server, status, stop_reason):
    """Put a server on hold after 2 attempts in a row that end in a model error. /v1/models alone does not notice: on
    2026-11-24 it kept answering for 8 h after the GPU was lost, while 24 attempts ran against it."""
    if status not in ("done", "superseded"):  # the attempt failed on our side: says nothing about the server
        return
    MODEL_ERRORS[server] = MODEL_ERRORS.get(server, 0) + 1 if stop_reason == "error" else 0
    hold = base / f"hold-{server}"
    if MODEL_ERRORS[server] >= 2 and not hold.exists():
        hold.write_text(f"{time.strftime('%m-%d %H:%M')} runner: {MODEL_ERRORS[server]} attempts in a row ended in a model error\n")
        log(f"{server} on hold: {MODEL_ERRORS[server]} attempts in a row ended in a model error; fix it, then remove {hold}")
        MODEL_ERRORS[server] = 0


def server_up(cfg):
    """True when the server generates a token. /v1/models also answers while the model loads (chat gives 503), hangs or
    has lost its GPU. Asked before each attempt, when a one-agent server is idle."""
    url = f"http://{cfg['host']}:{cfg['port']}/v1"
    body = {"model": "qwen3.8-flash-next", "max_tokens": 1, "messages": [{"role": "user", "content": "Hi"}]}
    try:
        with urllib.request.urlopen(f"{url}/models", timeout=15):
            pass
        req = urllib.request.Request(f"{url}/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=240) as r:
            return bool(json.load(r).get("usage", {}).get("completion_tokens"))
    except Exception:  # noqa: BLE001
        return False


pick_lock = threading.Lock()
running = set()
TASKS = {"mtime": 0, "list": []}


def load_tasks(base, db):
    """Re-read tasks.jsonl when it changes, so tasks can be added or reordered without a restart."""
    path = base / "tasks.jsonl"
    m = path.stat().st_mtime
    if m != TASKS["mtime"]:
        tasks = [json.loads(l) for l in open(path) if l.strip()]
        for t in tasks:
            t["image"] = t["image_name"]
        for i, t in enumerate(tasks):
            db.q("INSERT OR IGNORE INTO tasks(instance_id, ord, language, repo, difficulty, split, image, workdir, nfiles) "
                 "VALUES(?,?,?,?,?,?,?,?,?)", (t["instance_id"], i, t["language"], t["repo"], t.get("difficulty"),
                                               t.get("split", "train"), t["image"], t["workdir"], t.get("nfiles")))
        TASKS.update(mtime=m, list=tasks)
        log(f"tasks: {len(tasks)} loaded")
    return TASKS["list"]


def attempts_wanted(base, split="train"):
    """Attempts per task: BASE/attempts_per_task if present (re-read on every pick), else --attempts.
    The file holds a default count, optionally followed by per-split lines such as "eval 3"."""
    want = ARGS.attempts
    try:
        for line in (base / "attempts_per_task").read_text().splitlines():
            k, _, v = line.strip().partition(" ")
            if not k:
                continue
            if not v:
                want = int(k)
            elif k == split:
                return int(v)
    except (FileNotFoundError, ValueError):
        pass
    return want


def next_attempt_task(db, base):
    with pick_lock:
        tasks = load_tasks(base, db)
        counts = dict(db.q("SELECT instance_id, COUNT(*) FROM attempts WHERE status IN ('done','running') GROUP BY instance_id"))
        oracle = dict(db.q("SELECT instance_id, oracle FROM tasks"))
        errors = dict(db.q("SELECT instance_id, COUNT(*) FROM attempts WHERE status='error' GROUP BY instance_id"))
        # fewest attempts first (stable in task order): every task gets attempt n before any gets n+1
        for t in sorted(tasks, key=lambda t: counts.get(t["instance_id"], 0)):
            tid = t["instance_id"]
            if errors.get(tid, 0) >= 2:  # a task whose attempts keep erroring would otherwise be retried forever
                continue
            n = counts.get(tid, 0)
            if oracle.get(tid) == "pass" and n < attempts_wanted(base, t.get("split", "train")) and (tid, n) not in running:
                running.add((tid, n))
                return t, (tid, n)
    return None, None


def next_oracle_task(db, base, claimed):
    with pick_lock:
        tasks = load_tasks(base, db)
        oracle = dict(db.q("SELECT instance_id, oracle FROM tasks"))
        for t in tasks:
            if oracle.get(t["instance_id"]) is None and t["instance_id"] not in claimed:
                claimed.add(t["instance_id"])
                return t
    return None


def slots_wanted(base, server):
    try:
        for line in (base / "slots").read_text().splitlines():
            k, _, v = line.partition(" ")
            if k == server:
                return int(v)
    except (FileNotFoundError, ValueError):
        pass
    return SERVERS[server]["slots"]


def attempt_worker(server, base, images, db, tasks, idx=0):
    cfg = SERVERS[server]
    down_since = None
    while not stop_event.is_set() and not (base / "STOP").exists():
        if idx >= slots_wanted(base, server) or (base / f"hold-{server}").exists():
            stop_event.wait(60)
            continue
        if not server_up(cfg):
            down_since = down_since or time.time()
            if time.time() - down_since > 600:
                log(f"{server} not generating for 10 min; worker waits (no automatic restart)")
                down_since = time.time()
            stop_event.wait(60)
            continue
        down_since = None
        t, key = next_attempt_task(db, base)
        if t is None:
            stop_event.wait(30)
            continue
        try:
            attempt(t, server, base, images, db)
        finally:
            with pick_lock:
                running.discard(key)


def oracle_worker(base, images, db, tasks, claimed):
    while not stop_event.is_set() and not (base / "STOP").exists():
        # stay a bounded distance ahead of the attempts so images are not pulled long before use
        ready = db.q("SELECT COUNT(*) FROM tasks t WHERE oracle='pass' AND (SELECT COUNT(*) FROM attempts a WHERE "
                     "a.instance_id=t.instance_id AND a.status='done') < ?", (attempts_wanted(base),), one=True)[0]
        if ready >= ARGS.ahead:
            stop_event.wait(30)
            continue
        t = next_oracle_task(db, base, claimed)
        if t is None:
            stop_event.wait(120)
            continue
        oracle(t, base, images, db)


def main():
    global ARGS
    p = argparse.ArgumentParser()
    p.add_argument("base")
    p.add_argument("--attempts", type=int, default=2)
    p.add_argument("--servers", default="rx6800,rx7900")
    p.add_argument("--oracle-workers", type=int, default=1)
    p.add_argument("--ahead", type=int, default=12, help="oracle-passed tasks kept waiting for attempts")
    ARGS = p.parse_args()
    base = Path(ARGS.base)
    db = DB(base / "attempts.db")
    tasks = load_tasks(base, db)
    db.q("UPDATE attempts SET status='interrupted' WHERE status='running'")
    for line in sh(["podman", "ps", "-a", "--format", "{{.Names}}"]).stdout.split():
        if line.startswith("att-"):
            remove_container(line)
    images = Images(db)

    def on_signal(*_):
        log("signal: stopping")
        stop_event.set()
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    threads, claimed = [], set()
    for _ in range(ARGS.oracle_workers):
        threads.append(threading.Thread(target=oracle_worker, args=(base, images, db, tasks, claimed), daemon=True))
    for s in ARGS.servers.split(","):
        for i in range(SERVERS[s]["slots"]):
            threads.append(threading.Thread(target=attempt_worker, args=(s, base, images, db, tasks, i), daemon=True))
    for th in threads:
        th.start()
        time.sleep(2)
    log(f"runner: {len(tasks)} tasks, {ARGS.attempts} attempts each, servers {ARGS.servers}")
    while any(th.is_alive() for th in threads) and not stop_event.is_set():
        time.sleep(5)
    stop_event.set()
    for line in sh(["podman", "ps", "-a", "--format", "{{.Names}}"]).stdout.split():
        if line.startswith("att-"):
            remove_container(line)
    log("runner: exit")


if __name__ == "__main__":
    main()
