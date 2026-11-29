"""Synthetic C# bug-fix tasks in the SWE-smith style, as Harbor task directories for runner.py.

SWE-rebench V2.1 has only 22 C# tasks. This makes more from well-tested public C# repositories:

1. ``prepare``: shallow-clone the repository, replace its history with one "Initial commit" (so the agent cannot diff
   against upstream), pick the main test project and its newest netX.0 target, and build an image from the .NET SDK
   (plus the 8.0 and 9.0 runtimes) with packages restored and the tests built. A baseline test run records which tests
   pass.
2. ``mutate``: parse the library sources (not tests, samples or benchmarks) with tree-sitter and make single-site
   mutations inside method bodies: flipped comparisons, && <-> ||, a dropped negation, true <-> false in a return,
   an integer literal off by one, a negated if-condition, a removed statement. Each candidate is built and tested in a
   network-less container; it becomes a task when the build succeeds, 1..30 baseline-passing tests now fail and
   nothing else breaks.
3. Each task applies its bug at container start (environment/setup.sh amends the single commit, so git shows no
   trace), restores the test project before grading (agents cannot edit tests to pass) and is graded with the
   SWE-rebench C# grader, the same parser that picked FAIL_TO_PASS and PASS_TO_PASS here.

Usage:
  csharp_synth.py prepare OWNER/REPO [--test-project PATH] [--tfm net8.0]
  csharp_synth.py mutate NAME [--candidates 80] [--max-tasks 15] [--workers 3]
State lives in ~/attempts/csyn/<name>/; task dirs go to ~/attempts/harbor/tasks/csyn__<name>-<n>/ and their tasks.jsonl
lines to ~/attempts/csyn/<name>/tasks.jsonl.
"""
import argparse
import difflib
import importlib.util
import json
import random
import re
import shutil
import subprocess
import sys
import threading
import uuid
from pathlib import Path

BASE = Path.home() / "attempts"
CSYN = BASE / "csyn"
TEMPLATE_GRADER = BASE / "harbor" / "tasks" / "spectreconsole__spectre.console-1514" / "tests" / "grade.py"
SKIP_DIRS = re.compile(r"(^|/)(tests?|[^/]*\.tests?|[^/]*tests?|benchmarks?|[^/]*benchmarks?|samples?|examples?|docs?|"
                       r"obj|bin|properties|tools|build|playground)(/|$)", re.I)


def sh(args, timeout=None, **kw):
    return subprocess.run(args, capture_output=True, text=True, timeout=timeout, **kw)


def load_parser():
    spec = importlib.util.spec_from_file_location("grade", TEMPLATE_GRADER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.parse_test_log


# ---------------------------------------------------------------- prepare
def tfms(csproj: Path):
    text = csproj.read_text(errors="ignore")
    found = re.findall(r"<TargetFrameworks?>([^<]+)</TargetFrameworks?>", text)
    out = []
    for f in found:
        out += [t.strip() for t in f.split(";") if re.fullmatch(r"net(\d+)\.0", t.strip())]
    return sorted(set(out), key=lambda t: int(re.findall(r"\d+", t)[0]))


def prepare(a):
    name = a.repo.split("/")[1].lower()
    d = CSYN / name
    src = d / "src"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    r = sh(["git", "clone", "--depth", "1", f"https://github.com/{a.repo}", str(src)], timeout=900)
    if r.returncode:
        sys.exit(f"clone failed: {r.stderr[-300:]}")
    upstream = sh(["git", "-C", str(src), "rev-parse", "HEAD"]).stdout.strip()
    shutil.rmtree(src / ".git")
    gj = src / "global.json"
    if gj.exists():  # pinned SDK bands (latestPatch on 10.0.100) reject the image's SDK; let it roll forward
        try:
            g = json.loads(gj.read_text())
            g.setdefault("sdk", {}).update(rollForward="latestMajor", allowPrerelease=True)
            g.pop("test", None)  # Microsoft.Testing.Platform runner output is not what the C# log parser reads
            gj.write_text(json.dumps(g, indent=2) + "\n")
        except ValueError:
            gj.unlink()
    # MSBuild reads Directory.Build.rsp for every build/test/restore, the agent's included: newer SDKs turn package
    # pruning notices and the (network-only) vulnerability audit into errors under TreatWarningsAsErrors
    (src / "Directory.Build.rsp").write_text("-p:TreatWarningsAsErrors=false\n-p:WarningsAsErrors=\n-p:NuGetAudit=false\n")
    for cmd in (["git", "init", "-q", "-b", "main"], ["git", "add", "-A"],
                ["git", "-c", "user.name=dev", "-c", "user.email=dev@example.com", "commit", "-q", "-m", "Initial commit"]):
        subprocess.run(cmd, cwd=src, check=True, capture_output=True)
    if a.test_project:
        tp = src / a.test_project
    else:  # the test project with the most C# files
        cands = [p for p in src.rglob("*.csproj") if re.search(r"test", p.name, re.I) and not re.search(r"bench|integration|perf", str(p), re.I)]
        if not cands:
            sys.exit("no test project found")
        tp = max(cands, key=lambda p: len(list(p.parent.rglob("*.cs"))))
    tfm = a.tfm or (tfms(tp) or ["net8.0"])[-1]
    if int(re.findall(r"\d+", tfm)[0]) > 10:
        tfm = "net10.0"
    rel = tp.relative_to(src)
    test_cmd = f"dotnet test {rel} -f {tfm} --verbosity normal"
    workdir = f"/{name}"
    (d / "Containerfile").write_text(f"""FROM mcr.microsoft.com/dotnet/sdk:10.0
ENV DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_NOLOGO=1 DOTNET_SKIP_FIRST_TIME_EXPERIENCE=1 NUGET_XMLDOC_MODE=skip
RUN curl -sSL https://dot.net/v1/dotnet-install.sh -o /tmp/di.sh && \\
    bash /tmp/di.sh --runtime dotnet --channel 8.0 --install-dir /usr/share/dotnet --skip-non-versioned-files && \\
    bash /tmp/di.sh --runtime dotnet --channel 9.0 --install-dir /usr/share/dotnet --skip-non-versioned-files && \\
    bash /tmp/di.sh --runtime aspnetcore --channel 8.0 --install-dir /usr/share/dotnet --skip-non-versioned-files && \\
    bash /tmp/di.sh --runtime aspnetcore --channel 9.0 --install-dir /usr/share/dotnet --skip-non-versioned-files && rm /tmp/di.sh
COPY src {workdir}
WORKDIR {workdir}
RUN git config --global user.name dev && git config --global user.email dev@example.com && \\
    git config --global --add safe.directory '*' && \\
    dotnet restore {rel} && dotnet build {rel} -f {tfm} --no-restore -v q
""")
    image = f"localhost/csyn-{name}:base"
    r = sh(["podman", "build", "-t", image, "-f", str(d / "Containerfile"), str(d)], timeout=3600)
    if r.returncode:
        (d / "build.err").write_text(r.stdout[-20000:] + r.stderr[-20000:])
        sys.exit(f"image build failed; see {d / 'build.err'}")
    out = run_tests(image, workdir, test_cmd, None)
    res = load_parser()(out)
    passed = sorted(res["PASSED"])
    meta = dict(repo=a.repo, upstream=upstream, name=name, image=image, workdir=workdir, test_project=str(rel), tfm=tfm,
                test_cmd=test_cmd, baseline_passed=len(passed), baseline_failed=len(res["FAILED"]))
    (d / "baseline.log").write_text(out[-2_000_000:])
    (d / "baseline.json").write_text(json.dumps({"PASSED": passed, "FAILED": sorted(res["FAILED"])}))
    (d / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


def run_tests(image_or_ctr, workdir, test_cmd, patch_files, existing=False, timeout=1500):
    """Run the test command in a fresh network-less container (or an existing one); return the combined output."""
    ctr = image_or_ctr if existing else f"csyn-{uuid.uuid4().hex[:8]}"
    if not existing:
        sh(["podman", "run", "-d", "--init", "--name", ctr, "--network=none", "--oom-score-adj=1000", "--memory", "6g", "--memory-swap", "10g",
            "--cpus", "6", image_or_ctr, "sleep", "infinity"], timeout=300, check=False)
    try:
        r = sh(["podman", "exec", "-w", workdir, ctr, "bash", "-lc", f"timeout -k 10 {timeout} {test_cmd} 2>&1"], timeout=timeout + 60)
        return r.stdout + r.stderr
    finally:
        if not existing:
            sh(["podman", "rm", "-f", "-t", "3", ctr], timeout=120)


# ---------------------------------------------------------------- mutate
FLIP = {"<": "<=", "<=": "<", ">": ">=", ">=": ">", "==": "!=", "!=": "==", "&&": "||", "||": "&&"}


def candidates(src: Path, rng):
    from tree_sitter_language_pack import get_parser
    parser = get_parser("csharp")
    files = [p for p in src.rglob("*.cs") if not SKIP_DIRS.search(str(p.relative_to(src)).replace("\\", "/"))
             and not p.name.endswith((".g.cs", ".Designer.cs", "AssemblyInfo.cs"))]
    out = []
    for f in files:
        b = f.read_bytes()
        tree = parser.parse(b)
        stack = [(tree.root_node, False)]
        while stack:
            n, in_body = stack.pop()
            body = in_body or n.type in ("method_declaration", "constructor_declaration", "accessor_declaration",
                                         "local_function_statement", "operator_declaration", "arrow_expression_clause")
            if body:
                if n.type == "binary_expression":
                    op = n.child_by_field_name("operator")
                    if op is not None and op.text.decode() in FLIP:
                        out.append((f, op.start_byte, op.end_byte, FLIP[op.text.decode()].encode(), "flip " + op.text.decode()))
                elif n.type == "prefix_unary_expression" and n.children and n.children[0].type == "!":
                    out.append((f, n.children[0].start_byte, n.children[0].end_byte, b"", "drop !"))
                elif n.type == "boolean_literal" and n.parent is not None and n.parent.type == "return_statement":
                    out.append((f, n.start_byte, n.end_byte, b"false" if n.text == b"true" else b"true", "return bool"))
                elif n.type == "integer_literal" and n.parent is not None and n.parent.type == "binary_expression":
                    try:
                        v = int(n.text.decode().rstrip("uUlL"))
                    except ValueError:
                        v = None
                    if v is not None and 0 <= v <= 16:
                        out.append((f, n.start_byte, n.end_byte, str(v + rng.choice([-1, 1]) if v else 1).encode(), "off by one"))
                elif n.type == "if_statement":
                    c = n.child_by_field_name("condition")
                    if c is not None:
                        out.append((f, c.start_byte, c.end_byte, b"!(" + c.text + b")", "negate if"))
                elif n.type == "expression_statement" and n.parent is not None and n.parent.type == "block":
                    e = n.children[0] if n.children else None
                    if e is not None and e.type in ("assignment_expression", "postfix_unary_expression", "prefix_unary_expression"):
                        out.append((f, n.start_byte, n.end_byte, b";", "drop statement"))
            for ch in n.children:
                stack.append((ch, body))
    rng.shuffle(out)
    return out


def mutate(a):
    d = CSYN / a.name
    meta = json.loads((d / "meta.json").read_text())
    base_pass = set(json.loads((d / "baseline.json").read_text())["PASSED"])
    src = d / "src"
    rng = random.Random(a.seed)
    cands = candidates(src, rng)
    # spread over files: at most 2 candidates per file
    per, picked = {}, []
    for c in cands:
        if per.get(c[0], 0) < 2:
            per[c[0]] = per.get(c[0], 0) + 1
            picked.append(c)
        if len(picked) >= a.candidates:
            break
    print(f"{a.name}: {len(cands)} mutation sites, trying {len(picked)}", flush=True)
    parse = load_parser()
    results, lock = [], threading.Lock()
    queue = list(enumerate(picked))
    done_tasks = [0]

    def worker():
        ctr = f"csyn-{a.name}-{uuid.uuid4().hex[:6]}"
        sh(["podman", "run", "-d", "--init", "--name", ctr, "--network=none", "--oom-score-adj=1000", "--memory", "6g", "--memory-swap", "10g",
            "--cpus", "6", meta["image"], "sleep", "infinity"], timeout=300)
        try:
            while True:
                with lock:
                    if not queue or done_tasks[0] >= a.max_tasks:
                        return
                    i, (f, s, e, rep, kind) = queue.pop(0)
                orig = f.read_bytes()
                mutated = orig[:s] + rep + orig[e:]
                rel = str(f.relative_to(src))
                tmp = d / f"mut-{uuid.uuid4().hex[:8]}.cs"
                tmp.write_bytes(mutated)
                sh(["podman", "cp", str(tmp), f"{ctr}:{meta['workdir']}/{rel}"], timeout=120)
                tmp.unlink()
                b = sh(["podman", "exec", "-w", meta["workdir"], ctr, "bash", "-lc",
                        f"dotnet build {meta['test_project']} -f {meta['tfm']} --no-restore -v q > /tmp/build.log 2>&1"], timeout=900)
                ok_build = b.returncode == 0
                verdict = "build error"
                if ok_build:
                    out = run_tests(ctr, meta["workdir"], meta["test_cmd"], None, existing=True)
                    res = parse(out)
                    now_pass, now_fail = set(res["PASSED"]), set(res["FAILED"])
                    f2p = sorted(base_pass & now_fail)
                    lost = base_pass - now_pass - now_fail  # tests that vanished (crash, abort)
                    verdict = f"f2p={len(f2p)} lost={len(lost)}"
                    if 1 <= len(f2p) <= 30 and len(lost) <= 2 and len(now_pass & base_pass) >= 0.9 * len(base_pass) - len(f2p):
                        diff = "".join(difflib.unified_diff(orig.decode(errors="replace").splitlines(True),
                                                            mutated.decode(errors="replace").splitlines(True), f"a/{rel}", f"b/{rel}"))
                        fail_text = failure_excerpt(out, f2p)
                        with lock:
                            if done_tasks[0] < a.max_tasks:
                                done_tasks[0] += 1
                                n = done_tasks[0]
                                write_task(meta, n, rel, kind, diff, orig, mutated, f2p, sorted((base_pass & now_pass) - set(f2p)), fail_text, rng)
                                verdict += f" -> task {n}"
                # revert
                sh(["podman", "exec", "-w", meta["workdir"], ctr, "git", "checkout", "-q", "--", rel], timeout=120)
                print(f"  [{i}] {kind:14} {rel}: {verdict}", flush=True)
        finally:
            sh(["podman", "rm", "-f", "-t", "3", ctr], timeout=120)

    ths = [threading.Thread(target=worker) for _ in range(a.workers)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    print(f"{a.name}: {done_tasks[0]} tasks", flush=True)


def failure_excerpt(out, f2p):
    """The first failing test's error message and a few stack lines, as `dotnet test` printed them."""
    lines = out.splitlines()
    for i, l in enumerate(lines):
        if re.match(r"\s*Failed\s", l) and any(n.split("(")[0].split(".")[-1] in l for n in f2p[:5]):
            return "\n".join(x.rstrip() for x in lines[i:i + 14])
    return ""


def write_task(meta, n, rel, kind, diff, orig, mutated, f2p, p2p, fail_text, rng):
    tid = f"csyn__{meta['name']}-{n}"
    t = BASE / "harbor" / "tasks" / tid
    shutil.rmtree(t, ignore_errors=True)
    for sub in ("environment", "tests", "solution"):
        (t / sub).mkdir(parents=True)
    wd = meta["workdir"]
    (t / "environment" / "bug.patch").write_text(diff)
    (t / "environment" / "setup.sh").write_text(f"""#!/bin/bash
set -euo pipefail
cd {wd}
git apply /setup/bug.patch
git add -A && git commit -q --amend --no-edit --reset-author
git reflog expire --expire=now --all && git gc -q --prune=now
""")
    fix = "".join(difflib.unified_diff(mutated.decode(errors="replace").splitlines(True), orig.decode(errors="replace").splitlines(True),
                                       f"a/{rel}", f"b/{rel}"))
    (t / "solution" / "fix.patch").write_text(fix)
    (t / "solution" / "solve.sh").write_text(f"#!/bin/bash\nset -euo pipefail\ncd {wd}\ngit apply /solution/fix.patch\n")
    test_dir = str(Path(meta["test_project"]).parent)
    (t / "tests" / "test.sh").write_text(f"""#!/bin/bash
set -uo pipefail
V=/logs/verifier
mkdir -p "$V"; echo 0 > "$V/reward.txt"
cd {wd}
git checkout HEAD -- {test_dir} 2>/dev/null || true
bash -lc 'timeout -k 10 1800 {meta["test_cmd"]}' > "$V/test_output.log" 2>&1
echo "test_cmd exit code: $?"
for PY in /opt/harbor-grader/python3 python3 python ""; do
  PY=$(command -v "$PY" 2>/dev/null) && "$PY" -c 'import sys; sys.exit(sys.version_info < (3, 8))' 2>/dev/null && break
done
[ -z "$PY" ] && {{ echo "GRADER_PYTHON_UNAVAILABLE"; exit 0; }}
"$PY" -I -S /tests/grade.py /tests/config.json "$V/test_output.log" "$V/report.json" "$V/test_results.json" && echo 1 > "$V/reward.txt"
""")
    shutil.copy(TEMPLATE_GRADER, t / "tests" / "grade.py")
    (t / "tests" / "config.json").write_text(json.dumps({"FAIL_TO_PASS": f2p, "PASS_TO_PASS": p2p}))
    shown = f2p[:6]
    more = f" (and {len(f2p) - len(shown)} more)" if len(f2p) > len(shown) else ""
    if rng.random() < 0.5:
        body = (f"Some tests in `{meta['test_project']}` are failing:\n\n" + "\n".join(f"- `{x}`" for x in shown) + more +
                (f"\n\nThe first failure:\n\n```\n{fail_text}\n```" if fail_text else "") +
                "\n\nFind the bug in the library code and fix it. Do not change the tests.")
    else:
        body = (f"Running `{meta['test_cmd']}` shows {len(f2p)} failing test{'s' if len(f2p) > 1 else ''}"
                + (f", for example:\n\n```\n{fail_text}\n```" if fail_text else ".") +
                "\n\nThis used to pass. Track down the regression in the library source and fix it without modifying any tests.")
    (t / "instruction.md").write_text(body + "\n")
    (t / "task.toml").write_text(f'[environment]\nworkdir = "{wd}"\ndocker_image = "{meta["image"]}"\n[metadata]\n'
                                 f'repo = "{meta["repo"]}"\nlanguage = "csharp"\nsource = "csharp_synth {kind} in {rel}"\n')
    line = {"instance_id": tid, "language": "csharp", "repo": meta["repo"], "difficulty": "synthetic", "split": "train",
            "image_name": meta["image"], "workdir": wd, "nfiles": 1, "mutation": kind, "file": rel}
    with open(CSYN / meta["name"] / "tasks.jsonl", "a") as fo:
        fo.write(json.dumps(line) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="cmd", required=True)
    pp = sp.add_parser("prepare")
    pp.add_argument("repo")
    pp.add_argument("--test-project")
    pp.add_argument("--tfm")
    pm = sp.add_parser("mutate")
    pm.add_argument("name")
    pm.add_argument("--candidates", type=int, default=80)
    pm.add_argument("--max-tasks", type=int, default=15)
    pm.add_argument("--workers", type=int, default=3)
    pm.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    {"prepare": prepare, "mutate": mutate}[a.cmd](a)
