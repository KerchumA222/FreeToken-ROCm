"""Render SWE-rebench V2 rows that are missing from V2.1 (e.g. most of its C# tasks) as Harbor task directories.

V2.1 (the cleaned release) keeps 22 of V2's 173 C# tasks. The rest still have public images, statements, gold patches
and FAIL_TO_PASS/PASS_TO_PASS lists, but no rendered verifier. This writes one, using a V2.1 task of the same language
as the template: its test.sh (WORKDIR, TEST_FILES and the test command substituted) and its grade.py (the log parser is
a constant in it). The workdir is /<repo name>, as in every V2.1 task. Nothing here is validated: the runner's oracle
check (gold patch must pass) filters broken tasks, and V2's images were not audited for leaked fixes as V2.1's were.

Usage: v2_to_harbor.py ROWS.json TEMPLATE_TASK_DIR OUT_TASKS_DIR EXISTING_TASK_IDS.txt
"""
import json
import re
import shutil
import sys
from pathlib import Path

rows_path, template, out, existing_path = sys.argv[1:5]
template = Path(template)
existing = set(Path(existing_path).read_text().split())
test_sh = (template / "tests" / "test.sh").read_text()
solve_sh = (template / "solution" / "solve.sh").read_text()
n = 0
for r in json.load(open(rows_path)):
    tid = r["instance_id"]
    if tid in existing:
        continue
    cfg = r["install_config"]
    workdir = "/" + r["repo"].split("/")[1]
    test_files = sorted(set(re.findall(r"^diff --git a/(\S+) b/", r["test_patch"], re.M)))
    d = Path(out) / tid
    if d.exists():
        shutil.rmtree(d)
    (d / "tests").mkdir(parents=True)
    (d / "solution").mkdir()
    sh = re.sub(r"^WORKDIR=.*$", f"WORKDIR={workdir}", test_sh, count=1, flags=re.M)
    sh = re.sub(r"^TEST_FILES=\(.*\)$", "TEST_FILES=(" + " ".join(test_files) + ")", sh, count=1, flags=re.M)
    sh = re.sub(r"(<<'HARBOR_TEST_CMD_EOF'\n).*?(\nHARBOR_TEST_CMD_EOF)", lambda m: m.group(1) + cfg["test_cmd"].strip() + m.group(2),
                sh, count=1, flags=re.S)
    (d / "tests" / "test.sh").write_text(sh)
    shutil.copy(template / "tests" / "grade.py", d / "tests" / "grade.py")
    (d / "tests" / "test.patch").write_text(r["test_patch"])
    (d / "tests" / "config.json").write_text(json.dumps({"FAIL_TO_PASS": r["FAIL_TO_PASS"], "PASS_TO_PASS": r["PASS_TO_PASS"]}, indent=1))
    (d / "solution" / "gold.patch").write_text(r["patch"])
    (d / "solution" / "solve.sh").write_text(re.sub(r"^WORKDIR=.*$", f"WORKDIR={workdir}", solve_sh, count=1, flags=re.M))
    (d / "instruction.md").write_text(r["problem_statement"])
    (d / "task.toml").write_text(f'[environment]\nworkdir = "{workdir}"\ndocker_image = "{r["image_name"]}"\n'
                                 f'[metadata]\nrepo = "{r["repo"]}"\nlanguage = "{r["language"]}"\nsource = "swe-rebench-v2 (not in v2.1)"\n')
    print(json.dumps({"instance_id": tid, "language": r["language"], "repo": r["repo"],
                      "difficulty": ((r.get("meta") or {}).get("llm_metadata") or {}).get("difficulty"),
                      "image_name": r["image_name"], "workdir": workdir, "nfiles": (r.get("meta") or {}).get("num_modified_files")}))
    n += 1
print(f"rendered {n} tasks", file=sys.stderr)
