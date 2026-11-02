"""Run 32k generation-bias 1/2 profiles with ROCm telemetry and miss counters.

The remote FreeToken checkout already has the timing harness under /tmp. This
runner wraps its server launch to load the sibling sitecustomize diagnostics.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time


SWEEP = Path("/tmp/daslab-bias-sweep.n24x9f")
HOOK = Path("/tmp/ft-bias-profile-hook")
OUTPUT = Path(sys.argv[1])
OUTPUT.mkdir(parents=True, exist_ok=False)
requested_biases = (
    [float(value) for value in sys.argv[2].split(",")]
    if len(sys.argv) > 2
    else [1.0, 2.0]
)
sys.path.insert(0, str(SWEEP))

import perf_base
import run_sweep

run_sweep.ROOT = OUTPUT
base_popen = subprocess.Popen


def _popen_with_diagnostics(*args, **kwargs):
    env = kwargs.get("env")
    if env is not None:
        env["PYTHONPATH"] = str(HOOK) + os.pathsep + env.get("PYTHONPATH", "")
        env["FT_DIAG_MOE_STATS"] = "1"
    return base_popen(*args, **kwargs)


perf_base.subprocess.Popen = _popen_with_diagnostics
base_post = perf_base.post


def _post_and_wait_for_stats(*args, **kwargs):
    result = base_post(*args, **kwargs)
    time.sleep(1.5)
    return result


perf_base.post = _post_and_wait_for_stats

for bias in requested_biases:
    name = f"decode-bias-{bias:g}"
    arm = OUTPUT / name
    os.environ["FT_DIAG_MOE_STATS_PATH"] = str(arm / "moe_stats.jsonl")
    monitor_path = OUTPUT / f"{name}-gpu.csv"
    monitor_log = (OUTPUT / f"{name}-gpu-monitor.log").open("w", encoding="utf-8")
    monitor = base_popen(
        [
            "amd-smi",
            "monitor",
            "-u",
            "-m",
            "-p",
            "-v",
            "-r",
            "--csv",
            "--file",
            str(monitor_path),
            "-w",
            "1",
            "-i",
            "3600",
        ],
        stdout=monitor_log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    disk_log = (OUTPUT / f"{name}-disk-monitor.log").open("w", encoding="utf-8")
    disk = base_popen(
        ["iostat", "-t", "-dx", "-y", "1", "3600"],
        stdout=disk_log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    started = {"wall_time": time.time(), "monotonic_time": time.monotonic()}
    try:
        run_sweep.run(name, bias, 0.0, 0)
    finally:
        ended = {"wall_time": time.time(), "monotonic_time": time.monotonic()}
        for process, log in ((monitor, monitor_log), (disk, disk_log)):
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
            log.close()
        (arm / "profile-window.json").write_text(
            json.dumps({"decode_bias": bias, "prefill_bias": 0.0,
                        "started": started, "ended": ended}, indent=2)
        )
