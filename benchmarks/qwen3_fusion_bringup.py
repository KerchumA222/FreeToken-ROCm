"""Run and audit the complete Qwen3 fusion bring-up on an exclusive GPU."""

import argparse
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys


def audit(directory):
    def read(name):
        return json.loads((directory / name).read_text())

    serving = read("qwen3-serving-v2.json")
    assert [arm["enabled"] for arm in serving] == [False, True, True, False]
    assert all(len(arm["runs"]) == 6 for arm in serving)
    assert all(run["usage"]["completion_tokens"] == 64 for arm in serving for run in arm["runs"])
    assert all(arm["runs"][i]["sha256"] == serving[0]["runs"][i]["sha256"]
               for arm in serving for i in range(6)), "serving outputs diverged"
    rates = {str(enabled): mean(run["tok_s"] for arm in serving if arm["enabled"] == enabled for run in arm["runs"])
             for enabled in (False, True)}
    assert rates["True"] >= rates["False"] * 0.9, "decode throughput missed the 10% proximity target"
    errors = {}
    for mode in (0, 1):
        rows = [row for prompt in read(f"qwen3-engine-logits-{mode}.json") for row in prompt["comparisons"]]
        assert len(rows) == 68 and all(row["top1_equal"] for row in rows), "engine/reference top-1 disagreement"
        errors[str(mode)] = max(row["rms"] for row in rows)
    regions = [row for row in read("qwen3-regions-final.json") if row["rows"] <= 4]
    assert len(regions) == 12
    assert all(row["generated_us"] <= row["hand_us"] * 1.1 for row in regions), "region timing missed proximity target"
    hf = read("qwen3-full-model-v2.json")["modes"]
    assert hf["generated"]["token_ids"] == hf["reference"]["token_ids"], "reference greedy sequences diverged"
    assert all(row["decode_top1_agreement"] == 1 for row in hf["generated"]["logit_comparisons"])
    return dict(passed=True, decode_tok_s=rates, max_engine_logit_rms=errors,
                engine_positions_per_arm=68, matched_serving_responses_per_arm=12, selected_regions=len(regions))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", nargs="?")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit-only", action="store_true", help="verify a completed artifact directory without running GPU jobs")
    args = parser.parse_args()
    if not args.audit_only:
        if not args.checkpoint:
            parser.error("checkpoint is required unless --audit-only is given")
        args.output.mkdir(parents=True, exist_ok=True)
        root = Path(__file__).resolve().parents[1]
        output = args.output.resolve()
        subprocess.run([sys.executable, "-m", "pytest", "tests/fusion", "tests/models/qwen3", "-q"], cwd=root, check=True)
        jobs = [("bench_qwen3_fusion.py", "qwen3-regions-final.json", None),
                ("qwen3_fusion_logits.py", "qwen3-engine-logits-0.json", "0"),
                ("qwen3_fusion_logits.py", "qwen3-engine-logits-1.json", "1"),
                ("qwen3_fusion_model.py", "qwen3-full-model-v2.json", None),
                ("qwen3_fusion_serve.py", "qwen3-serving-v2.json", None)]
        for script, filename, mode in jobs:
            env = os.environ | ({"FT_QWEN3_FUSE": mode} if mode is not None else {})
            subprocess.run([sys.executable, str(root / "benchmarks" / script), args.checkpoint,
                            "--json", str(output / filename)], env=env, cwd=root, check=True)
    summary = audit(args.output)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
