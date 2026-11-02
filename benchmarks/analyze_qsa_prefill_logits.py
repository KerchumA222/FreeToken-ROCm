"""Compare first-token IDs and captured top-k log probabilities from prefill arms."""

from __future__ import annotations

import argparse
import hashlib
import json
import math


def final_by_request(path: str) -> dict[int, dict]:
    records: dict[int, dict] = {}
    with open(path) as source:
        for line in source:
            row = json.loads(line)
            records[int(row["uid"])] = row
    return records


def compare(base: dict, other: dict) -> dict:
    base_lp = dict(zip(base["ids"], base["lp"]))
    other_lp = dict(zip(other["ids"], other["lp"]))
    common = base_lp.keys() & other_lp.keys()
    return {
        "prompt_tokens": base["len"],
        "baseline_token_id": base["tok"],
        "candidate_token_id": other["tok"],
        "token_id_match": base["tok"] == other["tok"],
        "token_id_sha256": hashlib.sha256(str(base["tok"]).encode()).hexdigest(),
        "top256_id_overlap": len(common),
        "baseline_top256_probability_mass": sum(math.exp(x) for x in base_lp.values()),
        "candidate_top256_probability_mass": sum(math.exp(x) for x in other_lp.values()),
        "top256_common_max_abs_logprob_delta": max(
            (abs(base_lp[token] - other_lp[token]) for token in common), default=0.0
        ),
        "top256_common_mean_abs_logprob_delta": (
            sum(abs(base_lp[token] - other_lp[token]) for token in common) / len(common)
            if common else None
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    args = parser.parse_args()
    base, candidate = final_by_request(args.baseline), final_by_request(args.candidate)
    result = {}
    for uid in sorted((base.keys() & candidate.keys()) - {0}):
        result[str(uid)] = compare(base[uid], candidate[uid])
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
