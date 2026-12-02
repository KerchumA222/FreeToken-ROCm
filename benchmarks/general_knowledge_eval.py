"""Non-coding knowledge probe for a running server: MMLU multiple choice by subject, plus a few open prompts kept for reading.

    python benchmarks/general_knowledge_eval.py QUESTIONS.json OUT.json [BASE_URL]

QUESTIONS.json: [{"subject", "question", "choices": [4], "answer": "A".."D"}] (e.g. a slice of cais/mmlu's test split). Greedy,
thinking off, two concurrent streams (the live server's batch of 2). Prints accuracy per subject and overall, and writes every
answer plus the open prompts' replies to OUT.json, so two models can be compared question by question.
"""

from __future__ import annotations

import json
import re
import runpy
import sys
import threading
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
chat = runpy.run_path(str(HERE / "route_skip_eval.py"))["chat"]

OPEN_PROMPTS = [
    "Tell me a joke.",
    "Tell me a short, original joke about cats and explain why it is funny.",
    "We are a five-person startup building a note-taking app. Should we build a mobile app or a web app first? Give a recommendation and your reasons.",
    "What caused the fall of the Western Roman Empire? Answer in a short paragraph.",
    "Suggest three names for a neighborhood bakery and say what feeling each name gives.",
]


def prompt(item: dict) -> str:
    options = "\n".join(f"{letter}. {text}" for letter, text in zip("ABCD", item["choices"]))
    return f"{item['question']}\n\n{options}\n\nAnswer with the letter of the correct option only."


def letter(reply: str) -> str | None:
    m = re.search(r"\b([ABCD])\b", reply.strip())
    return m.group(1) if m else None


def main() -> None:
    items = json.loads(Path(sys.argv[1]).read_text())
    out_path = Path(sys.argv[2])
    base = sys.argv[3] if len(sys.argv) > 3 else "http://127.0.0.1:8000"
    model = "x"
    answers: dict[int, dict] = {}

    def worker(indices):
        for i in indices:
            reply = chat(base, model, prompt(items[i]), 8, effort=None, thinking=False)
            answers[i] = {"reply": reply, "got": letter(reply), "want": items[i]["answer"], "subject": items[i]["subject"]}

    threads = [threading.Thread(target=worker, args=(range(k, len(items), 2),)) for k in range(2)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    per = defaultdict(lambda: [0, 0])
    for a in answers.values():
        per[a["subject"]][0] += a["got"] == a["want"]
        per[a["subject"]][1] += 1
    for subject, (ok, n) in sorted(per.items()):
        print(f"{subject:32s} {ok:3d}/{n}")
    coding = {"college_computer_science", "high_school_computer_science"}
    general = [v for s, v in per.items() if s not in coding]
    print(f"{'GENERAL':32s} {sum(v[0] for v in general):3d}/{sum(v[1] for v in general)}")
    print(f"{'CODING CONTROL':32s} {sum(per[s][0] for s in coding):3d}/{sum(per[s][1] for s in coding)}")
    opens = [{"prompt": p, "reply": chat(base, model, p, 400, effort=None, thinking=False)} for p in OPEN_PROMPTS]
    out_path.write_text(json.dumps({"answers": [answers[i] for i in range(len(items))], "open": opens}, indent=1))


if __name__ == "__main__":
    main()
