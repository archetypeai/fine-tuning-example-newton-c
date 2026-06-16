#!/usr/bin/env python3
"""Per-class summary: closed-set vs open-ended (LLM-judged), one model at a time.

Merges two inference runs for a model into the base-repo's per-class table:
  - closed-set run    (tag <model>)       -> closed-set correct/total per class (substring)
  - open-ended run    (tag <model>_open)  -> Opus 4.8 judged correct/total per class

Prereqs — run both inference jobs and let them reach COMPLETED:
    python 4_inference/run_inference.py --baseline
    python 4_inference/run_inference.py --baseline --open-ended
Then:
    python 5_evaluate/summarize.py --baseline        # or --finetuned

Notes are left as "—" placeholders — that column is manual qualitative analysis.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from evaluate_results import _load, _norm, predictions_for_job


def _counts(classes: list[str]) -> tuple[dict, dict]:
    return {c: 0 for c in classes}, {c: 0 for c in classes}


def closed_per_class(tag: str):
    """Closed-set: a clip is correct if the prediction text contains its true label."""
    job_id, labels = _load(tag)
    preds = predictions_for_job(job_id)
    classes = sorted(set(labels))
    correct, total = _counts(classes)
    for pred, actual in zip(preds, labels):
        total[actual] += 1
        if _norm(actual) in _norm(pred):
            correct[actual] += 1
    return classes, correct, total


def judged_per_class(tag: str):
    """Open-ended: Claude Opus 4.8 judges whether each free-text answer is correct."""
    import anthropic
    from llm_judge import judge

    if not os.environ.get("ANTHROPIC_API_KEY"):
        from atai_ft import dotenv_get
        key = dotenv_get("ANTHROPIC_API_KEY")
        if key:
            os.environ["ANTHROPIC_API_KEY"] = key

    job_id, labels = _load(tag)
    preds = predictions_for_job(job_id)
    classes = sorted(set(labels))
    correct, total = _counts(classes)
    client = anthropic.Anthropic()
    for pred, actual in zip(preds, labels):
        total[actual] += 1
        if judge(client, actual, pred).get("correct"):
            correct[actual] += 1
    return classes, correct, total


def _cell(correct: int, total: int) -> str:
    return f"{correct} / {total} ({correct/total:.0%})" if total else "—"


def main() -> None:
    args = sys.argv[1:]
    model = "finetuned" if "--finetuned" in args else "baseline"

    print(f"Closed-set scoring ({model}) ...")
    classes, c_ok, c_tot = closed_per_class(model)
    print(f"Open-ended LLM-judged scoring ({model}_open) — calling Claude Opus 4.8 per clip ...")
    _, j_ok, j_tot = judged_per_class(f"{model}_open")

    cs_total = sum(c_ok.values()); cs_n = sum(c_tot.values())
    oe_total = sum(j_ok.values()); oe_n = sum(j_tot.values())

    print(f"\n## Per-class breakdown ({model})\n")
    print("| Class | Closed-set | Open-ended (LLM-judged) | Notes |")
    print("|---|---|---|---|")
    for c in classes:
        print(f"| {c} | {_cell(c_ok[c], c_tot[c])} | {_cell(j_ok.get(c,0), j_tot.get(c,0))} | — |")
    print(f"\nClosed-set: {cs_total}/{cs_n} = {cs_total/cs_n:.1%}" if cs_n else "")
    print(f"Open-ended (LLM-judged): {oe_total}/{oe_n} = {oe_total/oe_n:.1%}" if oe_n else "")


if __name__ == "__main__":
    main()
