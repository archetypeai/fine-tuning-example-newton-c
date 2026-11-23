#!/usr/bin/env python3
"""Per-class summary: closed-set vs open-ended (LLM-judged), one model at a time.

Merges two inference runs for a model into the base-repo's per-class table:
  - closed-set run    (tag <model>)       -> closed-set correct/total per class (substring)
  - open-ended run    (tag <model>_open)  -> LLM-judged correct/total per class

Prereqs — run both inference jobs and let them reach COMPLETED:
    python 4_inference/run_inference.py --baseline
    python 4_inference/run_inference.py --baseline --open-ended
Then:
    python 5_evaluate/summarize.py --baseline        # or --finetuned
    python 5_evaluate/summarize.py --compare         # baseline vs fine-tuned, both modes
Judge model: Claude Opus 5.5 by default; override with --judge-model <id> or JUDGE_MODEL in .env.

Notes are left as "—" placeholders — that column is manual qualitative analysis.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from evaluate_results import _load, predicted_class, predictions_for_job


def _counts(classes: list[str]) -> tuple[dict, dict]:
    return {c: 0 for c in classes}, {c: 0 for c in classes}


def closed_per_class(tag: str):
    """Closed-set: a clip is correct if the class it names (longest match) is its true label."""
    job_id, labels = _load(tag)
    preds = predictions_for_job(job_id)
    classes = sorted(set(labels))
    correct, total = _counts(classes)
    for pred, actual in zip(preds, labels):
        total[actual] += 1
        if predicted_class(pred, classes) == actual:
            correct[actual] += 1
    return classes, correct, total


def judged_per_class(tag: str, model: str):
    """Open-ended: a Claude judge decides whether each free-text answer is correct."""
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
        if judge(client, actual, pred, model, classes).get("correct"):
            correct[actual] += 1
    return classes, correct, total


def _cell(correct: int, total: int) -> str:
    return f"{correct} / {total} ({correct/total:.0%})" if total else "—"


def _pair(ok_a: dict, tot_a: dict, ok_b: dict, tot_b: dict, c: str) -> str:
    """`b/t → b/t` cell comparing baseline (a) to fine-tuned (b) for one class."""
    a = f"{ok_a.get(c,0)}/{tot_a.get(c,0)}"
    b = f"{ok_b.get(c,0)}/{tot_b.get(c,0)}"
    return f"{a} → {b}"


def compare(judge_model: str) -> None:
    """Baseline vs fine-tuned, both modes, per class — one table."""
    print("Closed-set scoring (baseline, finetuned) ...")
    classes, bc_ok, bc_tot = closed_per_class("baseline")
    _,       fc_ok, fc_tot = closed_per_class("finetuned")
    print(f"Open-ended LLM-judged scoring (baseline_open, finetuned_open) — {judge_model}, ~150 calls ...")
    _, bj_ok, bj_tot = judged_per_class("baseline_open", judge_model)
    _, fj_ok, fj_tot = judged_per_class("finetuned_open", judge_model)

    print("\n## Per-class breakdown — baseline → fine-tuned\n")
    print("| Class | Closed-set (base → FT) | Open-ended LLM-judged (base → FT) |")
    print("|---|---|---|")
    for c in classes:
        print(f"| {c} | {_pair(bc_ok,bc_tot,fc_ok,fc_tot,c)} | {_pair(bj_ok,bj_tot,fj_ok,fj_tot,c)} |")

    def line(label, a_ok, a_tot, b_ok, b_tot):
        an, bn = sum(a_tot.values()), sum(b_tot.values())
        a, b = sum(a_ok.values()), sum(b_ok.values())
        d = (b/bn - a/an) if an and bn else 0.0
        print(f"{label}: base {a}/{an} ({a/an:.1%}) → FT {b}/{bn} ({b/bn:.1%})  Δ {d:+.1%}")
    print()
    line("Closed-set            ", bc_ok, bc_tot, fc_ok, fc_tot)
    line("Open-ended (judged)   ", bj_ok, bj_tot, fj_ok, fj_tot)


def main() -> None:
    args = sys.argv[1:]
    from llm_judge import judge_model as _judge_model
    jm = _judge_model(args)

    if "--compare" in args:
        compare(jm)
        return

    model = "finetuned" if "--finetuned" in args else "baseline"

    print(f"Closed-set scoring ({model}) ...")
    classes, c_ok, c_tot = closed_per_class(model)
    print(f"Open-ended LLM-judged scoring ({model}_open) — calling {jm} per clip ...")
    _, j_ok, j_tot = judged_per_class(f"{model}_open", jm)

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
