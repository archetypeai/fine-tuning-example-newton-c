#!/usr/bin/env python3
"""LLM-as-judge scoring of open-ended predictions, using Claude Opus 4.8.

The strict substring matcher in evaluate_results.py undercounts paraphrases — e.g.
"applying makeup to the eyes" is semantically right for `ApplyEyeMakeup` but contains
no exact label token. This re-scores a job's predictions by asking Claude whether each
free-text answer correctly identifies the true action.

Three-mode evaluation (mirrors the base repo): closed-set strict and open-ended strict
come from evaluate_results.py; this adds open-ended **LLM-judged**.

Setup:
    uv sync --extra judge          # or: python -m pip install anthropic
    # ANTHROPIC_API_KEY in .env (separate from the ATAI platform key)

Usage:
    python 5_evaluate/llm_judge.py --finetuned
    python 5_evaluate/llm_judge.py --baseline
    python 5_evaluate/llm_judge.py <job_id> <labels.json>
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import anthropic

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import jos
from evaluate_results import _load, predictions_for_job  # reuse fetch + label loading

MODEL = "claude-opus-4-8"
SYSTEM = (
    "You grade a video action-recognition model. Given the ground-truth action label "
    "and the model's free-text answer, decide whether the answer correctly identifies "
    "that action (a paraphrase or more specific/general description of the same action "
    "counts as correct; a different action does not). Be strict but fair."
)
# Opus 4.8 removed `temperature` — steer determinism via the prompt + structured output.
VERDICT_SCHEMA = {
    "type": "object",
    "properties": {
        "correct": {"type": "boolean"},
        "reason": {"type": "string"},
    },
    "required": ["correct", "reason"],
    "additionalProperties": False,
}


def judge(client: anthropic.Anthropic, actual: str, prediction: str) -> dict:
    resp = client.messages.create(
        model=MODEL,
        max_tokens=256,
        system=SYSTEM,
        output_config={"format": {"type": "json_schema", "schema": VERDICT_SCHEMA}},
        messages=[{"role": "user", "content":
                   f"Ground-truth action: {actual}\nModel's answer: {prediction!r}\n"
                   "Does the answer correctly identify the action?"}],
    )
    text = next(b.text for b in resp.content if b.type == "text")
    return json.loads(text)


def main() -> None:
    args = sys.argv[1:]
    # The judge scores OPEN-ENDED predictions, so it targets the `_open` run
    # (produced by `run_inference.py --baseline --open-ended`).
    if "--baseline" in args:
        job_id, labels = _load("baseline_open")
    elif "--finetuned" in args:
        job_id, labels = _load("finetuned_open")
    elif len(args) >= 2:
        job_id, labels = args[0], json.loads(Path(args[1]).read_text())
    else:
        print(__doc__)
        return

    # Anthropic SDK reads ANTHROPIC_API_KEY from the env; load it from .env if needed.
    if not os.environ.get("ANTHROPIC_API_KEY"):
        from atai_ft import dotenv_get
        key = dotenv_get("ANTHROPIC_API_KEY")
        if key:
            os.environ["ANTHROPIC_API_KEY"] = key

    preds = predictions_for_job(job_id)
    client = anthropic.Anthropic()
    n = min(len(preds), len(labels))
    correct = 0
    print(f"Judging {n} predictions for {job_id} with {MODEL} ...\n")
    for i, (pred, actual) in enumerate(zip(preds[:n], labels[:n])):
        v = judge(client, actual, pred)
        ok = bool(v.get("correct"))
        correct += ok
        mark = "OK " if ok else "XX "
        print(f"[{i+1:>3}/{n}] [{mark}] {actual:>16} | {pred[:50]!r}")
        if not ok:
            print(f"           reason: {v.get('reason','')[:120]}")
    print(f"\nLLM-judged accuracy: {correct}/{n} = {correct/n:.1%}" if n else "no predictions")


if __name__ == "__main__":
    main()
