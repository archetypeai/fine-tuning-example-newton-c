#!/usr/bin/env python3
"""LLM-as-judge scoring of open-ended predictions, using Claude Opus 5.5.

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

Judge model: Claude Opus 5.5 by default. Override with `--judge-model <id>` or
JUDGE_MODEL=<id> in .env (any current Claude model, e.g. claude-sonnet-5-5).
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

DEFAULT_MODEL = "claude-opus-5-5"
# Models that accept the server-side refusal fallback (others are called without it).
FALLBACK_MODELS = {"claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5",
                   "claude-fable-5-2", "claude-fable-5-1"}
SYSTEM = (
    "You grade a video action-recognition model. Given the ground-truth action label "
    "and the model's free-text answer, decide whether the answer identifies that action. "
    "A paraphrase or a more specific description is correct. A more general answer is "
    "correct only if it still points to the ground-truth class: if it would fit another "
    "class in the label set just as well, it is incorrect (for example, 'playing soccer' "
    "when the label set has both PenaltyKick and SoccerJuggling). A different action is "
    "incorrect."
)
# No `temperature` on current models — steer determinism via the prompt + structured output.
VERDICT_SCHEMA = {
    "type": "object",
    "properties": {
        "correct": {"type": "boolean"},
        "reason": {"type": "string"},
    },
    "required": ["correct", "reason"],
    "additionalProperties": False,
}


def judge_model(args: list[str] | None = None) -> str:
    """--judge-model <id> on the command line, else JUDGE_MODEL in env/.env, else the default."""
    args = args or []
    if "--judge-model" in args:
        return args[args.index("--judge-model") + 1]
    from atai_ft import dotenv_get
    return dotenv_get("JUDGE_MODEL") or DEFAULT_MODEL


def judge(client: anthropic.Anthropic, actual: str, prediction: str,
          model: str = DEFAULT_MODEL, classes: list[str] | None = None) -> dict:
    label_set = f"Label set: {', '.join(classes)}\n" if classes else ""
    # Current models think adaptively (counted in max_tokens); low effort suits a yes/no grade.
    params = dict(
        model=model,
        max_tokens=4096,
        system=SYSTEM,
        output_config={"effort": "low",
                       "format": {"type": "json_schema", "schema": VERDICT_SCHEMA}},
        messages=[{"role": "user", "content":
                   f"{label_set}Ground-truth action: {actual}\nModel's answer: {prediction!r}\n"
                   "Does the answer correctly identify the action?"}],
    )
    if model in FALLBACK_MODELS:
        # Re-runs a safety-declined request on a fallback model instead of failing.
        resp = client.beta.messages.create(**params, betas=["server-side-fallback-2026-07-01"],
                                           fallbacks="default")
    else:
        resp = client.messages.create(**params)
    text = next((b.text for b in resp.content if b.type == "text"), None)
    if resp.stop_reason != "end_turn" or text is None:
        return {"correct": False, "reason": f"judge returned no verdict (stop_reason={resp.stop_reason})"}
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

    model = judge_model(args)
    classes = sorted(set(labels))
    preds = predictions_for_job(job_id)
    client = anthropic.Anthropic()
    n = min(len(preds), len(labels))
    correct = 0
    print(f"Judging {n} predictions for {job_id} with {model} ...\n")
    for i, (pred, actual) in enumerate(zip(preds[:n], labels[:n])):
        v = judge(client, actual, pred, model, classes)
        ok = bool(v.get("correct"))
        correct += ok
        mark = "OK " if ok else "XX "
        print(f"[{i+1:>3}/{n}] [{mark}] {actual:>16} | {pred[:50]!r}")
        if not ok:
            print(f"           reason: {v.get('reason','')[:120]}")
    print(f"\nLLM-judged accuracy: {correct}/{n} = {correct/n:.1%}" if n else "no predictions")


if __name__ == "__main__":
    main()
