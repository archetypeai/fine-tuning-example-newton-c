#!/usr/bin/env python3
"""Score a Newton C batch-inference job against the ground-truth labels.

Reads the job's output rows (one prediction per eval record, in order), matches
them to the labels saved by 4_inference, and prints accuracy + a confusion matrix +
per-class precision/recall/F1. With --compare, prints baseline vs fine-tuned.

A prediction counts as correct if its text contains the true label
(case-insensitive, alphanumeric-normalized) — the C model answers in free text.

Usage:
    python 5_evaluate/evaluate_results.py --baseline
    python 5_evaluate/evaluate_results.py --finetuned
    python 5_evaluate/evaluate_results.py --compare
    python 5_evaluate/evaluate_results.py <job_id> <labels.json>
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import jos

DATA_DIR = REPO / "dataset"
_PRED_FIELDS = ("prediction", "Prediction", "response", "generated_text", "output", "text", "result")


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def extract_prediction(row: dict) -> str:
    for f in _PRED_FIELDS:
        if isinstance(row.get(f), str):
            return row[f]
    # nested {"data": {...}} or first string value as a fallback
    for v in row.values():
        if isinstance(v, dict):
            for f in _PRED_FIELDS:
                if isinstance(v.get(f), str):
                    return v[f]
    return json.dumps(row)


def predictions_for_job(job_id: str) -> list[str]:
    """Predictions ordered by line_index, so they align with the saved labels."""
    rows: list[tuple[int, str]] = []
    for out in jos.get_outputs(job_id):
        text = jos.fetch_output_text(out["data"]["ref"])
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            rows.append((obj.get("line_index", len(rows)), extract_prediction(obj)))
    rows.sort(key=lambda r: r[0])
    return [pred for _, pred in rows]


def predicted_class(pred: str, classes: list[str]) -> str | None:
    """The class named in a closed-set prediction. Prefers the LONGEST match so nested
    labels resolve correctly: "BasketballDunk" maps to BasketballDunk, not Basketball
    (both are substrings of it)."""
    npred = _norm(pred)
    return max((c for c in classes if _norm(c) in npred), key=len, default=None)


def score(preds: list[str], labels: list[str], classes: list[str]) -> dict:
    n = min(len(preds), len(labels))
    confusion = {a: {p: 0 for p in classes} for a in classes}
    correct = 0
    for pred, actual in zip(preds[:n], labels[:n]):
        hit = predicted_class(pred, classes)
        if hit:
            confusion[actual][hit] += 1
        if hit == actual:
            correct += 1
    return {"n": n, "correct": correct, "confusion": confusion, "classes": classes}


def report(title: str, r: dict) -> None:
    print(f"\n--- {title} ---")
    n, correct = r["n"], r["correct"]
    print(f"  accuracy: {correct}/{n} = {correct/n:.1%}" if n else "  (no predictions)")
    classes = r["classes"]
    for c in classes:
        tp = r["confusion"][c][c]
        fp = sum(r["confusion"][o][c] for o in classes if o != c)
        fn = sum(r["confusion"][c][o] for o in classes if o != c)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        print(f"  {c:>18}: P={prec:5.1%} R={rec:5.1%} F1={f1:5.1%}")


def _load(tag: str) -> tuple[str, list[str]]:
    job_id = (DATA_DIR / f"{tag}_job_id.txt").read_text().strip()
    labels = json.loads((DATA_DIR / f"eval_labels_{tag}.json").read_text())
    return job_id, labels


def evaluate(tag: str) -> dict:
    job_id, labels = _load(tag)
    preds = predictions_for_job(job_id)
    return score(preds, labels, sorted(set(labels)))


def main() -> None:
    args = sys.argv[1:]
    if "--compare" in args:
        base = evaluate("baseline")
        fine = evaluate("finetuned")
        report("BASELINE (base C model)", base)
        report("FINE-TUNED", fine)
        b = base["correct"]/base["n"] if base["n"] else 0
        f = fine["correct"]/fine["n"] if fine["n"] else 0
        print(f"\n  baseline {b:.1%}  ->  fine-tuned {f:.1%}  (delta {f-b:+.1%})")
        return
    if "--baseline" in args:
        report("BASELINE", evaluate("baseline")); return
    if "--finetuned" in args:
        report("FINE-TUNED", evaluate("finetuned")); return
    if len(args) >= 2:
        preds = predictions_for_job(args[0])
        labels = json.loads(Path(args[1]).read_text())
        report(args[0], score(preds, labels, sorted(set(labels)))); return
    print(__doc__)


if __name__ == "__main__":
    main()
