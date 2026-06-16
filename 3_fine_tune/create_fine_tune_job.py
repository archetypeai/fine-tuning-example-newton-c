#!/usr/bin/env python3
"""Create and watch a fusion (Newton C) LoRA fine-tune job on the canonical API.

Uses POST /v0.6/fine_tuning/jobs with the uploaded train/eval file_ids. Watches the
job to a terminal state, then records the produced fine_tuned_model name (used by
4_inference) to dataset/fine_tuned_model.txt.

Usage:
    python 3_fine_tune/create_fine_tune_job.py [--epochs auto] [--name fusion-ucf101]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import atai_ft

REPO = Path(__file__).resolve().parent.parent
DATA_DIR = REPO / "dataset"


def _auto_or_int(v: str):
    return v if v == "auto" else int(v)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", default="fusion-ucf101")
    p.add_argument("--suffix", default=None, help="appended to the fine-tuned model name")
    p.add_argument("--epochs", default="auto", help='int or "auto"')
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-watch", action="store_true")
    args = p.parse_args()

    ids_path = DATA_DIR / "file_ids.json"
    if not ids_path.exists():
        raise SystemExit("No dataset/file_ids.json — run 2_upload/upload_files.py first.")
    file_ids = json.loads(ids_path.read_text())
    if "train" not in file_ids:
        raise SystemExit("No 'train' file in file_ids.json.")
    train = [file_ids["train"]]
    validation = [file_ids["eval"]] if "eval" in file_ids else None

    print("=" * 60)
    print(" Fusion (Newton C) LoRA fine-tune")
    print("=" * 60)
    print(f"  train={train}  validation={validation}  epochs={args.epochs}")

    job = atai_ft.create_newton_job(
        training_files=train, validation_files=validation,
        name=args.name, suffix=args.suffix, seed=args.seed,
        n_epochs=_auto_or_int(args.epochs),
    )
    job_id = job["id"]
    (DATA_DIR / "ft_job_id.txt").write_text(job_id)
    print(f"  job_id={job_id}  status={job.get('status')}")

    if args.no_watch:
        print("Created. Watch later by reading the job id from dataset/ft_job_id.txt.")
        return

    final = atai_ft.watch(job_id)
    status = final.get("status")
    print(f"\nFinished: {status}")
    if status == "COMPLETED":
        model = final.get("fine_tuned_model")
        if model:
            (DATA_DIR / "fine_tuned_model.txt").write_text(model)
            print(f"fine_tuned_model = {model}  (saved to dataset/fine_tuned_model.txt)")
        ckpts = atai_ft.get_checkpoints(job_id)
        print(f"checkpoints ({len(ckpts)}): " + json.dumps(ckpts)[:500])
        print("Next: python 4_inference/run_inference.py")
    else:
        if final.get("errors"):
            print("errors:", json.dumps(final["errors"])[:600])
        sys.exit(1)


if __name__ == "__main__":
    main()
