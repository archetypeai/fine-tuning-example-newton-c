#!/usr/bin/env python3
"""Run Newton C video classification as a JOS batch inference job.

Both the baseline (base C model) and the fine-tuned run use the same JOS batch
pipeline `activity-detection` — they differ only in which model it points at:

    --baseline            base model_variant (the "before")
    (default)             the fine-tuned model from 3_fine_tune (the "after")

It builds an InferenceRecord JSONL from the test clips (closed-set: the prompt
lists the candidate action labels), uploads it, runs the job, and saves the job id
+ the per-record ground-truth labels for 5_evaluate.

Usage:
    python 4_inference/run_inference.py --baseline
    python 4_inference/run_inference.py            # uses dataset/fine_tuned_model.txt
    python 4_inference/run_inference.py --model "<fine_tuned_model_name>"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import jos
from frames import encode_jpeg_base64, sample_frames

DATA_DIR = REPO / "dataset"
SRC = REPO / "data" / "UCF101_subset"
BASE_VARIANT_DEFAULT = "newton/c:2.5.1-8b-base"
SYSTEM = "You are a video action-recognition assistant."


def build_eval_records(classes: list[str], per_class: int, n_frames: int, max_side: int,
                       open_ended: bool = False):
    """Return (records, labels): InferenceRecord dicts + their ground-truth labels."""
    if open_ended:
        prompt = "What action is the person performing in this video? Answer with the action name."
    else:
        options = ", ".join(classes)
        prompt = ("What action is the person performing in this video? "
                  f"Answer with exactly one of these labels: {options}.")
    records, labels = [], []
    for cls in classes:
        clips = sorted((SRC / "test" / cls).glob("*.mp4"))
        if per_class > 0:
            clips = clips[:per_class]
        for clip in clips:
            inputs = [{"type": "image", "format": "base64",
                       "data": encode_jpeg_base64(fr, max_side=max_side)}
                      for fr in sample_frames(clip, n_frames)]
            records.append({"system": SYSTEM, "prompt": prompt, "inputs": inputs})
            labels.append(cls)
    return records, labels


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--baseline", action="store_true", help="run the base model instead of the fine-tuned one")
    p.add_argument("--checkpoint", default=None, help="explicit fine-tune checkpoint id (ckp_...); else reads dataset/checkpoint_id.txt")
    p.add_argument("--base-variant", default=BASE_VARIANT_DEFAULT)
    p.add_argument("--open-ended", action="store_true",
                   help="don't list candidate labels in the prompt (for open-ended + LLM-judge scoring)")
    p.add_argument("--classes", type=int, default=10, help="number of action classes")
    p.add_argument("--per-class", type=int, default=0, help="test clips/class (0 = all)")
    p.add_argument("--n-frames", type=int, default=8)
    p.add_argument("--max-side", type=int, default=448)
    p.add_argument("--no-watch", action="store_true")
    args = p.parse_args()

    # The fine-tuned C model is served by running the BASE variant and attaching
    # its LoRA checkpoint via config.checkpoint_id (the platform merges the adapter
    # onto the base). model_variant is always a base variant; baseline omits the
    # checkpoint, fine-tuned adds it.
    model_variant = args.base_variant
    checkpoint_id = None
    if not args.baseline:
        if args.checkpoint:
            checkpoint_id = args.checkpoint
        else:
            ckpt = DATA_DIR / "checkpoint_id.txt"
            if not ckpt.exists():
                raise SystemExit("No dataset/checkpoint_id.txt — run 3_fine_tune first, or pass --checkpoint / --baseline.")
            checkpoint_id = ckpt.read_text().strip()

    classes = sorted([d.name for d in (SRC / "test").iterdir() if d.is_dir()])[:args.classes]
    records, labels = build_eval_records(classes, args.per_class, args.n_frames, args.max_side,
                                         open_ended=args.open_ended)
    # Distinct tag per (model, prompt-style) so closed-set and open-ended runs keep
    # separate job-id / label / eval files (the combined summary needs both).
    tag = ("baseline" if args.baseline else "finetuned") + ("_open" if args.open_ended else "")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    eval_path = DATA_DIR / f"eval_infer_{tag}.jsonl"
    with eval_path.open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    (DATA_DIR / f"eval_labels_{tag}.json").write_text(json.dumps(labels))
    print(f"Built {len(records)} eval records ({len(classes)} classes) -> {eval_path.name}")

    import hashlib
    from atai_ft import upload_file  # reuse the same /files upload helper
    # Name by content hash: platform file_ids are immutable, so a fixed name would
    # 409-reuse a stale eval file when the records change (frames/classes/count).
    tag_hash = hashlib.sha1(eval_path.read_bytes()).hexdigest()[:8]
    file_id = upload_file(eval_path, upload_name=f"newton_c_eval_infer_{tag}_{tag_hash}.jsonl")
    print(f"Uploaded eval file_id={file_id}")

    config = {
        "model_variant": model_variant,
        # deterministic decoding for a stable eval
        "generation": {"do_sample": False, "max_new_tokens": 64},
    }
    # The fine-tuned LoRA is attached on the worker.checkpoint PORT (not config) —
    # the worker merges its adapter onto the base. `kind` is required on inputs.
    inputs = {"worker.data": [{"kind": "file", "file_id": file_id}]}
    if checkpoint_id:
        inputs["worker.checkpoint"] = [{"kind": "checkpoint", "checkpoint_id": checkpoint_id}]
    payload = {
        "name": f"newton-c-activity-{tag}",
        "pipeline_type": "batch",
        "pipeline_key": "activity-detection",
        "inputs": inputs,
        "parameters": {"worker": {"parallelism": 1, "config": config}},
    }
    print(f"Creating activity-detection job (model_variant={model_variant}"
          f"{', checkpoint='+checkpoint_id if checkpoint_id else ' [baseline]'}) ...")
    job = jos.create_job(payload)
    job_id = job["id"]
    (DATA_DIR / f"{tag}_job_id.txt").write_text(job_id)
    print(f"  job_id={job_id}  status={job.get('status')}")

    if args.no_watch:
        return
    status = jos.watch(job_id)
    print(f"\nFinished: {status}")
    if status == "COMPLETED":
        model = "finetuned" if "finetuned" in tag else "baseline"
        if args.open_ended:
            print(f"Next: python 5_evaluate/summarize.py --{model}   (LLM-judged open-ended + closed-set)")
        else:
            print(f"Next: python 5_evaluate/evaluate_results.py --{model}")


if __name__ == "__main__":
    main()
