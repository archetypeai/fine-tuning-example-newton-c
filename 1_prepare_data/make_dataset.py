#!/usr/bin/env python3
"""Build a fusion (Newton C) fine-tune dataset in the platform `messages` format.

Task: video action recognition. Each short UCF101 clip becomes one chat example —
N evenly-sampled frames (inline base64 JPEG) plus a question, with the action label
as the assistant's answer.

The canonical fine-tuning API (`/v0.6/fine_tuning`) accepts JSONL where each line is
an OpenAI-style chat record:

    {"messages": [
        {"role": "system", "content": "..."},
        {"role": "user", "content": [
            {"type": "text", "text": "<question>"},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,<frame>"}},
            ...
        ]},
        {"role": "assistant", "content": "<label>"}
    ]}

Split conventions (mirrors the base repo):
  - train/ : only used for fine-tune training
  - val/   : used during development to pick the best fine-tune checkpoint
  - test/  : touched once at the end to produce the headline number for both
             the base and the fine-tuned model

Path A (default): clips already under data/UCF101_subset/ (committed/copied).
Path B (regenerate): see 1_prepare_data/ucf101_dataset.py + convert_avi_to_mp4.py.

Usage:
    python 1_prepare_data/make_dataset.py [--classes N] [--train-per-class N]
        [--eval-per-class N] [--test-per-class N] [--n-frames 8] [--max-side 448]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from frames import encode_jpeg_base64, sample_frames

DEFAULT_SRC = REPO / "data" / "UCF101_subset"
OUT_DIR = REPO / "dataset"

QUESTION = "What action is the person performing in this video? Answer with the action name."
SYSTEM = "You are a video action-recognition assistant."


def make_record(video_path: Path, label: str, n_frames: int, max_side: int) -> dict:
    content = [{"type": "text", "text": QUESTION}]
    for fr in sample_frames(video_path, n_frames):
        b64 = encode_jpeg_base64(fr, max_side=max_side)
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
    return {"messages": [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": content},
        {"role": "assistant", "content": label},
    ]}


def collect(src: Path, split: str, classes: list[str], per_class: int) -> list[tuple[Path, str]]:
    rows: list[tuple[Path, str]] = []
    for cls in classes:
        clips = sorted((src / split / cls).glob("*.mp4"))
        if per_class > 0:
            clips = clips[:per_class]
        rows.extend((clip, cls) for clip in clips)
    return rows


def write_jsonl(rows: list[tuple[Path, str]], out: Path, n_frames: int, max_side: int) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for video_path, label in rows:
            f.write(json.dumps(make_record(video_path, label, n_frames, max_side)) + "\n")
    print(f"  wrote {out.name} ({len(rows)} examples, {out.stat().st_size/1e6:.1f} MB)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", type=Path, default=DEFAULT_SRC)
    p.add_argument("--classes", type=int, default=10, help="number of action classes (UCF101 subset has 10)")
    p.add_argument("--train-per-class", type=int, default=0, help="clips/class from train/ (0 = all available)")
    p.add_argument("--eval-per-class", type=int, default=0, help="clips/class from val/ (0 = all available)")
    p.add_argument("--test-per-class", type=int, default=0, help="clips/class from test/ (0 = skip the test split)")
    p.add_argument("--n-frames", type=int, default=8)
    p.add_argument("--max-side", type=int, default=448)
    args = p.parse_args()

    if not args.src.exists():
        raise SystemExit(f"UCF101 source not found: {args.src} (see ucf101_dataset.py to fetch it)")
    classes = sorted([d.name for d in (args.src / "train").iterdir() if d.is_dir()])[:args.classes]
    print(f"Classes ({len(classes)}): {classes}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    splits = [("train", "train", args.train_per_class), ("eval", "val", args.eval_per_class)]
    if args.test_per_class:
        splits.append(("test", "test", args.test_per_class))
    for name, src_split, n in splits:
        rows = collect(args.src, src_split, classes, n)
        print(f"{name}: {len(rows)} clips ({args.n_frames} frames each)")
        write_jsonl(rows, OUT_DIR / f"{name}.jsonl", args.n_frames, args.max_side)
    print(f"\nDone. Dataset in {OUT_DIR}/")


if __name__ == "__main__":
    main()
