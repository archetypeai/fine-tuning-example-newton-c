"""Download and load the UCF101-subset dataset from HuggingFace Hub.

Source: https://huggingface.co/datasets/sayakpaul/ucf101-subset
10 action classes, ~300 short clips, ~100 MB tar.gz.

Expected structure after extraction:
    UCF101_subset/
        train/<class>/*.avi
        val/<class>/*.avi
        test/<class>/*.avi
"""

from __future__ import annotations

import tarfile
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO_ID = "sayakpaul/ucf101-subset"
FILENAME = "UCF101_subset.tar.gz"
QUESTION = "What action is being performed in this video?"


def download_and_extract(cache_dir: str | Path = "data") -> Path:
    """Download the UCF101 subset tarball and extract. Returns the extracted root dir."""
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    root = cache / "UCF101_subset"
    if root.exists():
        print(f"Using cached {root}")
        return root

    print(f"Downloading {REPO_ID}/{FILENAME}...")
    tar_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=FILENAME,
        repo_type="dataset",
        cache_dir=str(cache),
    )
    print(f"Extracting into {cache}/...")
    with tarfile.open(tar_path) as tar:
        tar.extractall(cache)
    if not root.exists():
        raise RuntimeError(
            f"Expected extracted folder at {root}. "
            f"Inspect {cache}/ and adjust REPO_ID/paths as needed."
        )
    return root


def load_split(
    root: Path,
    split: str = "train",
    max_per_class: int | None = None,
) -> list[tuple[str, str, str]]:
    """Return (video_path, question, class_label) rows from a split directory."""
    split_dir = root / split
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Missing split directory: {split_dir}")

    rows: list[tuple[str, str, str]] = []
    for class_dir in sorted(split_dir.iterdir()):
        if not class_dir.is_dir():
            continue
        clips = sorted(class_dir.glob("*.mp4"))
        if max_per_class is not None:
            clips = clips[:max_per_class]
        for clip in clips:
            rows.append((str(clip), QUESTION, class_dir.name))
    return rows
