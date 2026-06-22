#!/usr/bin/env python3
"""Upload the prepared JSONL splits to the platform and record their file_ids.

The fine-tune job references files by the id returned here. Writes the mapping to
dataset/file_ids.json for 3_fine_tune to pick up.

Usage:
    python 2_upload/upload_files.py            # uploads dataset/{train,eval,test}.jsonl
    python 2_upload/upload_files.py path/to/x.jsonl ...
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import atai_ft

REPO = Path(__file__).resolve().parent.parent
DATA_DIR = REPO / "dataset"


def content_tag(path: Path) -> str:
    """Short hash of file content. Platform file_ids are immutable, so we version
    by content: changed data -> new id (uploads), identical data -> same id (reused)."""
    h = hashlib.sha1(path.read_bytes()).hexdigest()[:8]
    return h


def main() -> None:
    args = [Path(a) for a in sys.argv[1:]]
    if not args:
        args = [DATA_DIR / f"{s}.jsonl" for s in ("train", "eval", "test")]
    paths = [p for p in args if p.exists()]
    if not paths:
        raise SystemExit("No JSONL files found. Run 1_prepare_data/make_dataset.py first.")

    file_ids: dict[str, str] = {}
    print(f"Uploading {len(paths)} file(s) ...")
    for p in paths:
        # Name = split + content hash, so re-uploading changed data lands under a
        # fresh immutable id (platform file_ids can't be overwritten).
        upload_name = f"newton_c_{p.stem}_{content_tag(p)}.jsonl"
        fid = atai_ft.upload_file(p, upload_name=upload_name)
        file_ids[p.stem] = fid
        print(f"  {p.name} -> {fid}")

    out = DATA_DIR / "file_ids.json"
    out.write_text(json.dumps(file_ids, indent=2))
    print(f"\nWrote {out}")
    print("Next: python 3_fine_tune/create_fine_tune_job.py")


if __name__ == "__main__":
    main()
