#!/usr/bin/env python3
"""Upload the prepared JSONL splits to the platform and record their file_ids.

The fine-tune job references files by the id returned here. Writes the mapping to
dataset/file_ids.json for 3_fine_tune to pick up.

Usage:
    python 2_upload/upload_files.py            # uploads dataset/{train,eval,test}.jsonl
    python 2_upload/upload_files.py path/to/x.jsonl ...
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import atai_ft

REPO = Path(__file__).resolve().parent.parent
DATA_DIR = REPO / "dataset"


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
        # Prefix keeps split files from colliding server-side; ids are filename-style.
        upload_name = f"fusion_{p.stem}.jsonl"
        fid = atai_ft.upload_file(p, upload_name=upload_name)
        file_ids[p.stem] = fid
        print(f"  {p.name} -> {fid}")

    out = DATA_DIR / "file_ids.json"
    out.write_text(json.dumps(file_ids, indent=2))
    print(f"\nWrote {out}")
    print("Next: python 3_fine_tune/create_fine_tune_job.py")


if __name__ == "__main__":
    main()
