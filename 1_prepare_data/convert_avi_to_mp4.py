"""Transcode every .avi under data/UCF101_subset/ to a .mp4 sibling.

Idempotent — skips files where the .mp4 already exists. Tries a stream-copy
remux first (fast, no re-encode); falls back to H.264 re-encode if the codec
isn't MP4-compatible.

Requires ffmpeg on PATH. Install: brew install ffmpeg
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "data" / "UCF101_subset"


def remux_or_encode(avi: Path, mp4: Path) -> str:
    """Return 'copy' if stream-copy remux worked, 'encode' if re-encode was needed."""
    copy_cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(avi),
        "-c", "copy", "-an",
        "-movflags", "+faststart",
        str(mp4),
    ]
    proc = subprocess.run(copy_cmd, capture_output=True)
    if proc.returncode == 0 and mp4.exists() and mp4.stat().st_size > 0:
        return "copy"

    if mp4.exists():
        mp4.unlink()

    encode_cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(avi),
        "-c:v", "libx264", "-preset", "fast", "-crf", "23",
        "-an",
        "-movflags", "+faststart",
        str(mp4),
    ]
    subprocess.run(encode_cmd, check=True, capture_output=True)
    return "encode"


def main() -> None:
    if not shutil.which("ffmpeg"):
        print("ffmpeg not on PATH. Install with: brew install ffmpeg", file=sys.stderr)
        sys.exit(1)
    if not ROOT.exists():
        print(f"{ROOT} not found. Run main.py (or ucf101_dataset.py) first.", file=sys.stderr)
        sys.exit(1)

    avis = sorted(ROOT.rglob("*.avi"))
    print(f"Scanning {ROOT}: {len(avis)} .avi file(s)")

    converted = skipped = failed = 0
    copy_count = encode_count = 0
    for i, avi in enumerate(avis, 1):
        mp4 = avi.with_suffix(".mp4")
        if mp4.exists() and mp4.stat().st_size > 0:
            skipped += 1
            continue
        try:
            method = remux_or_encode(avi, mp4)
            converted += 1
            if method == "copy":
                copy_count += 1
            else:
                encode_count += 1
            if converted % 20 == 0 or converted < 5:
                print(f"  [{i}/{len(avis)}] {avi.relative_to(ROOT)} -> .mp4 ({method})")
        except subprocess.CalledProcessError as e:
            failed += 1
            stderr = e.stderr.decode("utf-8", errors="replace")[:200] if e.stderr else ""
            print(f"  FAILED: {avi.relative_to(ROOT)}: {stderr}", file=sys.stderr)

    print(
        f"\nDone: {converted} converted "
        f"(remux={copy_count}, re-encode={encode_count}), "
        f"{skipped} skipped, {failed} failed"
    )


if __name__ == "__main__":
    main()
