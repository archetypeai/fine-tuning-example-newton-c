"""Shared video frame sampling + JPEG/base64 encoding.

Used by 1_prepare_data (build training `messages` JSONL) and 4_inference (build
`InferenceRecord` JSONL). Kept dependency-light: OpenCV + Pillow only.
"""

from __future__ import annotations

import base64
import io
from pathlib import Path

import cv2
from PIL import Image


def sample_frames(video_path: str | Path, n_frames: int) -> list[Image.Image]:
    """Return N evenly-spaced frames from a video as PIL RGB images."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        raise RuntimeError(f"No frames in video: {video_path}")
    if n_frames >= total:
        indices = list(range(total))
    else:
        step = total / n_frames
        indices = [int(step * (i + 0.5)) for i in range(n_frames)]  # center of each segment
    frames: list[Image.Image] = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if ok:
            frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    cap.release()
    return frames


def encode_jpeg_base64(img: Image.Image, quality: int = 85, max_side: int = 448) -> str:
    if max_side:
        img.thumbnail((max_side, max_side))
    if img.mode != "RGB":
        img = img.convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")
