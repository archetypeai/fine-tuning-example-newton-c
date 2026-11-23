"""Minimal JOS batch client for Newton C inference on dev.

Fine-tuning uses the canonical /fine-tuning API (see atai_ft.py). Inference —
including with a fine-tuned C model — runs as a JOS batch job on /batch/jobs
(pipeline_key "activity-detection"): video/text in, predictions out.

Reads ATAI_API_ENDPOINT + ATAI_API_KEY from .env (see .env.example).
"""

from __future__ import annotations

import re
import time
from typing import Any

import requests

from atai_ft import config  # reuse .env loading + auth header

TERMINAL = {"COMPLETED", "FAILED", "CANCELLED", "CANCELED", "STOPPED"}


def create_job(payload: dict) -> dict:
    base, headers = config()
    r = requests.post(f"{base}/batch/jobs",
                      headers={**headers, "Content-Type": "application/json"},
                      json=payload, timeout=60)
    if not r.ok:
        raise requests.HTTPError(f"create_job failed [{r.status_code}]: {r.text[:1000]}", response=r)
    return r.json()


def get_job(job_id: str) -> dict:
    base, headers = config()
    r = requests.get(f"{base}/batch/jobs/{job_id}", headers=headers, timeout=30)
    r.raise_for_status()
    return r.json()


def _paginated(job_id: str, kind: str, offset: int) -> list:
    base, headers = config()
    r = requests.get(f"{base}/batch/jobs/{job_id}/{kind}", headers=headers,
                     params={"offset": offset, "limit": 100}, timeout=30)
    r.raise_for_status()
    d = r.json()
    return d.get(kind) or d.get("data") or d.get("entries") or []


def pipelines() -> list[dict]:
    """Registry of available JOS pipelines (keys, types, versions)."""
    base, headers = config()
    r = requests.get(f"{base}/batch/registry/pipelines", headers=headers, timeout=30)
    r.raise_for_status()
    d = r.json()
    return d.get("data") or d.get("pipelines", [])


def watch(job_id: str, interval: int = 10) -> str:
    last = None
    eo = po = 0
    print("\nWatching job ...")
    while True:
        status = get_job(job_id).get("status")
        if status != last:
            print(f"[status] {status}")
            last = status
        for e in _paginated(job_id, "events", eo):
            print(f"  [event][{e.get('level')}] {e.get('event_type')}: {e.get('message') or '-'}")
            eo += 1
        for p in _paginated(job_id, "progress", po):
            print(f"  [progress] step={p.get('step')} {p.get('message') or '-'}")
            po += 1
        if status in TERMINAL:
            return status
        time.sleep(interval)


def get_outputs(job_id: str) -> list[dict]:
    base, headers = config()
    outputs, offset = [], 0
    while True:
        r = requests.get(f"{base}/batch/jobs/{job_id}/outputs", headers=headers,
                         params={"limit": 50, "offset": offset}, timeout=30)
        r.raise_for_status()
        d = r.json()
        outputs.extend(d.get("outputs") or d.get("data") or [])
        if offset + 50 >= d.get("total", len(outputs)):
            break
        offset += 50
    return outputs


def fetch_output_text(ref: str) -> str:
    """Download an output artifact. A relative ref (e.g. /files/download/...) is
    rooted at ATAI_API_ENDPOINT and needs auth; an absolute presigned URL doesn't."""
    base, headers = config()
    if ref.startswith("/"):
        # strip legacy version / /api prefixes; base already ends in /api
        path = re.sub(r"^/(api|v0\.\d+)(?=/)", "", ref)
        r = requests.get(f"{base}{path}", headers=headers, timeout=60)
    else:
        r = requests.get(ref, timeout=60)
    r.raise_for_status()
    return r.text
