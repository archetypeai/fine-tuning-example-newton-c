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


def _list_all(job_id: str, kind: str, limit: int = 100) -> list:
    """All entries of a job sub-list (events/progress/outputs), oldest first.

    Platform 2.0 lists are cursor-paginated newest-first: {data, has_more, next_cursor};
    pass next_cursor back as `after` for the next (older) page.
    """
    base, headers = config()
    items: list = []
    after = None
    while True:
        params: dict[str, Any] = {"limit": limit}
        if after:
            params["after"] = after
        r = requests.get(f"{base}/batch/jobs/{job_id}/{kind}", headers=headers, params=params, timeout=30)
        r.raise_for_status()
        d = r.json()
        items.extend(d.get("data") or d.get(kind) or [])
        after = d.get("next_cursor")
        if not d.get("has_more") or not after:
            break
    return list(reversed(items))


def pipelines() -> list[dict]:
    """Registry of available JOS pipelines (keys, types, versions)."""
    base, headers = config()
    r = requests.get(f"{base}/batch/registry/pipelines", headers=headers, timeout=30)
    r.raise_for_status()
    d = r.json()
    return d.get("data") or d.get("pipelines", [])


def watch(job_id: str, interval: int = 10) -> str:
    last = None
    seen: set = set()
    print("\nWatching job ...")
    while True:
        status = get_job(job_id).get("status")
        if status != last:
            print(f"[status] {status}")
            last = status
        for kind in ("events", "progress"):
            for e in _list_all(job_id, kind):
                key = (kind, e.get("id") or (e.get("created_at"), e.get("message"), e.get("step")))
                if key in seen:
                    continue
                seen.add(key)
                if kind == "events":
                    print(f"  [event][{e.get('level')}] {e.get('event_type')}: {e.get('message') or '-'}")
                else:
                    print(f"  [progress] step={e.get('step')} {e.get('message') or '-'}")
        if status in TERMINAL:
            return status
        time.sleep(interval)


def get_outputs(job_id: str) -> list[dict]:
    return _list_all(job_id, "outputs")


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
