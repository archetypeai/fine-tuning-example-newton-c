"""JOS batch jobs for Newton C inference.

Fine-tuning uses the canonical /fine-tuning API (see atai_ft.py). Inference —
including with a fine-tuned C model — runs as a JOS batch job on /batch/jobs
(pipeline_key "activity-detection"): video/text in, predictions out.

Reads ATAI_API_ENDPOINT + ATAI_API_KEY from .env (see .env.example).
"""

from __future__ import annotations

import time

from atai_ft import client, get, post

TERMINAL = {"COMPLETED", "FAILED", "CANCELLED", "CANCELED", "STOPPED"}


def create_job(payload: dict) -> dict:
    return post("/batch/jobs", payload)


def get_job(job_id: str) -> dict:
    return get(f"/batch/jobs/{job_id}")


def _list_all(job_id: str, kind: str, limit: int = 100) -> list:
    """All entries of a job sub-list (events/progress/outputs), oldest first.

    Platform 2.0 lists are cursor-paginated newest-first: {data, has_more, next_cursor};
    pass next_cursor back as `after` for the next (older) page.
    """
    items: list = []
    after: dict = {}
    while True:
        page = get(f"/batch/jobs/{job_id}/{kind}", limit=limit, **after)
        items.extend(page.get("data") or [])
        if not page.get("has_more") or not page.get("next_cursor"):
            break
        after = {"after": page["next_cursor"]}
    return list(reversed(items))


def pipelines() -> list[dict]:
    """Registry of available JOS pipelines (keys, types, versions)."""
    return get("/batch/registry/pipelines", limit=100).get("data", [])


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
    """Download an output artifact. A ref is a root path (/api/files/fil_…/content);
    strip its /api, since the client's endpoint already ends in it."""
    return client().requests_download(client().api_endpoint + ref.removeprefix("/api")).text
