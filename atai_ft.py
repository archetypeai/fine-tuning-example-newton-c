"""Client for the canonical Archetype AI fine-tuning API (v0.6).

Fusion = Archetype's Newton C-series model. Fine-tuning runs through the
OpenAI-style `/v0.6/fine_tuning/` API (the same service the Console uses), reachable
with an API key. This supersedes both the older prod `/v0.5/fine-tune/jobs` route
and the JOS `/v0.5/batch/jobs` (pipeline_key=fine-tuning-newton) path.

Endpoints:
    POST /v0.5/files                          upload a training/validation file
    POST /v0.6/fine_tuning/jobs               create a job
    GET  /v0.6/fine_tuning/jobs[/{id}]        list / retrieve
    GET  /v0.6/fine_tuning/jobs/{id}/events   job events
    GET  /v0.6/fine_tuning/jobs/{id}/checkpoints   checkpoints produced
    POST /v0.6/fine_tuning/jobs/{id}/pause|resume
    GET  /v0.6/fine_tuning/checkpoints        org checkpoints (warm-start picker)

A succeeded job exposes `fine_tuned_model` — the served model name used for inference.
Reads ATAI_API_ENDPOINT + ATAI_API_KEY from .env (see .env.example).
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import requests

_ENV_FILE = Path(__file__).parent / ".env"
FT = "/v0.6/fine_tuning"
TERMINAL = {"COMPLETED", "SUCCEEDED", "FAILED", "CANCELLED", "CANCELED", "STOPPED"}


def _load_dotenv() -> dict[str, str]:
    if not _ENV_FILE.exists():
        return {}
    out: dict[str, str] = {}
    for raw in _ENV_FILE.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def config() -> tuple[str, dict[str, str]]:
    env = _load_dotenv()
    base = (os.environ.get("ATAI_API_ENDPOINT") or env.get("ATAI_API_ENDPOINT") or "").rstrip("/")
    key = os.environ.get("ATAI_API_KEY") or env.get("ATAI_API_KEY") or ""
    if not base or not key:
        raise RuntimeError("Set ATAI_API_ENDPOINT and ATAI_API_KEY in .env")
    return base, {"Authorization": f"Bearer {key}"}


def dotenv_get(key: str, default: str | None = None) -> str | None:
    return os.environ.get(key) or _load_dotenv().get(key, default)


def upload_file(path: str | Path, upload_name: str | None = None) -> str:
    """Upload one file and return its file_id.

    Uses the 3-step multipart-presigned flow (/files/uploads/initiate|part|complete),
    which accepts application/x-ndjson and handles large JSONL (inline base64 frames
    grow fast). The simple POST /v0.5/files rejects x-ndjson at the multipart validator.
    """
    base, headers = config()
    p = Path(path)
    name = upload_name or p.name
    size = p.stat().st_size
    jh = {**headers, "Content-Type": "application/json"}

    init = requests.post(f"{base}/v0.5/files/uploads/initiate", headers=jh,
                         json={"filename": name, "file_type": "application/x-ndjson", "num_bytes": size},
                         timeout=60)
    if init.status_code == 409:
        return name  # already uploaded under this name — reuse it
    if not init.ok:
        raise requests.HTTPError(f"initiate {name} failed [{init.status_code}]: {init.text[:500]}", response=init)
    body = init.json()
    upload_id, parts = body["upload_id"], body["parts"]

    completed = []
    try:
        with p.open("rb") as f:
            for part in parts:
                f.seek(part["offset"])
                chunk = f.read(part["length"])
                put = requests.put(part["url"], data=chunk, headers={"Content-Length": str(len(chunk))}, timeout=600)
                put.raise_for_status()
                completed.append({"part_number": part["part_number"],
                                  "part_token": put.headers.get("ETag", "").strip('"')})
    except Exception:
        requests.post(f"{base}/v0.5/files/uploads/{upload_id}/abort", headers=headers, timeout=30)
        raise

    done = requests.post(f"{base}/v0.5/files/uploads/{upload_id}/complete", headers=jh,
                        json={"parts": completed}, timeout=120)
    if not done.ok:
        raise requests.HTTPError(f"complete {name} failed [{done.status_code}]: {done.text[:500]}", response=done)
    data = done.json()
    return data.get("file_id") or data.get("file_name") or name


def newton_file(file_id: str) -> dict:
    return {"type": "plain", "file_id": file_id, "format": "jsonl"}


def create_newton_job(
    training_files: list[str],
    validation_files: list[str] | None = None,
    *,
    name: str | None = None,
    suffix: str | None = None,
    seed: int | None = None,
    n_epochs: int | str = "auto",
    batch_size: int | str = "auto",
    learning_rate_multiplier: float | str = "auto",
) -> dict:
    """Create a LoRA fine-tuning job for the Newton (C/fusion) model."""
    base, headers = config()
    body: dict[str, Any] = {
        "model": "newton",
        "method": {"type": "lora", "lora": {"hyperparameters": {
            "n_epochs": n_epochs,
            "batch_size": batch_size,
            "learning_rate_multiplier": learning_rate_multiplier,
        }}},
        "training_files": [newton_file(f) for f in training_files],
    }
    if validation_files:
        body["validation_files"] = [newton_file(f) for f in validation_files]
    if name:
        body["name"] = name
    if suffix:
        body["suffix"] = suffix
    if seed is not None:
        body["seed"] = seed

    r = requests.post(f"{base}{FT}/jobs", headers={**headers, "Content-Type": "application/json"},
                      json=body, timeout=60)
    if not r.ok:
        raise requests.HTTPError(f"create_job failed [{r.status_code}]: {r.text[:1000]}", response=r)
    return r.json()


def get_job(job_id: str) -> dict:
    base, headers = config()
    r = requests.get(f"{base}{FT}/jobs/{job_id}", headers=headers, timeout=30)
    r.raise_for_status()
    return r.json()


def list_jobs(model: str | None = None, limit: int = 20) -> list[dict]:
    base, headers = config()
    params = {"limit": limit}
    if model:
        params["model"] = model
    r = requests.get(f"{base}{FT}/jobs", headers=headers, params=params, timeout=30)
    r.raise_for_status()
    return r.json().get("data", [])


def _job_list(job_id: str, kind: str, after: str | None, limit: int = 100) -> list[dict]:
    base, headers = config()
    params: dict[str, Any] = {"limit": limit}
    if after:
        params["after"] = after
    r = requests.get(f"{base}{FT}/jobs/{job_id}/{kind}", headers=headers, params=params, timeout=30)
    r.raise_for_status()
    return r.json().get("data", [])


def get_events(job_id: str, after: str | None = None) -> list[dict]:
    return _job_list(job_id, "events", after)


def get_checkpoints(job_id: str) -> list[dict]:
    return _job_list(job_id, "checkpoints", None)


def list_checkpoint_options(model: str | None = None, limit: int = 50) -> list[dict]:
    base, headers = config()
    params: dict[str, Any] = {"limit": limit}
    if model:
        params["model"] = model
    r = requests.get(f"{base}{FT}/checkpoints", headers=headers, params=params, timeout=30)
    r.raise_for_status()
    return r.json().get("data", [])


def pause(job_id: str) -> None:
    base, headers = config()
    requests.post(f"{base}{FT}/jobs/{job_id}/pause", headers=headers, timeout=30).raise_for_status()


def resume(job_id: str) -> None:
    base, headers = config()
    requests.post(f"{base}{FT}/jobs/{job_id}/resume", headers=headers, timeout=30).raise_for_status()


def watch(job_id: str, interval: int = 15) -> dict:
    """Poll status + stream events until terminal. Returns the final job object."""
    last_status = None
    seen: set[str] = set()
    print(f"\nWatching {job_id} ...")
    while True:
        job = get_job(job_id)
        status = job.get("status")
        if status != last_status:
            print(f"[status] {status}")
            last_status = status
        # events are newest-first; print any we haven't seen, oldest-first
        events = get_events(job_id)
        for e in reversed(events):
            eid = e.get("id") or f"{e.get('created_at')}-{e.get('message')}"
            if eid in seen:
                continue
            seen.add(eid)
            print(f"  [event][{e.get('level','')}] {e.get('type') or e.get('event_type','')}: {e.get('message','')}")
        if status in TERMINAL:
            return job
        time.sleep(interval)
