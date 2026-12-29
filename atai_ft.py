"""The fine-tuning API, through the official Archetype AI python client.

Newton C is Archetype's C-series multimodal model. Fine-tuning runs through the
OpenAI-style `/fine-tuning/` API (the same service the Console uses). The client
(https://github.com/archetypeai/python-client) uploads the files; it has no fine-tuning
methods yet, so the other calls go through its requests_get / requests_post, which add
the headers and the retries.

Endpoints, relative to ATAI_API_ENDPOINT (https://platform.u1.archetypeai.app/api):
    POST /files                               upload a training/validation file
    POST /fine-tuning/jobs                    create a job
    GET  /fine-tuning/jobs/{id}               status and outcome
    GET  /fine-tuning/jobs/{id}/logs          every event, the worker's included
    GET  /fine-tuning/jobs/{id}/checkpoints   checkpoints produced

Reads ATAI_API_ENDPOINT + ATAI_API_KEY from .env (see .env.example).
"""

from __future__ import annotations

import functools
import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

from archetypeai import ApiError, ArchetypeAI

_ENV_FILE = Path(__file__).parent / ".env"
FT = "/fine-tuning"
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


@functools.cache
def client() -> ArchetypeAI:
    env = _load_dotenv()
    base = (os.environ.get("ATAI_API_ENDPOINT") or env.get("ATAI_API_ENDPOINT") or "").rstrip("/")
    key = os.environ.get("ATAI_API_KEY") or env.get("ATAI_API_KEY") or ""
    if not base or not key:
        raise SystemExit("Set ATAI_API_ENDPOINT and ATAI_API_KEY in .env")
    return ArchetypeAI(key, api_endpoint=base.removesuffix("/api") + "/api", client="agent_skills")


def get(path: str, **params: Any) -> dict:
    return client().requests_get(client().api_endpoint + path, params=params)


def post(path: str, body: dict | None = None) -> dict:
    """POST once: a repeated create would start a second job, so it isn't marked idempotent."""
    return client().requests_post(client().api_endpoint + path,
                                  data_payload=json.dumps(body) if body is not None else b"",
                                  additional_headers={"Content-Type": "application/json"})


def dotenv_get(key: str, default: str | None = None) -> str | None:
    return os.environ.get(key) or _load_dotenv().get(key, default)


def uploaded(name: str) -> bool:
    try:
        return bool(client().files.get_metadata(file_id=name).get("is_valid"))
    except ApiError as e:
        if e.status_code == 404:
            return False
        raise


def upload_file(path: str | Path, upload_name: str | None = None) -> str:
    """Upload one file under `upload_name` and return its file_id (= that name).

    A name that is already there is reused: sending it again would replace the stored copy,
    and a job still in the queue would fail to read it.
    """
    name = upload_name or Path(path).name
    if uploaded(name):
        return name
    with tempfile.TemporaryDirectory() as d:  # the client names the file after its path
        copy = shutil.copyfile(path, Path(d) / name)
        return client().files.local.upload(str(copy))["file_id"]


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
    """Create a LoRA fine-tuning job for the Newton C model."""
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

    return post(f"{FT}/jobs", body)


def get_job(job_id: str) -> dict:
    return get(f"{FT}/jobs/{job_id}")


def get_logs(job_id: str) -> list[dict]:
    """The newest events, the worker's included. `/events` has only the job's lifecycle:
    a failed run shows "exit=1" there, and its reason only here."""
    return get(f"{FT}/jobs/{job_id}/logs", limit=100).get("data", [])


def get_checkpoints(job_id: str) -> list[dict]:
    return get(f"{FT}/jobs/{job_id}/checkpoints", limit=100).get("data", [])


def succeeded(job: dict) -> bool:
    """COMPLETED only says the job ran; `outcome` says whether it worked."""
    return job.get("status") in {"SUCCEEDED", "COMPLETED"} and job.get("outcome") in (None, "SUCCESS")


def watch(job_id: str, interval: int = 15) -> dict:
    """Poll status + stream events until terminal. Returns the final job object."""
    last_status = None
    seen: set[str] = set()
    print(f"\nWatching {job_id} ...")
    while True:
        try:
            job, events = get_job(job_id), get_logs(job_id)
        except ApiError as e:
            if e.status_code is not None and e.status_code < 500:
                raise
            print(f"  (platform unreachable, still watching: {e})")
            time.sleep(interval)
            continue
        status = job.get("status")
        if status != last_status:
            print(f"[status] {status}")
            last_status = status
        # events are newest-first; print any we haven't seen, oldest-first
        for e in reversed(events):
            eid = e.get("id") or f"{e.get('created_at')}-{e.get('message')}"
            if eid in seen:
                continue
            seen.add(eid)
            print(f"  [event][{e.get('level','')}] {e.get('type') or e.get('event_type','')}: {e.get('message','')}")
        if status in TERMINAL:
            return job
        time.sleep(interval)
