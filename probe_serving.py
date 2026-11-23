#!/usr/bin/env python3
"""Probe whether the current environment can SERVE a fine-tuned Newton C checkpoint.

Fine-tuned serving attaches the LoRA checkpoint on the `worker.checkpoint` input
port of the `activity-detection` batch pipeline (see 4_inference/run_inference.py).
That port only exists once the platform has seeded the activity-detection version
that declares it (CheckpointInputPortDef / PortMode.CHECKPOINT_REF in atai_core).

This script inspects the live pipeline registry and reports whether the port is
present — run it before/after a platform re-seed to confirm staging is ready.

It also checks that training is reachable (GET /fine-tuning/jobs).

Usage:
    python probe_serving.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jos
from atai_ft import config

PIPELINE_KEY = "activity-detection"
CHECKPOINT_PORT = "worker.checkpoint"


def check_training() -> None:
    base, headers = config()
    url = f"{base}/fine-tuning/jobs"
    try:
        r = requests.get(url, headers=headers, params={"limit": 1}, timeout=30)
        ok = r.status_code == 200
        print(f"  training API   GET /fine-tuning/jobs -> {r.status_code} "
              f"{'OK' if ok else '(unexpected)'}")
    except requests.RequestException as e:
        print(f"  training API   GET /fine-tuning/jobs -> ERROR {e}")


def check_serving() -> bool:
    pipelines = jos.pipelines()
    matches = [p for p in pipelines if p.get("pipeline_key") == PIPELINE_KEY]
    if not matches:
        keys = sorted({p.get("pipeline_key", "?") for p in pipelines})
        print(f"  serving        pipeline '{PIPELINE_KEY}' NOT in registry.")
        print(f"                 available keys: {keys}")
        return False

    has_port = False
    for p in matches:
        inputs = p.get("inputs") or {}
        ports = sorted(inputs.keys())
        ver = p.get("pipeline_version", "?")
        status = p.get("status", "?")
        port_present = CHECKPOINT_PORT in inputs
        has_port = has_port or port_present
        print(f"  serving        {PIPELINE_KEY} v{ver} [{status}]  ports={ports}")
        if port_present:
            mode = (inputs[CHECKPOINT_PORT] or {}).get("mode")
            print(f"                 -> '{CHECKPOINT_PORT}' present (mode={mode})")
    return has_port


def main() -> None:
    base, _ = config()
    print(f"Endpoint: {base}\n")
    check_training()
    has_port = check_serving()
    print()
    if has_port:
        print(f"READY: fine-tuned serving works — '{CHECKPOINT_PORT}' port is live.")
        print("       Step 6 (run_inference.py with a checkpoint) will serve the adapter.")
    else:
        print(f"NOT READY: no '{CHECKPOINT_PORT}' port on '{PIPELINE_KEY}'.")
        print("       Training works, but serving a fine-tuned checkpoint will fail here.")
        print("       Ask the platform team to re-seed activity-detection (the version")
        print("       declaring CheckpointInputPortDef), then re-run this probe.")
        sys.exit(2)


if __name__ == "__main__":
    main()
