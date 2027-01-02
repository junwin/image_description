"""Structured, minimal workflow logs for agent-facing CLI commands.

A workflow emits one concise JSON summary to stdout and appends lifecycle
records to a private JSONL log. Caller controls the directory. Do not put
captions, tokens, credentials, complete sidecars or raw API responses in logs.
"""
from __future__ import annotations

import json
import os
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path


def _timestamp():
    return datetime.now(timezone.utc).isoformat()


class WorkflowLog:
    """One run's events, with bounded explicit fields and restrictive files."""

    def __init__(self, operation: str, log_dir: str | Path):
        if not operation or not operation.replace("_", "").replace("-", "").isalnum():
            raise ValueError("Invalid operation name")
        self.operation = operation
        self.run_id = uuid.uuid4().hex
        root = Path(log_dir).expanduser()
        root.mkdir(parents=True, exist_ok=True)
        self.path = root / (self.run_id + ".jsonl")
        # Exclusive creation: avoid accidental overwrite or following symlinks.
        fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        self._stream = os.fdopen(fd, "w", encoding="utf-8")

    def event(self, kind: str, **fields):
        """Write deliberately selected JSON-safe metadata, never full payloads."""
        safe = {}
        for key, value in fields.items():
            if key not in {"status", "count", "processed", "skipped", "written",
                           "exit_code", "duration_seconds", "dry_run", "reason"}:
                raise ValueError(f"Unsafe workflow log field: {key}")
            if isinstance(value, (bool, int, float)) or value is None:
                safe[key] = value
            elif isinstance(value, str):
                safe[key] = value[:200]
            else:
                raise ValueError(f"Unsupported workflow log value: {key}")
        record = {"timestamp": _timestamp(), "run_id": self.run_id,
                  "operation": self.operation, "event": kind, **safe}
        self._stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._stream.flush()
        return record

    def summary(self, *, ok: bool, **counts):
        allowed = {"processed", "skipped", "written", "dry_run"}
        if set(counts) - allowed:
            raise ValueError("Invalid workflow summary counters")
        return {"ok": ok, "operation": self.operation,
                "run_id": self.run_id, "log_path": str(self.path), **counts}

    def close(self):
        if not self._stream.closed:
            self._stream.close()

    def __enter__(self):
        self.event("started")
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            self.event("finished", status="failed" if exc_type else "success",
                       exit_code=2 if exc_type else 0)
        finally:
            self.close()
        return False
