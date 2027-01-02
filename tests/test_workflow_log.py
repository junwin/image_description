"""JSONL log and compact CLI output contract tests."""
import json
import os

import pytest

from image_description.workflow_log import WorkflowLog
from image_description.cli import gallery_promote_cli


def test_workflow_log_records_lifecycle_and_is_private(tmp_path):
    with WorkflowLog("gallery_promote", tmp_path) as run:
        run.event("completed", status="success", processed=3,
                  written=2, skipped=1, dry_run=False)
        summary = run.summary(ok=True, processed=3, written=2,
                              skipped=1, dry_run=False)
        path = run.path
    assert summary["log_path"] == str(path)
    assert os.stat(path).st_mode & 0o777 == 0o600
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [row["event"] for row in rows] == ["started", "completed", "finished"]
    assert rows[-1]["status"] == "success"
    assert all(row["run_id"] == summary["run_id"] for row in rows)


def test_workflow_log_prevents_arbitrary_payloads(tmp_path):
    with WorkflowLog("test", tmp_path) as run:
        with pytest.raises(ValueError, match="Unsafe"):
            run.event("secret", access_token="sensitive")
        with pytest.raises(ValueError, match="Unsupported"):
            run.event("bad", processed={"full": "response"})


def test_workflow_log_marks_failed_run(tmp_path):
    with pytest.raises(RuntimeError):
        with WorkflowLog("test", tmp_path) as run:
            path = run.path
            raise RuntimeError("not copied into the log")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows[-1]["event"] == "finished"
    assert rows[-1]["status"] == "failed"
    assert "not copied" not in path.read_text()


def test_gallery_cli_compact_stdout_and_log(tmp_path, monkeypatch, capsys):
    def fake_promote(**kwargs):
        return {"gallery_entries": [{"file": "image.jpg"}],
                "skipped": [{"title": "missing"}], "added_to_gallery": 1}
    monkeypatch.setattr(gallery_promote_cli, "promote", fake_promote)
    gallery_promote_cli.main([
        str(tmp_path), "--dry-run", "--workflow-log-dir", str(tmp_path / "logs"),
    ])
    captured = capsys.readouterr()
    result = json.loads(captured.out)
    assert result["ok"] is True
    assert result["processed"] == 1
    assert result["skipped"] == 1
    assert result["written"] == 0
    assert len(captured.out.strip().splitlines()) == 1
    assert '"finished"' in open(result["log_path"], encoding="utf-8").read()


def test_gallery_cli_failure_is_logged_without_sensitive_stdout(tmp_path, monkeypatch, capsys):
    def failed(**kwargs):
        raise ValueError("private path /credentials/secrets.json")
    monkeypatch.setattr(gallery_promote_cli, "promote", failed)
    with pytest.raises(SystemExit) as exc:
        gallery_promote_cli.main([
            str(tmp_path), "--workflow-log-dir", str(tmp_path / "logs"),
        ])
    assert exc.value.code == 2
    captured = capsys.readouterr()
    result = json.loads(captured.out)
    assert result["ok"] is False
    assert "credentials" not in captured.out
    assert "credentials" not in open(result["log_path"], encoding="utf-8").read()
    assert "Error:" in captured.err
