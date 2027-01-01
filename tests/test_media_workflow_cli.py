"""CLI smoke/regression tests for one-call orchestration."""
import json
from pathlib import Path

import pytest

from image_description.cli import media_workflow_cli
from image_description.media_selection import create_selection
from image_description.sidecar import Sidecar


def _create_photo(root, name="photo.jpg", *, ready=True):
    root.mkdir(parents=True, exist_ok=True)
    image = root / name
    image.write_bytes(b"fake image")
    sidecar = Sidecar(image_filename=name, can_publish=ready,
                      image_description="A test photograph")
    sidecar.save(str(image.with_suffix(".json")))
    return image


def _selection(tmp_path, *, ready=True):
    root = tmp_path / "photos"
    image = _create_photo(root, ready=ready)
    manifest = tmp_path / "batch.json"
    create_selection(root, manifest, images=[image.name])
    return manifest, image


def _run(capsys, logdir, *args):
    media_workflow_cli.main(["--log-dir", str(logdir), *map(str, args)])
    return json.loads(capsys.readouterr().out)


def test_batch_create_and_show_in_one_invocation(tmp_path, capsys):
    root = tmp_path / "photos"
    _create_photo(root)
    destination = tmp_path / "batch.json"
    info = _run(capsys, tmp_path / "logs",
                "batch-create", "--root", root, "--output", destination,
                "--image", "photo.jpg")
    assert info["ok"] is True
    assert info["count"] == 1
    show = _run(capsys, tmp_path / "logs", "batch-show", destination)
    assert show["ok"] is True
    assert show["count"] == 1
    assert Path(info["log_path"]).is_file()


def test_publish_preview_does_not_call_external_platform(tmp_path, capsys, monkeypatch):
    manifest, _ = _selection(tmp_path)
    def forbid(*args):
        raise AssertionError("Unexpected external publication")
    monkeypatch.setattr(media_workflow_cli, "_publish_one", forbid)
    info = _run(capsys, tmp_path / "logs", "publish",
                "--manifest", manifest, "--platform", "mastodon")
    assert info["ok"] is True
    assert info["ready"] == 1
    assert info["published"] == 0
    assert info["dry_run"] is True


def test_publish_requires_sidecar_readiness_for_live_post(tmp_path, capsys, monkeypatch):
    manifest, _ = _selection(tmp_path, ready=False)
    monkeypatch.setattr(media_workflow_cli, "_publish_one", lambda *_: pytest.fail("published"))
    with pytest.raises(SystemExit) as error:
        media_workflow_cli.main(["--log-dir", str(tmp_path / "logs"),
                                 "publish", "--manifest", str(manifest),
                                 "--platform", "mastodon", "--approve"])
    assert error.value.code == 2
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["ok"] is False


def test_publish_records_confirmation_and_idempotently_skips_existing(tmp_path, capsys, monkeypatch):
    manifest, image = _selection(tmp_path)
    calls = []
    def fake_publish(platform, photo):
        calls.append((platform, photo))
        sc = image.with_suffix(".json")
        obj = Sidecar.load(str(sc))
        obj.add_publish_event(platform, "post-1", "https://example.invalid/post")
        obj.can_publish = False
        obj.save(str(sc))
    monkeypatch.setattr(media_workflow_cli, "_publish_one", fake_publish)
    info = _run(capsys, tmp_path / "logs", "publish", "--manifest", manifest,
                "--platform", "mastodon", "--approve")
    assert info["published"] == 1
    info2 = _run(capsys, tmp_path / "logs", "publish", "--manifest", manifest,
                 "--platform", "mastodon", "--approve")
    assert info2["skipped"] == 1
    assert info2["published"] == 0
    assert len(calls) == 1


def test_engagement_preview_makes_no_network_requests(tmp_path, capsys, monkeypatch):
    manifest, _ = _selection(tmp_path)
    from image_description.cli import ratings_cli
    monkeypatch.setattr(ratings_cli, "scan_sidecar",
                        lambda *a, **k: pytest.fail("network scan"))
    info = _run(capsys, tmp_path / "logs", "engagement-scan",
                "--manifest", manifest)
    assert info["ok"] is True
    assert info["dry_run"] is True
    assert info["live_fetches"] == 0


def test_engagement_score_uses_existing_scoring(tmp_path, capsys):
    manifest, image = _selection(tmp_path)
    sidecar_path = image.with_suffix(".json")
    obj = Sidecar.load(str(sidecar_path))
    obj.add_publish_event("mastodon", "id-1", "https://example.invalid/post")
    obj.publish_history[0]["engagement"] = {"likes": 4, "reposts": 2, "comments": 1}
    obj.save(str(sidecar_path))
    info = _run(capsys, tmp_path / "logs", "engagement-score", "--manifest", manifest)
    assert info["ok"] is True
    assert info["scored"] == 1
    assert Sidecar.load(str(sidecar_path)).extra["engagement_score"] == 7


def test_reel_single_invocation_preserves_storyboard_order(tmp_path, capsys, monkeypatch):
    from image_description.cli import marie_batch_cli, marie_video_cli
    from image_description.marie_workspace import batch_paths
    from image_description.marie_storyboard import save_storyboard

    batch = "batch-123456789abc"
    paths = batch_paths(batch, tmp_path)
    paths.incoming.mkdir(parents=True)
    paths.reel_images.mkdir(parents=True)
    for name in ("one.jpg", "two.jpg"):
        (paths.incoming / name).write_bytes(b"jpg")
    for name in ("001-one.jpg", "002-two.jpg"):
        (paths.reel_images / name).write_bytes(b"jpg")
    board = {"version": 1, "batch": batch, "images": [
        {"filename": "002-two.jpg", "enabled": True, "summary": ""},
        {"filename": "001-one.jpg", "enabled": False, "summary": ""},
    ]}
    save_storyboard(paths.storyboard, board, paths.reel_images, batch)
    commands = []
    def fake_batch_main(args):
        commands.append(args)
        paths.reel_video.parent.mkdir(parents=True, exist_ok=True)
        paths.reel_video.write_bytes(b"mock mp4")
    monkeypatch.setattr(marie_batch_cli, "main", fake_batch_main)
    monkeypatch.setattr(marie_video_cli, "measured_duration", lambda path: 5.0)
    info = _run(capsys, tmp_path / "logs", "reel", "--batch", batch,
                "--workspace", tmp_path, "--require-storyboard",
                "--seconds-per-image", "5")
    assert info["ok"] is True
    assert info["images_rendered"] == 1
    assert info["image_order"] == ["002-two.jpg"]
    assert "--render-log" in commands[0]


def test_failed_live_publisher_is_uncertain_and_does_not_retry(tmp_path, capsys, monkeypatch):
    manifest, _ = _selection(tmp_path)
    calls = []
    def broken(*args):
        calls.append(args)
        raise RuntimeError("network may have accepted post")
    monkeypatch.setattr(media_workflow_cli, "_publish_one", broken)
    with pytest.raises(SystemExit) as error:
        media_workflow_cli.main(["--log-dir", str(tmp_path / "logs"),
                                 "publish", "--manifest", str(manifest),
                                 "--platform", "mastodon", "--approve"])
    assert error.value.code == 2
    result = json.loads(capsys.readouterr().out)
    assert result["ok"] is False
    assert result["outcome_uncertain"] is True
    assert "network may have accepted" not in str(result)
    assert len(calls) == 1


def test_engagement_folder_scan_uses_sidecars_without_images_or_batch(
    tmp_path, capsys, monkeypatch
):
    from image_description.cli import ratings_cli
    root = tmp_path / "published_work"
    root.mkdir()
    (root / "unrelated.json").write_text('{"hello": "world"}', encoding="utf-8")
    (root / "orphan.json").write_text(json.dumps({
        "publish_history": [{"platform": "mastodon", "post_id": "123"}]
    }), encoding="utf-8")
    called = []
    def fake_scan(path, **options):
        called.append((path, options))
        return {"errors": [], "live_fetches": 1}
    monkeypatch.setattr(ratings_cli, "scan_sidecar", fake_scan)
    result = _run(capsys, tmp_path / "logs", "engagement-scan",
                  "--folder", root, "--apply", "--file-delay", "0")
    assert result["ok"] is True
    assert result["processed"] == 1
    assert result["live_fetches"] == 1
    assert called[0][0] == str(root / "orphan.json")
    assert called[0][1]["dry_run"] is False


def test_engagement_folder_preview_is_offline_and_does_not_write(
    tmp_path, capsys, monkeypatch
):
    from image_description.cli import ratings_cli
    root = tmp_path / "published_work"
    root.mkdir()
    (root / "orphan.json").write_text(json.dumps({"publish_history": []}),
                                       encoding="utf-8")
    before = (root / "orphan.json").read_bytes()
    monkeypatch.setattr(ratings_cli, "scan_sidecar",
                        lambda *args, **kwargs: pytest.fail("called remote scan"))
    result = _run(capsys, tmp_path / "logs", "engagement-scan",
                  "--folder", root)
    assert result["ok"] is True
    assert result["processed"] == 1
    assert result["live_fetches"] == 0
    assert (root / "orphan.json").read_bytes() == before


def test_engagement_folder_score_does_not_require_matching_images(
    tmp_path, capsys
):
    folder = tmp_path / "published_work"
    folder.mkdir()
    path = folder / "orphan.json"
    obj = Sidecar()
    obj.add_publish_event("mastodon", "id-1", "https://example.invalid/post")
    obj.publish_history[0]["engagement"] = {
        "likes": 4, "reposts": 2, "comments": 1,
    }
    obj.save(str(path))
    result = _run(capsys, tmp_path / "logs", "engagement-score",
                  "--folder", folder)
    assert result["ok"] is True
    assert result["processed"] == 1
    assert result["scored"] == 1
    assert Sidecar.load(str(path)).extra["engagement_score"] == 7


def test_engagement_folder_rejects_empty_directory(tmp_path, capsys):
    folder = tmp_path / "empty"
    folder.mkdir()
    with pytest.raises(SystemExit) as error:
        media_workflow_cli.main(["--log-dir", str(tmp_path / "logs"),
                                 "engagement-scan", "--folder", str(folder), "--apply"])
    assert error.value.code == 2
    assert json.loads(capsys.readouterr().out)["ok"] is False


def test_engagement_folder_partial_failure_continues_with_other_sidecars(
    tmp_path, capsys, monkeypatch
):
    from image_description.cli import ratings_cli
    root = tmp_path / "published_work"
    root.mkdir()
    for name in ("a.json", "b.json"):
        (root / name).write_text(json.dumps({
            "publish_history": [{"platform": "mastodon", "post_id": name}]
        }), encoding="utf-8")
    scanned = []
    def fake_scan(path, **options):
        scanned.append(Path(path).name)
        if Path(path).name == "a.json":
            raise ValueError("bad sidecar")
        return {"errors": [], "live_fetches": 1}
    monkeypatch.setattr(ratings_cli, "scan_sidecar", fake_scan)
    with pytest.raises(SystemExit) as error:
        media_workflow_cli.main(["--log-dir", str(tmp_path / "logs"),
                                 "engagement-scan", "--folder", str(root),
                                 "--apply", "--file-delay", "0"])
    assert error.value.code == 3
    output = capsys.readouterr().out.strip().splitlines()
    assert len(output) == 1
    result = json.loads(output[0])
    assert result["ok"] is False
    assert result["partial"] is True
    assert result["errors"] == 1
    assert scanned == ["a.json", "b.json"]
