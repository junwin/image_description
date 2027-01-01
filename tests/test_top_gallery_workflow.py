"""Regression tests for single-call archive -> engagement -> top-four website update."""
import json
from pathlib import Path

import pytest

from image_description.cli import media_workflow_cli, ratings_cli
from image_description.sidecar import Sidecar


def _photo(folder: Path, name: str, *, published=True, alt="A photo"):
    folder.mkdir(parents=True, exist_ok=True)
    image = folder / name
    image.write_bytes(b"fake picture")
    sidecar = Sidecar(image_filename=image.name, image_description=alt)
    if published:
        sidecar.add_publish_event("mastodon", image.stem + "-post",
                                  "https://example.invalid/post")
    sidecar.save(str(image.with_suffix(".json")))
    return image


def _layout(tmp_path):
    source = tmp_path / "output"
    published = tmp_path / "published"
    site = tmp_path / "junwin.github.io"
    assets = site / "assets" / "images"
    gallery = site / "gallery"
    assets.mkdir(parents=True)
    gallery.mkdir()
    (gallery / "gallery.json").write_text(
        json.dumps([{"file": "/assets/images/previous.jpg", "alt": "Previously chosen"}]))
    return source, published, assets, gallery


def _args(source, published, assets, gallery, *extra):
    return ["top-gallery", "--source", str(source),
            "--published", str(published),
            "--assets", str(assets), "--gallery", str(gallery), *extra]


def _run(capsys, tmp_path, args):
    media_workflow_cli.main(["--log-dir", str(tmp_path / "logs"), *args])
    return json.loads(capsys.readouterr().out)


def _fake_scan(path, **kwargs):
    sc = Sidecar.load(path)
    for event in sc.publish_history:
        event["engagement"] = {
            "likes": int(Path(path).stem.removeprefix("photo")) + 1,
            "reposts": 0, "comments": 0, "scanned_at": "2027-01-01T12:00:00+00:00",
        }
    sc.save(path)
    return {"errors": [], "live_fetches": 1}


def test_top_gallery_preview_is_offline_and_does_not_move_files(tmp_path, capsys, monkeypatch):
    source, published, assets, gallery = _layout(tmp_path)
    for i in range(4):
        _photo(source, f"photo{i}.jpg")
    _photo(source, "draft.png", published=False)
    monkeypatch.setattr(ratings_cli, "scan_sidecar",
                        lambda *a, **kw: pytest.fail("preview called engagement API"))
    result = _run(capsys, tmp_path, _args(source, published, assets, gallery))
    assert result["ok"] is True
    assert result["dry_run"] is True
    assert result["archive_groups"] == 4
    assert result["archive_files"] == 8
    assert not published.exists()
    assert (source / "draft.png").exists()
    assert json.loads((gallery / "gallery.json").read_text()) == [
        {"file": "/assets/images/previous.jpg", "alt": "Previously chosen"}]


def test_top_gallery_apply_archives_scores_and_merges_top_four(
    tmp_path, capsys, monkeypatch
):
    source, published, assets, gallery = _layout(tmp_path)
    for i in range(5):
        _photo(source, f"photo{i}.jpg")
    _photo(source, "draft.png", published=False)
    monkeypatch.setattr(ratings_cli, "scan_sidecar", _fake_scan)
    monkeypatch.setattr("image_description.top_gallery_workflow.time.sleep", lambda _: None)
    result = _run(capsys, tmp_path, _args(
        source, published, assets, gallery, "--apply", "--file-delay", "0"))
    assert result["ok"] is True
    assert result["promoted"] == 4
    assert result["moved_groups"] == 5
    assert result["moved_files"] == 10
    assert result["scored"] == 5
    assert result["published_to_git"] is False
    assert (source / "draft.png").exists()
    assert sorted(p.name for p in assets.iterdir()) == [
        "photo1.jpg", "photo2.jpg", "photo3.jpg", "photo4.jpg"]
    gallery_data = json.loads((gallery / "gallery.json").read_text())
    assert len(gallery_data) == 5
    assert [entry["file"] for entry in gallery_data] == [
        "/assets/images/photo4.jpg", "/assets/images/photo3.jpg",
        "/assets/images/photo2.jpg", "/assets/images/photo1.jpg",
        "/assets/images/previous.jpg",
    ]
    assert len(list((tmp_path / "logs").glob("*.jsonl"))) == 1


def test_top_gallery_scan_failure_stops_before_website_change(
    tmp_path, capsys, monkeypatch
):
    source, published, assets, gallery = _layout(tmp_path)
    _photo(source, "photo0.jpg")
    def failing_scan(path, **kwargs):
        return {"errors": ["network failure"], "live_fetches": 0}
    monkeypatch.setattr(ratings_cli, "scan_sidecar", failing_scan)
    cmd = _args(source, published, assets, gallery, "--apply", "--file-delay", "0")
    with pytest.raises(SystemExit) as exit_info:
        media_workflow_cli.main(["--log-dir", str(tmp_path / "logs"), *cmd])
    assert exit_info.value.code == 2
    output = json.loads(capsys.readouterr().out)
    assert output["ok"] is False
    assert output["failed_stage"] == "engagement"
    assert (published / "photo0.jpg").is_file()
    assert not list(assets.iterdir())
    assert len(json.loads((gallery / "gallery.json").read_text())) == 1


def test_top_gallery_missing_top_alt_blocks_website_copy(tmp_path, capsys, monkeypatch):
    source, published, assets, gallery = _layout(tmp_path)
    _photo(source, "photo0.jpg", alt="")
    monkeypatch.setattr(ratings_cli, "scan_sidecar", _fake_scan)
    cmd = _args(source, published, assets, gallery, "--top", "1",
                "--apply", "--file-delay", "0")
    with pytest.raises(SystemExit) as exit_info:
        media_workflow_cli.main(["--log-dir", str(tmp_path / "logs"), *cmd])
    assert exit_info.value.code == 2
    output = json.loads(capsys.readouterr().out)
    assert output["failed_stage"] == "promote"
    assert not list(assets.iterdir())
    assert len(json.loads((gallery / "gallery.json").read_text())) == 1


def test_top_gallery_resume_without_refetch(tmp_path, capsys, monkeypatch):
    source, published, assets, gallery = _layout(tmp_path)
    for i in range(4):
        image = _photo(published, f"photo{i}.jpg")
        _fake_scan(str(image.with_suffix(".json")))
    source.mkdir()
    monkeypatch.setattr(ratings_cli, "scan_sidecar",
                        lambda *args, **kw: pytest.fail("unexpected live fetch"))
    result = _run(capsys, tmp_path, _args(
        source, published, assets, gallery, "--apply", "--skip-engagement"))
    assert result["promoted"] == 4
    assert result["moved_groups"] == 0
    assert (gallery / "gallery.json").is_file()


def test_top_gallery_asset_name_collision_blocks_site_update(
    tmp_path, capsys, monkeypatch
):
    source, published, assets, gallery = _layout(tmp_path)
    _photo(source, "photo0.jpg")
    (assets / "photo0.jpg").write_bytes(b"different previous photograph")
    monkeypatch.setattr(ratings_cli, "scan_sidecar", _fake_scan)
    cmd = _args(source, published, assets, gallery,
                "--top", "1", "--apply", "--file-delay", "0")
    with pytest.raises(SystemExit) as exit_info:
        media_workflow_cli.main(["--log-dir", str(tmp_path / "logs"), *cmd])
    assert exit_info.value.code == 2
    outcome = json.loads(capsys.readouterr().out)
    assert outcome["failed_stage"] == "promote"
    assert (assets / "photo0.jpg").read_bytes() == b"different previous photograph"
    assert len(json.loads((gallery / "gallery.json").read_text())) == 1


def test_top_gallery_supports_published_archive_inside_source_folder(
    tmp_path, capsys, monkeypatch
):
    source, _, assets, gallery = _layout(tmp_path)
    published = source / "published_work"
    published.mkdir(parents=True)
    for i in range(4):
        _photo(source, f"photo{i}.jpg")
    # Unrelated valid JSON in output should not block archiving.
    (source / "gallery.json").write_text('[]', encoding="utf-8")
    monkeypatch.setattr(ratings_cli, "scan_sidecar", _fake_scan)
    result = _run(capsys, tmp_path, _args(
        source, published, assets, gallery, "--apply", "--file-delay", "0"))
    assert result["ok"] is True
    assert result["promoted"] == 4
    assert result["moved_groups"] == 4
    assert (published / "photo0.jpg").exists()
    assert (source / "gallery.json").exists()


def test_skip_archive_reranks_existing_published_without_touching_orphan(
    tmp_path, capsys, monkeypatch
):
    source, published, assets, gallery = _layout(tmp_path)
    for i in range(4):
        photo = _photo(published, f"photo{i}.jpg")
        _fake_scan(str(photo.with_suffix(".json")))
    source.mkdir()
    # This sidecar is published but its original image is missing.
    # It must not prevent a deliberate rerank of the existing archive.
    (source / "orphan.json").write_text(json.dumps({
        "publish_history": [{"platform": "mastodon", "post_id": "orphan"}]
    }))
    monkeypatch.setattr(ratings_cli, "scan_sidecar",
                        lambda *a, **kw: pytest.fail("unexpected API fetch"))
    result = _run(capsys, tmp_path, _args(
        source, published, assets, gallery,
        "--apply", "--top", "4", "--skip-archive", "--skip-engagement"))
    assert result["ok"] is True
    assert result["moved_groups"] == 0
    assert result["promoted"] == 4
    assert (source / "orphan.json").is_file()


def test_archive_error_includes_filename_without_running_engagement(
    tmp_path, capsys, monkeypatch
):
    source, published, assets, gallery = _layout(tmp_path)
    _photo(source, "orphan.jpg")
    (source / "orphan.jpg").unlink()
    monkeypatch.setattr(ratings_cli, "scan_sidecar",
                        lambda *a, **kw: pytest.fail("unexpected API fetch"))
    with pytest.raises(SystemExit) as exc:
        media_workflow_cli.main([
            "--log-dir", str(tmp_path / "logs"),
            *_args(source, published, assets, gallery, "--apply")
        ])
    assert exc.value.code == 2
    data = json.loads(capsys.readouterr().out)
    assert data["failed_stage"] == "archive"
    assert "orphan.json" in data["reason"]
    assert "no adjacent" in data["reason"]
    assert not published.exists()


def test_top_gallery_fills_requested_count_past_ineligible_high_rank(
    tmp_path, capsys, monkeypatch
):
    source, published, assets, gallery = _layout(tmp_path)
    source.mkdir()
    # Five scored photographs: top-ranked photo4 has no alt text, so the
    # other four should be selected in score order without an API call.
    for i in range(5):
        photo = _photo(published, f"photo{i}.jpg",
                       alt="" if i == 4 else "A valid photo")
        _fake_scan(str(photo.with_suffix(".json")))
    monkeypatch.setattr(ratings_cli, "scan_sidecar",
                        lambda *a, **kw: pytest.fail("unexpected API call"))
    result = _run(capsys, tmp_path, _args(
        source, published, assets, gallery,
        "--top", "4", "--skip-archive", "--skip-engagement", "--apply"))
    assert result["ok"] is True
    assert result["promoted"] == 4
    assert result["excluded_ineligible"] == 1
    assert result["excluded_examples"][0]["sidecar"] == "photo4.json"
    assert sorted(p.name for p in assets.iterdir()) == [
        "photo0.jpg", "photo1.jpg", "photo2.jpg", "photo3.jpg"]


def test_top_gallery_incomplete_selection_returns_specific_reason(
    tmp_path, capsys, monkeypatch
):
    source, published, assets, gallery = _layout(tmp_path)
    source.mkdir()
    photo = _photo(published, "photo0.jpg", alt="")
    _fake_scan(str(photo.with_suffix(".json")))
    cmd = _args(source, published, assets, gallery, "--top", "1",
                "--skip-archive", "--skip-engagement", "--apply")
    with pytest.raises(SystemExit) as exit_info:
        media_workflow_cli.main(["--log-dir", str(tmp_path / "logs"), *cmd])
    assert exit_info.value.code == 2
    response = json.loads(capsys.readouterr().out)
    assert response["failed_stage"] == "promote"
    assert "photo0.json" in response["reason"]
    assert "missing image_description" in response["reason"]
    assert not list(assets.iterdir())


def test_top_gallery_collision_reason_includes_filename(
    tmp_path, capsys, monkeypatch
):
    source, published, assets, gallery = _layout(tmp_path)
    source.mkdir()
    photo = _photo(published, "photo0.jpg")
    _fake_scan(str(photo.with_suffix(".json")))
    (assets / "photo0.jpg").write_bytes(b"unrelated")
    cmd = _args(source, published, assets, gallery, "--top", "1",
                "--skip-archive", "--skip-engagement", "--apply")
    with pytest.raises(SystemExit) as exit_info:
        media_workflow_cli.main(["--log-dir", str(tmp_path / "logs"), *cmd])
    assert exit_info.value.code == 2
    response = json.loads(capsys.readouterr().out)
    assert response["failed_stage"] == "promote"
    assert "photo0.jpg" in response["reason"]
    assert (assets / "photo0.jpg").read_bytes() == b"unrelated"


def test_existing_gallery_entries_are_reordered_by_latest_scores(
    tmp_path, capsys, monkeypatch
):
    source, published, assets, gallery = _layout(tmp_path)
    source.mkdir()
    high = _photo(published, "DSC00172.jpg")
    low = _photo(published, "DSC03165.jpg")
    from image_description.sidecar import Sidecar
    for image, likes in ((high, 121), (low, 48)):
        sidecar_path = image.with_suffix(".json")
        sidecar = Sidecar.load(str(sidecar_path))
        sidecar.publish_history[0]["engagement"] = {
            "likes": likes, "reposts": 0, "comments": 0,
            "score": likes, "scanned_at": "2027-01-01T13:00:00+00:00",
        }
        sidecar.save(str(sidecar_path))
    # Existing gallery is currently in the wrong order.
    previous = [
        {"file": "/assets/images/older.jpg", "alt": "Older"},
        {"file": "/assets/images/DSC03165.jpg", "alt": "Old fishing description"},
        {"file": "/assets/images/DSC00172.jpg", "alt": "Old tree description"},
    ]
    (gallery / "gallery.json").write_text(json.dumps(previous), encoding="utf-8")
    monkeypatch.setattr(ratings_cli, "scan_sidecar",
                        lambda *a, **kw: pytest.fail("No API calls for reorder"))
    output = _run(capsys, tmp_path, _args(
        source, published, assets, gallery, "--top", "2", "--skip-archive",
        "--skip-engagement", "--apply"))
    assert output["ok"] is True
    assert output["gallery_entries_added"] == 0
    items = json.loads((gallery / "gallery.json").read_text(encoding="utf-8"))
    assert [row["file"] for row in items] == [
        "/assets/images/DSC00172.jpg",
        "/assets/images/DSC03165.jpg",
        "/assets/images/older.jpg",
    ]
    assert items[0]["alt"] == Sidecar.load(str(high.with_suffix(".json"))).image_description


def test_ranked_gallery_merge_is_idempotent(tmp_path, capsys, monkeypatch):
    source, published, assets, gallery = _layout(tmp_path)
    source.mkdir()
    for i in range(3):
        photo = _photo(published, f"photo{i}.jpg")
        _fake_scan(str(photo.with_suffix(".json")))
    monkeypatch.setattr(ratings_cli, "scan_sidecar",
                        lambda *a, **kw: pytest.fail("No engagement refresh"))
    args = _args(source, published, assets, gallery,
                 "--top", "3", "--skip-archive", "--skip-engagement", "--apply")
    first = _run(capsys, tmp_path, args)
    first_gallery = (gallery / "gallery.json").read_bytes()
    second = _run(capsys, tmp_path, args)
    assert first["gallery_entries_added"] == 3
    assert second["gallery_entries_added"] == 0
    assert first_gallery == (gallery / "gallery.json").read_bytes()
