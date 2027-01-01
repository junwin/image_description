"""Published image/sidecar move safety and workflow tests."""
import json
import os
from pathlib import Path

import pytest

from image_description.published_move import (
    PublishedMoveError, plan_published_move, move_published,
)
from image_description.cli import media_workflow_cli


def make_group(source: Path, stem: str, *, published=True, extensions=(".jpg",),
               social=False):
    source.mkdir(parents=True, exist_ok=True)
    sc = source / (stem + ".json")
    sc.write_text(json.dumps({
        "image_filename": stem + extensions[0],
        "image_relative_path": "",
        "publish_history": ([{"platform": "mastodon", "post_id": "123"}]
                            if published else []),
        "can_publish": False,
    }), encoding="utf-8")
    for ext in extensions:
        (source / (stem + ext)).write_bytes((stem + ext).encode())
    if social:
        (source / (stem + ".social.json")).write_text('{"platforms": {}}')
    return sc


def test_plan_dry_run_does_not_modify_files(tmp_path):
    source, dest = tmp_path / "a", tmp_path / "b"
    published = make_group(source, "published", social=True,
                           extensions=(".jpg", ".png"))
    pending = make_group(source, "pending", published=False)
    before = {p.name: p.read_bytes() for p in source.iterdir()}
    plan = plan_published_move(source, dest)
    assert plan["published"] == 1
    assert plan["skipped"] == 1
    assert plan["files"] == 4
    assert {p.name: p.read_bytes() for p in source.iterdir()} == before
    assert not dest.exists()


def test_apply_moves_all_associated_files_without_changing_metadata(tmp_path):
    source, dest = tmp_path / "a", tmp_path / "b"
    sidecar = make_group(source, "photo", social=True,
                         extensions=(".jpg", ".png"))
    old_data = sidecar.read_bytes()
    make_group(source, "draft", published=False)
    plan = plan_published_move(source, dest)
    result = move_published(plan)
    assert result == {"moved": 1, "files_moved": 4, "skipped": 1}
    assert sorted(p.name for p in dest.iterdir()) == [
        "photo.jpg", "photo.json", "photo.png", "photo.social.json"
    ]
    assert (dest / "photo.json").read_bytes() == old_data
    assert (source / "draft.json").exists()
    assert (source / "draft.jpg").exists()
    assert not sidecar.exists()


def test_existing_destination_collision_blocks_everything(tmp_path):
    source, dest = tmp_path / "a", tmp_path / "b"
    make_group(source, "one")
    make_group(source, "two")
    dest.mkdir()
    (dest / "two.jpg").write_bytes(b"existing")
    with pytest.raises(PublishedMoveError, match="conflicting"):
        plan_published_move(source, dest)
    assert (source / "one.jpg").exists()
    assert (dest / "two.jpg").read_bytes() == b"existing"


def test_missing_published_image_fails_closed(tmp_path):
    source, dest = tmp_path / "a", tmp_path / "b"
    sc = make_group(source, "orphan")
    sc.with_suffix(".jpg").unlink()
    with pytest.raises(PublishedMoveError, match="no adjacent"):
        plan_published_move(source, dest)


def test_unpublished_sidecars_are_not_moved(tmp_path):
    source, dest = tmp_path / "a", tmp_path / "b"
    make_group(source, "draft", published=False)
    plan = plan_published_move(source, dest)
    assert plan["published"] == 0
    assert plan["skipped"] == 1
    assert move_published(plan)["moved"] == 0
    assert not dest.exists()


def test_runtime_failure_rolls_back_files(tmp_path, monkeypatch):
    source, dest = tmp_path / "a", tmp_path / "b"
    make_group(source, "one")
    make_group(source, "two")
    original_link = os.link
    calls = []
    def flaky_link(src, dst, *args, **kwargs):
        calls.append((str(src), str(dst)))
        if str(dst).endswith("two.jpg"):
            raise OSError("simulated failure")
        return original_link(src, dst, *args, **kwargs)
    monkeypatch.setattr(os, "link", flaky_link)
    plan = plan_published_move(source, dest)
    with pytest.raises(PublishedMoveError, match="rolled back"):
        move_published(plan)
    assert sorted(p.name for p in source.iterdir()) == [
        "one.jpg", "one.json", "two.jpg", "two.json"
    ]
    assert not dest.exists()


def test_move_workflow_default_preview_and_apply(tmp_path, capsys):
    source, dest = tmp_path / "a", tmp_path / "b"
    make_group(source, "photo")
    prefix = ["--log-dir", str(tmp_path / "logs"),
              "move-published", "--source", str(source), "--destination", str(dest)]
    media_workflow_cli.main(prefix)
    preview = json.loads(capsys.readouterr().out)
    assert preview["ok"] is True
    assert preview["dry_run"] is True
    assert preview["files_to_move"] == 2
    assert not dest.exists()
    media_workflow_cli.main(prefix + ["--apply"])
    applied = json.loads(capsys.readouterr().out)
    assert applied["ok"] is True
    assert applied["files_moved"] == 2
    assert (dest / "photo.jpg").exists()
    assert Path(applied["log_path"]).is_file()
