"""Storyboard selection and ordering regressions (no FFmpeg required)."""
import json
from pathlib import Path

import pytest
from PIL import Image

from image_description.cli import marie_batch_cli, marie_video_cli
from image_description.marie_storyboard import (
    StoryboardError, default_storyboard, file_sha256, read_storyboard,
    save_storyboard, validate_storyboard,
)
from image_description.marie_workspace import batch_paths

BATCH = "batch-cbf6e10ca08f"


@pytest.fixture
def prepared(tmp_path):
    paths = batch_paths(BATCH, tmp_path)
    paths.incoming.mkdir(parents=True)
    paths.reel_images.mkdir(parents=True)
    for n in range(1, 7):
        Image.new("RGB", (64, 96), "white").save(
            paths.incoming / f"original-{n:03d}.jpg"
        )
        Image.new("RGB", (108, 192), "white").save(
            paths.reel_images / f"{n:03d}-product photo.jpg"
        )
    return paths


def test_default_storyboard_lists_all_images_in_filename_order(prepared):
    board = default_storyboard(BATCH, prepared.reel_images)
    assert [x["filename"][:3] for x in board["images"]] == [
        "001", "002", "003", "004", "005", "006"
    ]
    assert all(x["enabled"] for x in board["images"])
    assert len(validate_storyboard(board, prepared.reel_images, BATCH)) == 6


def test_reorder_exclude_and_atomic_save(prepared):
    board = default_storyboard(BATCH, prepared.reel_images)
    board["images"] = list(reversed(board["images"]))
    board["images"][1]["enabled"] = False
    sha = save_storyboard(prepared.storyboard, board, prepared.reel_images, BATCH)
    assert sha == file_sha256(prepared.storyboard)
    reloaded = read_storyboard(prepared.storyboard, prepared.reel_images, BATCH)
    selected = validate_storyboard(reloaded, prepared.reel_images, BATCH)
    assert [p.name[:3] for p in selected] == ["006", "004", "003", "002", "001"]
    assert [p.name[:3] for p in prepared_images_check(prepared.reel_images)] == [
        "001", "002", "003", "004", "005", "006"
    ]
    assert not list(prepared.storyboard.parent.glob("*.tmp"))


def prepared_images_check(folder):
    return sorted(folder.glob("*.jpg"))


def test_prevent_duplicate_missing_or_path_traversal(prepared):
    board = default_storyboard(BATCH, prepared.reel_images)
    board["images"][1]["filename"] = board["images"][0]["filename"]
    with pytest.raises(StoryboardError, match="Duplicate"):
        validate_storyboard(board, prepared.reel_images, BATCH)
    board = default_storyboard(BATCH, prepared.reel_images)
    board["images"].pop()
    with pytest.raises(StoryboardError, match="inventory differs"):
        validate_storyboard(board, prepared.reel_images, BATCH)
    board = default_storyboard(BATCH, prepared.reel_images)
    board["images"][0]["filename"] = "../photo.jpg"
    with pytest.raises(StoryboardError, match="Invalid storyboard filename"):
        validate_storyboard(board, prepared.reel_images, BATCH)
    board = default_storyboard(BATCH, prepared.reel_images)
    for item in board["images"]:
        item["enabled"] = False
    with pytest.raises(StoryboardError, match="At least one"):
        validate_storyboard(board, prepared.reel_images, BATCH)


def test_optimistic_lock_rejects_stale_edits(prepared):
    board = default_storyboard(BATCH, prepared.reel_images)
    current = save_storyboard(prepared.storyboard, board, prepared.reel_images, BATCH)
    board["images"].reverse()
    updated = save_storyboard(prepared.storyboard, board, prepared.reel_images,
                              BATCH, expected_sha=current)
    assert current != updated
    with pytest.raises(StoryboardError, match="modified by another editor"):
        save_storyboard(prepared.storyboard, board, prepared.reel_images,
                        BATCH, expected_sha=current)
    with pytest.raises(StoryboardError, match="already exists"):
        save_storyboard(prepared.storyboard, board, prepared.reel_images, BATCH)


def test_optional_sidecar_summary_is_reused_without_ai(prepared):
    photo = prepared.reel_images / "001-product photo.jpg"
    photo.with_suffix(".json").write_text(json.dumps({
        "image_description": "Cream knitted cardigan."
    }), encoding="utf-8")
    board = default_storyboard(BATCH, prepared.reel_images)
    assert board["images"][0]["summary"] == "Cream knitted cardigan."


def test_batch_storyboard_commands_and_reel_forwarding(prepared, monkeypatch, capsys, tmp_path):
    prefix = ["--workspace", str(tmp_path), "--batch", BATCH]
    marie_batch_cli.main(prefix + ["storyboard", "--create"])
    created = json.loads(capsys.readouterr().out)
    assert created["storyboard"]["images"][0]["filename"].startswith("001")
    assert created["sha256"]
    updated = created["storyboard"]
    updated["images"].reverse()
    updated["images"][0]["enabled"] = False
    update_path = tmp_path / "updated.json"
    update_path.write_text(json.dumps(updated), encoding="utf-8")
    marie_batch_cli.main(prefix + [
        "storyboard", "--update-from", str(update_path),
        "--expected-sha", created["sha256"],
    ])
    saved = json.loads(capsys.readouterr().out)
    assert saved["storyboard"]["images"][0]["filename"].startswith("006")
    captured = []
    monkeypatch.setattr(marie_batch_cli, "video_main", lambda argv: captured.append(argv))
    marie_batch_cli.main(prefix + ["reel", "--seconds-per-image", "5"])
    assert captured
    assert captured[0][captured[0].index("--storyboard") + 1] == str(prepared.storyboard)
    assert captured[0][captured[0].index("--expected-images") + 1] == "6"


def test_video_uses_manifest_order_after_full_inventory_check(prepared, monkeypatch, tmp_path):
    board = default_storyboard(BATCH, prepared.reel_images)
    board["images"].reverse()
    board["images"][1]["enabled"] = False
    save_storyboard(prepared.storyboard, board, prepared.reel_images, BATCH)
    captured = []
    monkeypatch.setattr(marie_video_cli.shutil, "which", lambda name: f"/usr/bin/{name}")
    def run(command, **kwargs):
        if command[0] == "ffprobe":
            return type("Result", (), {"stdout": "25.0"})()
        captured.append(command)
        Path(command[-1]).write_bytes(b"video")
    monkeypatch.setattr(marie_video_cli.subprocess, "run", run)
    output = tmp_path / "selected.mp4"
    marie_video_cli.main([
        str(prepared.reel_images), "--storyboard", str(prepared.storyboard),
        "--output", str(output), "--seconds-per-image", "5",
        "--expected-images", "6",
    ])
    command = captured[0]
    input_files = [command[i + 1] for i, token in enumerate(command) if token == "-i"]
    # The second entry in reverse order (005) was excluded.
    assert [Path(name).name[:3] for name in input_files] == [
        "006", "004", "003", "002", "001"
    ]
    assert command[command.index("-t") + 1] == "25.0"


def test_stale_inventory_blocks_render(prepared):
    board = default_storyboard(BATCH, prepared.reel_images)
    save_storyboard(prepared.storyboard, board, prepared.reel_images, BATCH)
    Image.new("RGB", (108, 192)).save(prepared.reel_images / "007-new.jpg")
    with pytest.raises(StoryboardError, match="inventory differs"):
        read_storyboard(prepared.storyboard, prepared.reel_images, BATCH)
