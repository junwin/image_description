"""Reference-only batch creation: sources, hashtags and safety."""
import json
import os

import pytest

from image_description.media_selection import (
    SelectionError, create_selection, read_selection,
)


def _photo(root, name, tags=None, ready=True):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"example jpeg bytes")
    sidecar = path.with_suffix(".json")
    sidecar.write_text(json.dumps({
        "image_filename": path.name,
        "hashtags": tags or "",
        "can_publish": ready,
        "publish_history": [],
    }))
    return path, sidecar


def test_selection_from_explicit_images_and_sidecars_preserves_order(tmp_path):
    root = tmp_path / "photos"
    _photo(root, "one.jpg")
    _photo(root, "two.jpg")
    dest = tmp_path / "batch.json"
    result = create_selection(root, dest, images=["two.jpg"], sidecars=["one.json"])
    assert [x["image"] for x in result["images"]] == ["two.jpg", "one.jpg"]
    assert [x.name for x, _ in read_selection(dest)[1]] == ["two.jpg", "one.jpg"]
    assert (root / "one.jpg").exists()
    with pytest.raises(SelectionError, match="exists"):
        create_selection(root, dest, images=["one.jpg"])


def test_hashtag_selection_frozen_and_case_insensitive(tmp_path):
    root = tmp_path / "photos"
    _photo(root, "one.jpg", "#nature #Somerset")
    _photo(root, "two.jpg", "#nature")
    dest = tmp_path / "batch.json"
    create_selection(root, dest, hashtags=["#NATURE", "somerset"])
    assert [x.name for x, _ in read_selection(dest)[1]] == ["one.jpg"]
    _photo(root, "three.jpg", "#nature #somerset")
    assert [x.name for x, _ in read_selection(dest)[1]] == ["one.jpg"]


def test_agent_selection_deduplicates_and_rejects_identity_mismatch(tmp_path):
    root = tmp_path / "photos"
    _photo(root, "one.jpg")
    _photo(root, "two.jpg")
    agent = tmp_path / "agent.json"
    agent.write_text(json.dumps(["two.jpg", "two.jpg", "one.jpg"]))
    create_selection(root, tmp_path / "good.json", agent_selection=agent)
    assert len(read_selection(tmp_path / "good.json")[1]) == 2
    agent.write_text(json.dumps([{"image": "two.jpg", "sidecar": "one.json"}]))
    with pytest.raises(SelectionError, match="disagree"):
        create_selection(root, tmp_path / "bad.json", agent_selection=agent)


def test_rejects_traversal_and_symlink_selection(tmp_path):
    root = tmp_path / "photos"
    _photo(root, "one.jpg")
    outer = tmp_path / "outside.jpg"
    outer.write_bytes(b"secret")
    (root / "link.jpg").symlink_to(outer)
    with pytest.raises(SelectionError):
        create_selection(root, tmp_path / "bad1.json", images=["../outside.jpg"])
    with pytest.raises(SelectionError):
        create_selection(root, tmp_path / "bad2.json", images=["link.jpg"])


def test_sidecar_must_keep_matching_original(tmp_path):
    root = tmp_path / "photos"
    _photo(root, "one.jpg")
    dest = tmp_path / "batch.json"
    create_selection(root, dest, images=["one.jpg"])
    (root / "one.json").write_text(json.dumps({"image_filename": "different.jpg"}))
    with pytest.raises(SelectionError, match="missing"):
        read_selection(dest)
