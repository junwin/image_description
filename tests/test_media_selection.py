"""Reference-only batch creation: sources, hashtags and safety."""
import json
import os

import pytest

from image_description.media_selection import (
    SelectionError, create_selection, read_selection, revise_selection,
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


def _published(root, filename, events):
    image, sidecar = _photo(root, filename)
    data = json.loads(sidecar.read_text())
    data["publish_history"] = events
    sidecar.write_text(json.dumps(data))
    return image, sidecar


def test_ready_unpublished_platform_filter_ignores_unrelated_published_platform(tmp_path):
    root = tmp_path / "photos"
    _photo(root, "ready.jpg", ready=True)
    _photo(root, "not-ready.jpg", ready=False)
    _published(root, "mastodon.jpg", [
        {"platform": "mastodon", "post_id": "123"}])
    _published(root, "bluesky.jpg", [
        {"platform": "bluesky", "post_id": "456"}])
    _published(root, "incomplete-event.jpg", [
        {"platform": "mastodon", "post_id": ""}])
    create_selection(root, tmp_path / "mastodon.json", ready=True,
                     unpublished=True, platform="mastodon")
    assert [image.name for image, _ in read_selection(tmp_path / "mastodon.json")[1]] == [
        "bluesky.jpg", "incomplete-event.jpg", "ready.jpg"]
    create_selection(root, tmp_path / "any.json", ready=True,
                     unpublished=True)
    assert [image.name for image, _ in read_selection(tmp_path / "any.json")[1]] == [
        "incomplete-event.jpg", "ready.jpg"]


def test_seeded_discovery_is_repeatable_and_does_not_mutate_sidecars(tmp_path):
    root = tmp_path / "photos"
    for i in range(9):
        _photo(root, f"photo{i}.jpg", tags="#somerset")
    before = {p.name: p.read_bytes() for p in root.glob("*.json")}
    one = create_selection(root, tmp_path / "one.json",
                           hashtags=["somerset"], random_count=4, seed=27)
    two = create_selection(root, tmp_path / "two.json",
                           hashtags=["somerset"], random_count=4, seed=27)
    assert len(one["images"]) == 4
    assert one["images"] == two["images"]
    assert before == {p.name: p.read_bytes() for p in root.glob("*.json")}
    _photo(root, "photo9.jpg", tags="#somerset")
    assert len(read_selection(tmp_path / "one.json")[1]) == 4


def test_candidate_discovery_excludes_missing_images_and_invalid_sidecars(tmp_path):
    root = tmp_path / "photos"
    _photo(root, "healthy.jpg")
    image, _ = _photo(root, "missing.jpg")
    image.unlink()
    (root / "unrelated.json").write_text('{"not": "a sidecar"}')
    created = create_selection(root, tmp_path / "one.json",
                               ready=True, unpublished=True)
    assert [row["image"] for row in created["images"]] == ["healthy.jpg"]


def test_revision_freezes_order_and_preserves_original_batch(tmp_path):
    root = tmp_path / "photos"
    for name in ("one.jpg", "two.jpg", "three.jpg"):
        _photo(root, name)
    original_path = tmp_path / "original.json"
    original = create_selection(root, original_path,
                                images=["one.jpg", "two.jpg", "three.jpg"])
    before = original_path.read_bytes()
    selection = tmp_path / "edited.json"
    selection.write_text(json.dumps(["three.jpg", "one.jpg"]))
    output = tmp_path / "revision.json"
    revised = revise_selection(original_path, output, selection)
    assert revised["parent_batch"] == original["id"]
    assert [row["image"] for row in revised["images"]] == ["three.jpg", "one.jpg"]
    assert original_path.read_bytes() == before
    assert [p.name for p, _ in read_selection(output)[1]] == ["three.jpg", "one.jpg"]
    with pytest.raises(FileExistsError):
        revise_selection(original_path, output, selection)


@pytest.mark.parametrize("items", [
    ["one.jpg", "one.jpg"],
    ["not-from-parent.jpg"],
    ["../one.jpg"],
    [],
    [{"image": "one.jpg", "sidecar": "different.json"}],
])
def test_revision_rejects_invalid_ordered_selection(tmp_path, items):
    root = tmp_path / "photos"
    _photo(root, "one.jpg")
    create_selection(root, tmp_path / "original.json", images=["one.jpg"])
    selection = tmp_path / "edited.json"
    selection.write_text(json.dumps(items))
    with pytest.raises(SelectionError):
        revise_selection(tmp_path / "original.json", tmp_path / "revision.json",
                         selection)
    assert not (tmp_path / "revision.json").exists()


def test_batch_creation_rejects_ambiguous_candidate_arguments(tmp_path):
    root = tmp_path / "photos"
    _photo(root, "one.jpg")
    with pytest.raises(SelectionError, match="requires --unpublished"):
        create_selection(root, tmp_path / "bad1.json", ready=True, platform="mastodon")
    with pytest.raises(SelectionError, match="Candidate filters"):
        create_selection(root, tmp_path / "bad2.json", ready=True, images=["one.jpg"])
    with pytest.raises(SelectionError, match="seed"):
        create_selection(root, tmp_path / "bad3.json", ready=True, seed=5)
    with pytest.raises(SelectionError, match="positive"):
        create_selection(root, tmp_path / "bad4.json", ready=True, random_count=0)


def test_cli_batch_create_and_revise_preserve_order(tmp_path, capsys):
    from image_description.cli import media_workflow_cli
    root = tmp_path / "photos"
    _photo(root, "one.jpg")
    _photo(root, "two.jpg")
    _photo(root, "three.jpg")
    original = tmp_path / "original.json"
    media_workflow_cli.main([
        "--log-dir", str(tmp_path / "logs"),
        "batch-create", "--root", str(root), "--ready", "--unpublished",
        "--random", "3", "--seed", "11", "--output", str(original),
    ])
    created = json.loads(capsys.readouterr().out)
    assert created["ok"] is True
    assert created["count"] == 3
    listed = [entry["image"] for entry in json.loads(original.read_text())["images"]]
    selection = tmp_path / "selected.json"
    selection.write_text(json.dumps(list(reversed(listed[:2]))))
    revised_path = tmp_path / "revision.json"
    media_workflow_cli.main([
        "--log-dir", str(tmp_path / "logs"), "batch-revise",
        "--manifest", str(original),
        "--selection", str(selection),
        "--output", str(revised_path),
    ])
    revised = json.loads(capsys.readouterr().out)
    assert revised["ok"] is True
    assert revised["count"] == 2
    assert [image.name for image, _ in read_selection(revised_path)[1]] == [
        name for name in reversed(listed[:2])
    ]
    assert revised["parent_batch"] == created["batch"]
