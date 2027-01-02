"""Immutable, reference-only media collections from images and JSON sidecars.

Batches here are snapshots of *references*, not copies. They are distinct
from the Marie-Parie attachment batch layout and do not alter that workflow.
"""
from __future__ import annotations

import json
import os
import random
import tempfile
import uuid
from pathlib import Path

IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"})


class SelectionError(ValueError):
    pass


def _within(root: Path, value: str, *, suffixes: set[str] | frozenset[str]) -> Path:
    if not isinstance(value, str) or not value or Path(value).is_absolute():
        raise SelectionError("Selection paths must be nonempty and relative to the source root")
    path = root / value
    # Reject symlinks at every level, including folders, not just leaf entries.
    current = root
    for piece in Path(value).parts:
        if piece == "..":
            raise SelectionError("Parent traversal is forbidden")
        current = current / piece
        if current.is_symlink():
            raise SelectionError("Symbolic links are not accepted")
    if not path.is_file() or path.suffix.lower() not in suffixes:
        raise SelectionError("Selected file missing or has unsupported type")
    resolved = path.resolve()
    if not resolved.is_relative_to(root):
        raise SelectionError("Selected path escaped the source root")
    return resolved


def _rel(root: Path, path: Path) -> str:
    return path.relative_to(root).as_posix()


def _metadata(sidecar: Path) -> dict:
    try:
        data = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise SelectionError("Unreadable sidecar JSON") from error
    if not isinstance(data, dict):
        raise SelectionError("Sidecar must contain a JSON object")
    return data


def _image_for_sidecar(root: Path, sidecar: Path, data: dict) -> Path:
    candidates = []
    rel = data.get("image_relative_path")
    filename = data.get("image_filename")
    if isinstance(rel, str) and rel:
        candidates.append(rel)
    elif isinstance(filename, str) and filename:
        # Image filenames are typically next to their sidecar.
        candidates.append((sidecar.parent / filename).relative_to(root).as_posix())
    else:
        candidates.extend(
            (sidecar.with_suffix(ext).relative_to(root).as_posix()
             for ext in sorted(IMAGE_EXTENSIONS)
             if sidecar.with_suffix(ext).is_file())
        )
    if len(candidates) != 1:
        raise SelectionError("Sidecar has no unique image reference")
    return _within(root, candidates[0], suffixes=IMAGE_EXTENSIONS)


def _sidecar_for_image(root: Path, image: Path) -> Path | None:
    candidate = image.with_suffix(".json")
    if not candidate.exists():
        return None
    return _within(root, _rel(root, candidate), suffixes={".json"})


def _tags(data: dict) -> set[str]:
    values = data.get("hashtags") or []
    if isinstance(values, str):
        values = values.replace(",", " ").split()
    if not isinstance(values, list):
        return set()
    return {str(value).strip().casefold().lstrip("#") for value in values
            if isinstance(value, str) and value.strip().lstrip("#")}


def create_selection(
    root: str | Path, destination: str | Path, *,
    images: list[str] | None = None,
    sidecars: list[str] | None = None,
    hashtags: list[str] | None = None,
    agent_selection: str | Path | None = None,
    ready: bool = False, unpublished: bool = False,
    platform: str | None = None, random_count: int | None = None,
    seed: int | None = None,
) -> dict:
    """Freeze selected paths in order; never copy/move/edit source files."""
    root = Path(root).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise SelectionError("Source root must be a directory")
    destination = Path(destination).expanduser().absolute()
    if destination.exists():
        raise SelectionError("Selection manifest already exists; choose a new output path")
    if platform and not unpublished:
        raise SelectionError("--platform requires --unpublished")
    if random_count is not None and random_count < 1:
        raise SelectionError("--random must be positive")
    if seed is not None and random_count is None:
        raise SelectionError("--seed requires --random")
    if (ready or unpublished or random_count is not None) and (
        images or sidecars or agent_selection is not None
    ):
        raise SelectionError("Candidate filters cannot be combined with explicit selections")
    entries: list[dict] = []
    seen: set[str] = set()

    def add(image: Path, sidecar: Path | None):
        key = _rel(root, image)
        if key in seen:
            return
        if sidecar and _image_for_sidecar(root, sidecar, _metadata(sidecar)) != image:
            raise SelectionError("Image and sidecar identities disagree")
        seen.add(key)
        entries.append({"image": key, "sidecar": _rel(root, sidecar) if sidecar else None})

    for value in images or []:
        image = _within(root, value, suffixes=IMAGE_EXTENSIONS)
        add(image, _sidecar_for_image(root, image))
    for value in sidecars or []:
        sc = _within(root, value, suffixes={".json"})
        add(_image_for_sidecar(root, sc, _metadata(sc)), sc)
    if agent_selection is not None:
        selection_file = Path(agent_selection).expanduser().resolve(strict=True)
        supplied = json.loads(selection_file.read_text(encoding="utf-8"))
        if not isinstance(supplied, list):
            raise SelectionError("Agent selection must be a JSON array")
        for entry in supplied:
            if isinstance(entry, str):
                image = _within(root, entry, suffixes=IMAGE_EXTENSIONS)
                add(image, _sidecar_for_image(root, image))
            elif isinstance(entry, dict) and isinstance(entry.get("image"), str):
                image = _within(root, entry["image"], suffixes=IMAGE_EXTENSIONS)
                sc = (_within(root, entry["sidecar"], suffixes={".json"})
                      if entry.get("sidecar") else _sidecar_for_image(root, image))
                if sc and _image_for_sidecar(root, sc, _metadata(sc)) != image:
                    raise SelectionError("Agent image and sidecar identities disagree")
                add(image, sc)
            else:
                raise SelectionError("Agent selection entries must be image paths or image/sidecar pairs")
    # Dynamic discovery is evaluated only while creating the batch. Once
    # written, the manifest's ordered images[] list is authoritative.
    if hashtags or ready or unpublished:
        wanted = {h.strip().casefold().lstrip("#")
                  for h in hashtags or [] if h.strip().lstrip("#")}
        if hashtags and not wanted:
            raise SelectionError("Empty hashtag query")
        candidates = []
        for sc in sorted(root.rglob("*.json"), key=lambda p: p.as_posix().casefold()):
            if sc.name.endswith(".social.json") or sc.is_symlink():
                continue
            try:
                safe_sc = _within(root, _rel(root, sc), suffixes={".json"})
                metadata = _metadata(safe_sc)
                if wanted and not wanted.issubset(_tags(metadata)):
                    continue
                if ready and metadata.get("can_publish") is not True:
                    continue
                if unpublished:
                    history = metadata.get("publish_history", [])
                    if not isinstance(history, list):
                        continue
                    already = any(
                        isinstance(event, dict)
                        and str(event.get("platform") or "").strip()
                        and str(event.get("post_id") or "").strip()
                        and (platform is None or
                             str(event["platform"]).casefold() == platform.casefold())
                        for event in history
                    )
                    if already:
                        continue
                image = _image_for_sidecar(root, safe_sc, metadata)
                candidates.append((image, safe_sc))
            except SelectionError:
                # An unrelated or malformed sidecar cannot block discovery.
                continue
        if random_count is not None:
            # Determinism comes from stable candidate enumeration and an
            # optional seed; order of the sample is the canonical batch order.
            candidates = random.Random(seed).sample(
                candidates, min(random_count, len(candidates)))
        for image, sc in candidates:
            add(image, sc)
    elif random_count is not None:
        raise SelectionError("--random requires --ready, --unpublished, or --hashtag")
    if not entries:
        raise SelectionError("Selection contains no images")
    result = {"version": 1, "id": "batch-" + uuid.uuid4().hex[:12],
              "source_root": str(root), "images": entries}
    _write_manifest(destination, result)
    return result


def _write_manifest(destination: Path, result: dict) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Atomic creation: never silently overwrite an existing selection.
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8",
                                         dir=destination.parent, delete=False) as stream:
            temp = Path(stream.name)
            json.dump(result, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
        # Atomically create the manifest without replacing an existing file.
        os.link(temp, destination)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def revise_selection(
    manifest: str | Path, destination: str | Path,
    selection: str | Path,
) -> dict:
    """Create a new canonical batch revision from ordered subset references.

    The editing input is a JSON array of root-relative image path strings,
    or {"image": "..."} objects. It cannot introduce new images, change
    sidecar identity, or alter the source batch. An empty selection is
    rejected; images[] order is the sole order definition.
    """
    source = Path(manifest).expanduser().resolve(strict=True)
    root, original = read_selection(source)
    allowed = {
        _rel(root, image): {
            "image": _rel(root, image),
            "sidecar": _rel(root, sc) if sc is not None else None,
        }
        for image, sc in original
    }
    try:
        chosen = json.loads(Path(selection).expanduser().read_text(encoding="utf-8"))
    except (ValueError, OSError) as error:
        raise SelectionError("Cannot read ordered revision selection") from error
    if not isinstance(chosen, list) or not chosen:
        raise SelectionError("Ordered revision selection must be a nonempty JSON array")
    images = []
    seen = set()
    for item in chosen:
        name = item if isinstance(item, str) else (
            item.get("image") if isinstance(item, dict) and
            set(item) == {"image"} else None)
        if not isinstance(name, str) or name not in allowed:
            raise SelectionError("Revision contains an image outside the source batch")
        if name in seen:
            raise SelectionError("Revision contains duplicate images")
        seen.add(name)
        images.append(dict(allowed[name]))
    result = {
        "version": 1, "id": "batch-" + uuid.uuid4().hex[:12],
        "source_root": str(root), "images": images,
        "parent_batch": json.loads(source.read_text(encoding="utf-8"))["id"],
    }
    _write_manifest(Path(destination).expanduser().absolute(), result)
    return result


def read_selection(manifest: str | Path) -> tuple[Path, list[tuple[Path, Path | None]]]:
    try:
        data = json.loads(Path(manifest).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise SelectionError("Cannot read selection manifest") from error
    if not isinstance(data, dict) or data.get("version") != 1:
        raise SelectionError("Unsupported selection manifest")
    root = Path(data.get("source_root", "")).expanduser().resolve(strict=True)
    if not root.is_dir() or not isinstance(data.get("images"), list) or not data["images"]:
        raise SelectionError("Invalid selection source or empty collection")
    pairs = []
    seen = set()
    for item in data["images"]:
        if not isinstance(item, dict):
            raise SelectionError("Invalid selection entry")
        image = _within(root, item.get("image"), suffixes=IMAGE_EXTENSIONS)
        sidecar = (_within(root, item["sidecar"], suffixes={".json"})
                   if item.get("sidecar") else None)
        if image in seen:
            raise SelectionError("Duplicate image in selection")
        seen.add(image)
        if sidecar and _image_for_sidecar(root, sidecar, _metadata(sidecar)) != image:
            raise SelectionError("Sidecar no longer matches selected image")
        pairs.append((image, sidecar))
    return root, pairs
