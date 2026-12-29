"""Validated, atomic storyboard manifests for ordered media selection.

The manifest stores references to prepared media, never copies or renames originals.
Its ordering and enabled flags are shared by Reel and future publishing workflows.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png"})


class StoryboardError(ValueError):
    """Invalid or stale storyboard data."""


def prepared_images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        raise StoryboardError(f"Prepared image directory not found: {folder}")
    return sorted(
        (p for p in folder.iterdir()
         if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES),
        key=lambda p: p.name.casefold(),
    )


def _summary(photo: Path) -> str:
    sidecar = photo.with_suffix(".json")
    if not sidecar.is_file():
        return ""
    try:
        metadata = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    if not isinstance(metadata, dict):
        return ""
    for key in ("image_description", "enhanced_description"):
        value = metadata.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()[:240]
    return ""


def default_storyboard(batch: str, folder: Path) -> dict:
    photos = prepared_images(folder)
    if not photos:
        raise StoryboardError("Cannot create a storyboard without prepared images")
    return {
        "version": 1,
        "batch": batch,
        "images": [
            {"filename": photo.name, "enabled": True, "summary": _summary(photo)}
            for photo in photos
        ],
    }


def validate_storyboard(manifest: dict, folder: Path, batch: str | None = None) -> list[Path]:
    """Require a complete inventory; exclude images only by explicit enabled=false."""
    if not isinstance(manifest, dict) or manifest.get("version") != 1:
        raise StoryboardError("Storyboard must have version 1")
    if not isinstance(manifest.get("batch"), str) or not manifest["batch"]:
        raise StoryboardError("Storyboard requires a batch identifier")
    if batch is not None and manifest["batch"] != batch:
        raise StoryboardError("Storyboard belongs to a different batch")
    items = manifest.get("images")
    if not isinstance(items, list) or not items:
        raise StoryboardError("Storyboard images must be a nonempty list")
    available = prepared_images(folder)
    available_names = {p.name for p in available}
    seen: set[str] = set()
    selected: list[Path] = []
    for item in items:
        if not isinstance(item, dict):
            raise StoryboardError("Each storyboard image must be an object")
        filename = item.get("filename")
        if (not isinstance(filename, str) or not filename
                or filename in (".", "..") or Path(filename).name != filename
                or "/" in filename or "\\" in filename
                or Path(filename).suffix.lower() not in IMAGE_SUFFIXES):
            raise StoryboardError(f"Invalid storyboard filename: {filename!r}")
        if filename in seen:
            raise StoryboardError(f"Duplicate storyboard image: {filename}")
        seen.add(filename)
        if type(item.get("enabled")) is not bool:
            raise StoryboardError(f"Image {filename} requires a boolean enabled flag")
        if not isinstance(item.get("summary", ""), str):
            raise StoryboardError(f"Image {filename} summary must be text")
        if item["enabled"]:
            selected.append(folder / filename)
    if seen != available_names:
        missing = sorted(available_names - seen)
        extra = sorted(seen - available_names)
        raise StoryboardError(
            f"Storyboard inventory differs from prepared images: missing={missing}; extra={extra}. "
            "Refresh or recreate the storyboard deliberately."
        )
    if not selected:
        raise StoryboardError("At least one image must be enabled")
    return selected


def read_storyboard(path: Path, folder: Path, batch: str | None = None) -> dict:
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise StoryboardError(f"Cannot read storyboard: {path}") from error
    validate_storyboard(manifest, folder, batch)
    return manifest


def file_sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_storyboard(
    path: Path, manifest: dict, folder: Path, batch: str,
    *, expected_sha: str | None = None, overwrite: bool = False,
) -> str:
    """Write only valid manifests, atomically; optional optimistic lock for editors."""
    validate_storyboard(manifest, folder, batch)
    current_sha = file_sha256(path)
    if current_sha is not None and not overwrite and expected_sha is None:
        raise StoryboardError("Storyboard already exists; provide its expected SHA to edit")
    if expected_sha is not None and current_sha != expected_sha:
        raise StoryboardError("Storyboard was modified by another editor; reload before saving")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    temp_name = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", prefix=f".{path.stem}-", suffix=".tmp",
            dir=path.parent, delete=False,
        ) as tmp:
            temp_name = tmp.name
            tmp.write(payload)
        os.replace(temp_name, path)
    finally:
        if temp_name is not None and os.path.exists(temp_name):
            os.unlink(temp_name)
    return hashlib.sha256(payload).hexdigest()
