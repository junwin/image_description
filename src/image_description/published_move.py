"""Move already-published sidecars and their adjacent photograph files safely.

This intentionally does NOT depend on sidecar image identity metadata: historic
sidecars may have incomplete or stale image_relative_path values. We identify
adjacent photographs by the exact sidecar stem, never by glob prefixes.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")
OPTIONAL_SUFFIXES = (".social.json",)


class PublishedMoveError(ValueError):
    pass


@dataclass(frozen=True)
class MoveGroup:
    sidecar: Path
    files: tuple[Path, ...]


def _regular_file(path: Path) -> bool:
    return path.is_file() and not path.is_symlink()


def plan_published_move(source: str | Path, destination: str | Path) -> dict:
    """Plan without writing; abort on missing images, ambiguity, or collisions.

    Non-published JSON files stay in source. A valid publishing event requires
    a platform and a post_id; can_publish alone is not proof of publication.
    """
    source = Path(source).expanduser().absolute()
    destination = Path(destination).expanduser().absolute()
    if not source.is_dir() or source.is_symlink():
        raise PublishedMoveError("Source must be an existing non-symlink directory")
    if destination.is_symlink():
        raise PublishedMoveError("Destination may not be a symbolic link")
    source_real = source.resolve()
    destination_real = destination.resolve()
    if source_real == destination_real:
        raise PublishedMoveError("Source and destination must differ")
    # A normal use case is output/ -> output/published_work/:
    # only direct files from output are inspected, never the nested directory.
    if destination_real in source_real.parents:
        raise PublishedMoveError("Source must not be nested inside the destination")
    if destination.exists() and not destination.is_dir():
        raise PublishedMoveError("Destination exists but is not a directory")
    if not destination.exists() and not destination.parent.is_dir():
        raise PublishedMoveError("Destination parent must exist")

    groups: list[MoveGroup] = []
    skipped = 0
    # Only direct children: avoids unexpected recursive moves and maintains
    # the existing folder-A -> folder-B semantics.
    for sidecar in sorted(source.glob("*.json"), key=lambda p: p.name.casefold()):
        if sidecar.name.endswith(".social.json"):
            continue
        if not _regular_file(sidecar):
            raise PublishedMoveError("Unexpected symlink or non-file JSON sidecar")
        try:
            data = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise PublishedMoveError("Unreadable sidecar JSON; aborting move") from error
        if not isinstance(data, dict):
            # JSON arrays such as gallery.json are not image sidecars.
            skipped += 1
            continue
        history = data.get("publish_history")
        if not isinstance(history, list) or not any(
            isinstance(event, dict)
            and str(event.get("platform") or "").strip()
            and str(event.get("post_id") or "").strip()
            for event in history
        ):
            skipped += 1
            continue

        stem = sidecar.stem
        image_files = tuple(
            p for p in source.iterdir()
            if p.name.casefold() in {
                (stem + suffix).casefold() for suffix in IMAGE_SUFFIXES
            }
        )
        if not image_files:
            raise PublishedMoveError(
                f"Published sidecar has no adjacent JPG/PNG image: {sidecar.name}")
        if any(not _regular_file(p) for p in image_files):
            raise PublishedMoveError("Image symlink or non-file is not allowed")
        optional = tuple(
            p for p in (source / (stem + suffix) for suffix in OPTIONAL_SUFFIXES)
            if p.exists() or p.is_symlink()
        )
        if any(not _regular_file(p) for p in optional):
            raise PublishedMoveError("Social metadata symlink or non-file is not allowed")
        files = (sidecar, *sorted(image_files, key=lambda p: p.name.casefold()), *optional)
        groups.append(MoveGroup(sidecar=sidecar, files=files))

    files = [p for group in groups for p in group.files]
    if len({p.name.casefold() for p in files}) != len(files):
        raise PublishedMoveError("Duplicate or ambiguous case-insensitive filenames")
    if destination.exists():
        existing = {p.name.casefold() for p in destination.iterdir()}
        conflicting = [p.name for p in files if p.name.casefold() in existing]
        if conflicting:
            raise PublishedMoveError(
                "Destination already contains conflicting files: "
                + ", ".join(sorted(conflicting)[:8]))
    return {"source": source, "destination": destination,
            "groups": groups, "published": len(groups),
            "skipped": skipped, "files": len(files)}


def move_published(plan: dict, *, on_event=None) -> dict:
    """Execute a validated plan using no-overwrite hardlinks then unlink.

    All groups are preflighted before any writes. On a runtime failure,
    files already moved in this invocation are rolled back. This operation
    requires source/destination to share a filesystem; EXDEV fails safely.
    It leaves sidecar JSON contents unchanged.
    """
    source: Path = plan["source"]
    destination: Path = plan["destination"]
    # Replan immediately before mutation, catching changed source files and
    # new destination collisions after user reviewed the dry run.
    current = plan_published_move(source, destination)
    if [(g.sidecar.name, tuple(p.name for p in g.files)) for g in current["groups"]] != [
        (g.sidecar.name, tuple(p.name for p in g.files)) for g in plan["groups"]
    ]:
        raise PublishedMoveError("Published file inventory changed; preview again")
    if not current["groups"]:
        return {"moved": 0, "files_moved": 0, "skipped": current["skipped"]}

    created_directory = False
    if not destination.exists():
        destination.mkdir()
        created_directory = True
    moved: list[tuple[Path, Path]] = []
    try:
        for group in current["groups"]:
            for original in group.files:
                target = destination / original.name
                # Atomic no-clobber link, avoiding os.replace's overwrite.
                # On cross-device moves fail cleanly rather than silently copy.
                os.link(original, target, follow_symlinks=False)
                try:
                    original.unlink()
                except OSError:
                    target.unlink()
                    raise
                moved.append((original, target))
            if on_event:
                on_event("moved_group", processed=len(moved))
    except Exception as error:
        rollback_failed = False
        for original, target in reversed(moved):
            try:
                os.link(target, original, follow_symlinks=False)
                target.unlink()
            except OSError:
                rollback_failed = True
        if created_directory:
            try:
                destination.rmdir()
            except OSError:
                pass
        if rollback_failed:
            raise PublishedMoveError(
                "Move failed and rollback was incomplete; inspect source and destination"
            ) from error
        raise PublishedMoveError("Move failed; previous files rolled back") from error
    return {"moved": current["published"], "files_moved": current["files"],
            "skipped": current["skipped"]}
