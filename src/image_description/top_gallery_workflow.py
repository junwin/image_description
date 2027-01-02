"""Orchestrate archive -> engagement -> scoring -> top website gallery.

Never publish external social posts or push Git commits. All website writes go
to the local junwin.github.io checkout, and only on explicit --apply.
"""
from __future__ import annotations

import time
import filecmp
from pathlib import Path

from image_description.published_move import plan_published_move, move_published


class TopGalleryError(ValueError):
    def __init__(self, stage: str, message: str):
        self.stage = stage
        super().__init__(message)


def _stage(log, name: str, *, count: int | None = None):
    values = {"status": "started", "reason": name}
    if count is not None:
        values["count"] = count
    log.event("stage", **values)


def _end(log, name: str, *, count: int = 0):
    log.event("stage", status="finished", reason=name, count=count)


def run_top_gallery(
    *, source: str | Path, published: str | Path,
    assets: str | Path, gallery: str | Path, log,
    top: int = 4, apply: bool = False, merge: bool = True,
    file_delay: float = 10.0, refresh: bool = False,
    skip_engagement: bool = False, skip_archive: bool = False,
    raw: bool = False,
    url_prefix: str = "/assets/images",
) -> dict:
    """One compact result; each stage logs progress and fails closed.

    Resume after a scan by using --skip-engagement. Cached results are reused
    by default; a successful first scan need not be repeated on retry.
    """
    from image_description.cli import ratings_cli, gallery_promote_cli
    from image_description.sidecar import Sidecar

    if top < 1:
        raise TopGalleryError("preflight", "top must be >= 1")
    if file_delay < 0:
        raise TopGalleryError("preflight", "file delay must be non-negative")
    source = Path(source).expanduser()
    published = Path(published).expanduser()
    assets = Path(assets).expanduser()
    gallery = Path(gallery).expanduser()
    if not source.is_dir():
        raise TopGalleryError("preflight", "Source folder does not exist")
    if not published.exists() and not published.parent.is_dir():
        raise TopGalleryError("preflight", "Published folder parent does not exist")
    if not assets.is_dir() or not gallery.is_dir():
        raise TopGalleryError("preflight", "Website assets/gallery folders must already exist")
    if assets.parent.parent.resolve() != gallery.parent.resolve():
        # Require both destinations to be children of the same site checkout.
        raise TopGalleryError("preflight", "Website asset and gallery paths must share a checkout parent")
    if skip_archive:
        # Re-ranking an already-published collection must not depend on
        # unrelated/orphaned JSON sidecars still present in output.
        if not published.is_dir():
            raise TopGalleryError("archive", "Published folder does not exist")
        plan = {"published": 0, "files": 0, "skipped": 0}
    else:
        try:
            plan = plan_published_move(source, published)
        except (ValueError, OSError) as error:
            raise TopGalleryError(
                "archive", f"Published-file move preflight failed: {error}"
            ) from error

    published_sidecars = (ratings_cli.iter_sidecar_paths(str(published))
                          if published.exists() else [])
    result = {
        "dry_run": not apply, "source": str(source.resolve()),
        "published_folder": str(published.resolve()),
        "website_assets": str(assets.resolve()),
        "website_gallery": str(gallery.resolve()),
        "top": top, "gallery_mode": "merge" if merge else "replace",
        "archive_groups": plan["published"],
        "archive_files": plan["files"],
        "existing_sidecars": len(published_sidecars),
    }
    if not apply:
        # Previews must be strictly offline and read-only.
        # Ranking only existing scores is indicative: new archive files and
        # refreshed engagement may alter the final top four.
        ranked = gallery_promote_cli.rank_sidecars(str(published)) if published.exists() else []
        result["currently_ranked"] = len(ranked)
        result["provisional_top"] = [Path(row["sidecar_path"]).name
                                      for row in ranked[:top]]
        result["ranking_provisional"] = True
        _end(log, "preview", count=plan["published"])
        return result

    _stage(log, "archive", count=plan["published"])
    if skip_archive:
        archive = {"moved": 0, "files_moved": 0, "skipped": 0}
    else:
        try:
            archive = move_published(plan)
        except (ValueError, OSError) as error:
            raise TopGalleryError(
                "archive", f"Archive move failed: {error}"
            ) from error
    _end(log, "archive", count=archive["moved"])

    paths = ratings_cli.iter_sidecar_paths(str(published))
    if not paths:
        raise TopGalleryError("engagement", "No published sidecars found after archive")
    result["sidecars"] = len(paths)
    result["moved_groups"] = archive["moved"]
    result["moved_files"] = archive["files_moved"]
    result["skipped_unpublished"] = archive["skipped"]

    if not skip_engagement:
        _stage(log, "engagement", count=len(paths))
        failures = 0
        live_fetches = 0
        for index, path in enumerate(paths):
            try:
                summary = ratings_cli.scan_sidecar(
                    path, dry_run=False, refresh=refresh,
                    older_than_weeks=ratings_cli.OLDER_THAN_WEEKS,
                    older_post_probability=ratings_cli.OLDER_POST_PROBABILITY,
                )
            except (OSError, ValueError, TypeError, KeyError) as error:
                failures += 1
                log.event("sidecar_error", reason=type(error).__name__)
                continue
            live_fetches += summary.get("live_fetches", 0)
            failures += len(summary.get("errors", []))
            # Do not flood agent/tool results with per-post API information.
            log.event("scanned", processed=index + 1, count=len(paths))
            if index < len(paths) - 1 and summary.get("live_fetches", 0) and file_delay:
                time.sleep(file_delay)
        result["live_fetches"] = live_fetches
        result["engagement_failures"] = failures
        _end(log, "engagement", count=len(paths))
        if failures:
            raise TopGalleryError(
                "engagement",
                "Some engagement fetches failed; website gallery was not updated",
            )

    _stage(log, "score", count=len(paths))
    scored = 0
    try:
        for path in paths:
            sidecar = Sidecar.load(path)
            scores = ratings_cli.compute_scores(sidecar)
            if scores["platforms_published"]:
                sidecar.save(path)
                scored += 1
    except (OSError, ValueError, TypeError, KeyError) as error:
        raise TopGalleryError("score", "Could not score all sidecars") from error
    result["scored"] = scored
    _end(log, "score", count=scored)
    if scored < top:
        raise TopGalleryError("promote", "Not enough engagement-scored sidecars for requested top count")

    # Choose the highest-ranked ELIGIBLE images, not merely the first N
    # scores. Missing files/alt text are a per-photo problem; advance down
    # the ranking to fill the requested selection, but never silently copy
    # fewer images than requested.
    _stage(log, "promote", count=top)
    try:
        ranked = gallery_promote_cli.rank_sidecars(str(published), raw=raw)
        selected = []
        ineligible = []
        seen_images = set()
        root = published.resolve()
        for row in ranked:
            if len(selected) == top:
                break
            photo = gallery_promote_cli.find_image(
                row["sidecar"], row["sidecar_path"], str(published))
            if photo is None or not photo.is_relative_to(root):
                ineligible.append({"sidecar": Path(row["sidecar_path"]).name,
                                   "reason": "missing image in published folder"})
                continue
            alt = (row["sidecar"].image_description or "").strip()
            if not alt:
                ineligible.append({"sidecar": Path(row["sidecar_path"]).name,
                                   "reason": "missing image_description"})
                continue
            # Avoid adding the same photo twice when duplicate sidecar data exists.
            if photo in seen_images:
                ineligible.append({"sidecar": Path(row["sidecar_path"]).name,
                                   "reason": "duplicate photograph"})
                continue
            seen_images.add(photo)
            selected.append((photo, alt))

        if len(selected) != top:
            detail = ", ".join(
                f"{item['sidecar']}: {item['reason']}"
                for item in ineligible[:5]
            )
            raise TopGalleryError(
                "promote",
                f"Only {len(selected)} eligible photographs found for Top {top} "
                f"among {len(ranked)} scored sidecars; skipped "
                f"{len(ineligible)} incomplete records"
                + (f" (first: {detail})" if detail else ""),
            )

        # Preflight the complete website change BEFORE copying a single file.
        # Same-name/different-content assets must never be overwritten.
        entries = []
        selected_names = set()
        for photo, alt in selected:
            if photo.name.casefold() in selected_names:
                raise TopGalleryError(
                    "promote", f"Duplicate website asset name: {photo.name}")
            selected_names.add(photo.name.casefold())
            target = assets / photo.name
            if target.is_symlink():
                raise TopGalleryError(
                    "promote", f"Website asset destination is a symlink: {photo.name}")
            if target.exists() and (not target.is_file()
                                   or not filecmp.cmp(photo, target, shallow=False)):
                raise TopGalleryError(
                    "promote",
                    f"Website asset name collides with a different photograph: {photo.name}")
            entries.append({
                "file": f"{url_prefix.rstrip('/')}/{photo.name}",
                "alt": alt,
            })
        existing = gallery_promote_cli.load_gallery(gallery / "gallery.json")
        if merge:
            combined, added = gallery_promote_cli.merge_gallery(existing, entries)
        else:
            combined, added = entries, len(entries)
        for photo, _alt in selected:
            gallery_promote_cli.copy_image(photo, assets)
        gallery_promote_cli.write_gallery_json(combined, gallery / "gallery.json")
    except TopGalleryError:
        raise
    except (OSError, ValueError) as error:
        raise TopGalleryError(
            "promote", f"Website assets/gallery update failed: {type(error).__name__}"
        ) from error
    _end(log, "promote", count=top)
    result.update({
        "promoted": top, "assets_copied": len(selected),
        "gallery_entries_added": added,
        "gallery_json": str(gallery / "gallery.json"),
        "excluded_ineligible": len(ineligible),
        "excluded_examples": ineligible[:5],
        "ranked": len(ranked),
        "published_to_git": False,
    })
    return result
