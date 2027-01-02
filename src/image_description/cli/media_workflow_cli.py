"""Agent-facing one-call media workflows with compact stdout and JSONL audit.

Reuses existing Reel, publisher and engagement implementations. A default
dry run never contacts a social platform. External publishing requires
--approve and preflight of all selected sidecars.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import time
from pathlib import Path

from image_description.media_selection import (
    SelectionError, create_selection, read_selection, revise_selection,
)
from image_description.workflow_log import WorkflowLog

DEFAULT_LOG_DIR = Path.home() / ".local" / "state" / "image_description" / "workflows"


class PublishOutcomeUncertain(RuntimeError):
    """Remote publish may have succeeded before sidecar confirmation failed."""



def _publish_one(platform: str, image: Path):
    """Dispatch a single already-approved image to the existing publisher."""
    if platform == "mastodon":
        from image_description.cli import mastodon_cli
        mastodon_cli.cmd_post(str(image))
    elif platform == "facebook":
        from image_description.cli import facebook_cli
        facebook_cli.cmd_post(str(image))
    elif platform == "bluesky":
        from image_description.cli import bluesky_cli
        bluesky_cli.cmd_post(str(image))
    elif platform == "pixelfed":
        from image_description.cli import pixelfed_cli
        pixelfed_cli.cmd_post(str(image))
    elif platform == "tumblr":
        from image_description.cli import tumblr_cli
        tumblr_cli.cmd_post(str(image))
    else:
        raise ValueError("Unsupported publishing platform")


def _check_post(sidecar, platform):
    from image_description.sidecar import Sidecar
    obj = Sidecar.load(str(sidecar))
    already = any(str(event.get("platform", "")).lower() == platform
                  for event in obj.publish_history)
    return obj.can_publish, already


def _process(args, log: WorkflowLog):
    operation = args.action
    if operation == "top-gallery":
        from image_description.top_gallery_workflow import run_top_gallery
        from image_description.cli.gallery_promote_cli import (
            DEFAULT_ASSETS, DEFAULT_GALLERY, DEFAULT_URL_PREFIX,
        )
        return run_top_gallery(
            source=args.source, published=args.published, assets=args.assets,
            gallery=args.gallery, log=log, top=args.top,
            apply=args.apply, merge=not args.replace_gallery,
            refresh=args.refresh, skip_engagement=args.skip_engagement,
            skip_archive=args.skip_archive,
            file_delay=args.file_delay, raw=args.raw,
            url_prefix=args.url_prefix,
        )

    if operation == "move-published":
        from image_description.published_move import (
            plan_published_move, move_published,
        )
        plan = plan_published_move(args.source, args.destination)
        if not args.apply:
            log.event("completed", status="dry-run", processed=plan["published"],
                      skipped=plan["skipped"], dry_run=True, written=0)
            return {"dry_run": True, "published_groups": plan["published"],
                    "skipped_sidecars": plan["skipped"], "files_to_move": plan["files"],
                    "source": str(plan["source"]),
                    "destination": str(plan["destination"])}
        summary = move_published(plan, on_event=lambda name, **values:
                                 log.event(name, **values))
        log.event("completed", status="success", processed=summary["moved"],
                  skipped=summary["skipped"], written=summary["files_moved"])
        return {"dry_run": False, "published_groups": summary["moved"],
                "skipped_sidecars": summary["skipped"],
                "files_moved": summary["files_moved"],
                "source": str(plan["source"]),
                "destination": str(plan["destination"])}
    
    if operation == "batch-create":
        selection = create_selection(
            args.root, args.output, images=args.image, sidecars=args.sidecar,
            hashtags=args.hashtag, agent_selection=args.agent_selection,
            ready=args.ready, unpublished=args.unpublished,
            platform=args.platform, random_count=args.random, seed=args.seed)
        count = len(selection["images"])
        log.event("completed", status="success", processed=count, written=1)
        return {"count": count, "batch": selection["id"],
                "manifest": str(Path(args.output).resolve()), "written": 1}

    if operation == "batch-revise":
        revision = revise_selection(args.manifest, args.output, args.selection)
        count = len(revision["images"])
        log.event("completed", status="success", processed=count, written=1)
        return {"count": count, "batch": revision["id"],
                "parent_batch": revision["parent_batch"],
                "manifest": str(Path(args.output).resolve()), "written": 1}

    if operation == "batch-show":
        _, pairs = read_selection(args.manifest)
        return {"count": len(pairs), "images": [
            {"image": str(image), "has_sidecar": sidecar is not None}
            for image, sidecar in pairs]}

    if operation == "reel":
        from image_description.cli.marie_batch_cli import main as batch_main, images_in
        from image_description.marie_workspace import batch_paths
        from image_description.marie_storyboard import (
            read_storyboard, validate_storyboard,
        )
        from image_description.cli.marie_video_cli import measured_duration
        paths = batch_paths(args.batch, args.workspace)
        if not paths.incoming.is_dir():
            raise ValueError("Original batch not found")
        if paths.reel_video.exists() and not args.overwrite:
            raise ValueError("Reel already exists; pass --overwrite to replace")
        originals = images_in(paths.incoming)
        if not originals:
            raise ValueError("No original images in batch")
        if not paths.reel_images.is_dir():
            # Prepare missing Reel media as part of this one invocation.
            batch_main(["--workspace", str(paths.workspace), "--batch", args.batch,
                        "resize", "--format", "reel", "--fit", args.fit])
        prepared = [p for p in paths.reel_images.iterdir()
                    if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        if len(prepared) != len(originals):
            raise ValueError("Prepared image count does not match original batch")
        if args.require_storyboard and not paths.storyboard.is_file():
            raise ValueError("Storyboard required but no saved manifest exists")
        if paths.storyboard.is_file():
            board = read_storyboard(paths.storyboard, paths.reel_images, args.batch)
            selected = validate_storyboard(board, paths.reel_images, args.batch)
        else:
            selected = sorted(prepared, key=lambda p: p.name.casefold())
        if not selected:
            raise ValueError("Empty selection")
        cmd = ["--workspace", str(paths.workspace), "--batch", args.batch,
               "reel", "--seconds-per-image", str(args.seconds_per_image),
               "--movement", args.movement, "--fade", str(args.fade),
               "--render-log", str(log.path.with_suffix(".ffmpeg.log"))]
        if args.seconds is not None:
            cmd += ["--seconds", str(args.seconds)]
        if args.overwrite:
            cmd.append("--overwrite")
        log.event("rendering", count=len(selected))
        # Suppress intermediary CLI output from the agent-facing JSON stdout.
        batch_main(cmd)
        duration = measured_duration(paths.reel_video)
        expected = (args.seconds if args.seconds is not None
                    else len(selected) * args.seconds_per_image)
        if abs(duration - expected) > max(0.3, 2 / 30):
            raise ValueError("Rendered Reel duration differs from requested duration")
        log.event("completed", status="success", processed=len(selected), written=1,
                  duration_seconds=duration)
        return {"batch": args.batch, "images_rendered": len(selected),
                "image_order": [p.name for p in selected],
                "duration_seconds": round(duration, 3),
                "output": str(paths.reel_video), "written": 1}

    if operation in {"publish", "engagement-scan", "engagement-score"}:
        from image_description.cli import ratings_cli
        if operation == "publish" or args.manifest is not None:
            _, pairs = read_selection(args.manifest)
            eligible = [str(sidecar) for _, sidecar in pairs if sidecar]
        else:
            # Engagement is sidecar-centric. Do not manufacture a media batch
            # or require a matching photo merely to refresh publish_history.
            folder = args.folder.expanduser().resolve(strict=True)
            if not folder.is_dir():
                raise ValueError("Engagement folder must be a directory")
            eligible = ratings_cli.iter_sidecar_paths(str(folder))
            pairs = []
        if operation == "publish":
            if any(sidecar is None for _, sidecar in pairs):
                raise ValueError("All selected photographs need sidecars to publish")
            skipped = []
            ready = []
            for image, sidecar in pairs:
                can_publish, previous = _check_post(sidecar, args.platform)
                if previous:
                    skipped.append(image)
                elif not can_publish:
                    raise ValueError("A selected sidecar is not approved for publishing")
                else:
                    ready.append((image, sidecar))
            # Preflight all photos before any external side effect.
            if not args.approve:
                log.event("completed", status="dry-run", processed=len(ready),
                          skipped=len(skipped), dry_run=True)
                return {"platform": args.platform, "ready": len(ready),
                        "skipped": len(skipped), "published": 0, "dry_run": True}
            published = 0
            for image, sidecar in ready:
                # Recheck each sidecar: previous successful step may change state.
                permitted, already = _check_post(sidecar, args.platform)
                if not permitted or already:
                    raise ValueError("Publishing status changed during execution")
                log.event("publishing", processed=published)
                try:
                    _publish_one(args.platform, image)
                except (Exception, SystemExit) as error:
                    # Some platform CLIs may fail after the remote API accepted
                    # the post but before sidecar persistence. Never auto-retry.
                    raise PublishOutcomeUncertain(
                        "Publisher failed; remote post status needs manual verification"
                    ) from error
                # Guard against a publisher returning without recording the post.
                _, now_published = _check_post(sidecar, args.platform)
                if not now_published:
                    raise PublishOutcomeUncertain(
                        "Post outcome unconfirmed; inspect the platform before retrying")
                published += 1
                log.event("published", processed=published, written=published)
            log.event("completed", status="success", processed=published,
                      skipped=len(skipped), written=published)
            return {"platform": args.platform, "published": published,
                    "skipped": len(skipped), "dry_run": False, "written": published}
        from image_description.sidecar import Sidecar
        if not eligible:
            raise ValueError("No sidecars with publish_history found in selected source")
        if len(set(eligible)) != len(eligible):
            raise ValueError("Duplicate sidecar in selection")
        if operation == "engagement-score":
            scored = 0
            errors = 0
            for path in eligible:
                try:
                    sidecar = Sidecar.load(path)
                    result = ratings_cli.compute_scores(sidecar)
                    if result["platforms_published"] > 0:
                        sidecar.save(path)
                        scored += 1
                except (OSError, ValueError, TypeError, KeyError) as error:
                    errors += 1
                    log.event("sidecar_error", reason=type(error).__name__)
            log.event("completed", status="partial" if errors else "success",
                      processed=len(eligible), written=scored, skipped=errors)
            return {"processed": len(eligible), "scored": scored, "written": scored,
                    "errors": errors, "partial": bool(errors)}
        # Preview is genuinely offline. The legacy ratings dry_run still
        # fetches live APIs, so do not call it unless --apply was requested.
        if not args.apply:
            log.event("completed", status="dry-run", processed=len(eligible),
                      dry_run=True, written=0)
            return {"processed": len(eligible), "errors": 0,
                    "live_fetches": 0, "dry_run": True}
        errors = 0
        fetched = 0
        for index, path in enumerate(eligible):
            try:
                result = ratings_cli.scan_sidecar(
                    path, platforms=args.platforms.split(",") if args.platforms else None,
                    dry_run=False, refresh=args.refresh,
                    older_than_weeks=ratings_cli.OLDER_THAN_WEEKS,
                    older_post_probability=ratings_cli.OLDER_POST_PROBABILITY)
            except (OSError, ValueError, TypeError, KeyError) as error:
                errors += 1
                log.event("sidecar_error", reason=type(error).__name__)
                continue
            errors += len(result.get("errors", []))
            fetched += result.get("live_fetches", 0)
            if args.file_delay > 0 and result.get("live_fetches", 0) and index < len(eligible) - 1:
                time.sleep(args.file_delay)
        log.event("completed", status="partial" if errors else "success",
                  processed=len(eligible), written=len(eligible) if args.apply else 0,
                  skipped=errors, dry_run=not args.apply)
        return {"processed": len(eligible), "errors": errors,
                "live_fetches": fetched, "dry_run": not args.apply,
                "partial": bool(errors)}
    raise ValueError("Unknown workflow action")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR,
                        help="Private JSONL workflow logs (default ~/.local/state/image_description/workflows)")
    sub = parser.add_subparsers(dest="action", required=True)

    gallery = sub.add_parser(
        "top-gallery",
        help="Archive published media, refresh engagement, score and promote top images to website",
    )
    gallery.add_argument("--source", required=True, type=Path,
                         help="Folder containing newly published photographs")
    gallery.add_argument("--published", required=True, type=Path,
                         help="Archive folder of published sidecars and photographs")
    gallery.add_argument("--top", type=int, default=4,
                         help="Number of top-ranked images to promote (default 4)")
    gallery.add_argument("--assets", type=Path, default=Path(
        "/home/junwin/src/repos/junwin.github.io/assets/images"))
    gallery.add_argument("--gallery", type=Path, default=Path(
        "/home/junwin/src/repos/junwin.github.io/gallery"))
    gallery.add_argument("--url-prefix", default="/assets/images")
    gallery.add_argument("--raw", action="store_true",
                         help="Use raw rather than normalized engagement scores")
    gallery.add_argument("--replace-gallery", action="store_true",
                         help="Replace website gallery instead of merging existing entries")
    gallery.add_argument("--apply", action="store_true",
                         help="Move, fetch, score and copy to website (default preview only)")
    gallery.add_argument("--skip-engagement", action="store_true",
                         help="Resume after a previously successful engagement scan")
    gallery.add_argument("--skip-archive", action="store_true",
                         help="Rank existing published folder without moving source files")
    gallery.add_argument("--refresh", action="store_true",
                         help="Bypass engagement cache/older-post sampling")
    gallery.add_argument("--file-delay", type=float, default=10.0,
                         help="Delay between sidecars that make live API calls")
    
    move = sub.add_parser("move-published",
                          help="Preview or move published sidecars with adjacent JPG/PNG files")
    move.add_argument("--source", required=True, type=Path, help="Source folder A")
    move.add_argument("--destination", required=True, type=Path, help="Destination folder B")
    move.add_argument("--apply", action="store_true",
                      help="Move files after preflight (default dry-run)")

    create = sub.add_parser("batch-create", help="Create reference-only media batch")
    create.add_argument("--root", required=True, type=Path)
    create.add_argument("--output", required=True, type=Path)
    create.add_argument("--image", action="append", default=[], help="Root-relative image (repeatable)")
    create.add_argument("--sidecar", action="append", default=[], help="Root-relative sidecar JSON")
    create.add_argument("--hashtag", action="append", default=[], help="Required hashtag")
    create.add_argument("--agent-selection", type=Path, help="JSON array of agent-selected relative images or pairs")
    create.add_argument("--ready", action="store_true",
                        help="Discover only sidecars with can_publish=true")
    create.add_argument("--unpublished", action="store_true",
                        help="Discover images lacking valid publication history (optionally per platform)")
    create.add_argument("--platform", choices=["mastodon", "facebook", "bluesky", "pixelfed", "tumblr"],
                        help="Check unpublished status on this platform (requires --unpublished)")
    create.add_argument("--random", type=int,
                        help="Sample up to N dynamic discovery candidates")
    create.add_argument("--seed", type=int,
                        help="Optional reproducible seed, requires --random")

    revise = sub.add_parser("batch-revise",
                            help="Create immutable ordered subset from a prior batch")
    revise.add_argument("--manifest", required=True, type=Path,
                        help="Existing canonical batch")
    revise.add_argument("--selection", required=True, type=Path,
                        help="JSON array of source-root-relative image paths in edited order")
    revise.add_argument("--output", required=True, type=Path,
                        help="New batch manifest; will never overwrite")

    show = sub.add_parser("batch-show", help="Validate and inspect frozen batch")
    show.add_argument("manifest", type=Path)

    reel = sub.add_parser("reel", help="Prepare, validate and render saved storyboard Reel")
    reel.add_argument("--batch", required=True)
    reel.add_argument("--workspace", type=Path)
    reel.add_argument("--fit", choices=["contain-blur", "contain", "cover"], default="contain-blur")
    reel.add_argument("--require-storyboard", action="store_true")
    reel.add_argument("--seconds-per-image", type=float, default=2.0)
    reel.add_argument("--seconds", type=float)
    reel.add_argument("--fade", type=float, default=0.4)
    reel.add_argument("--movement", choices=["zoom", "zoom-out", "none"], default="zoom")
    reel.add_argument("--overwrite", action="store_true")

    publish = sub.add_parser("publish", help="Preflight or publish selection to one platform")
    publish.add_argument("--manifest", required=True, type=Path)
    publish.add_argument("--platform", required=True,
                         choices=["mastodon", "facebook", "bluesky", "pixelfed", "tumblr"])
    publish.add_argument("--approve", action="store_true",
                         help="Explicitly authorise external publishing (default dry-run)")

    for name in ("engagement-scan", "engagement-score"):
        item = sub.add_parser(name, help="Run ratings over selected sidecars")
        source = item.add_mutually_exclusive_group(required=True)
        source.add_argument("--folder", type=Path,
                            help="Scan sidecars directly from a directory (recursive); no batch required")
        source.add_argument("--manifest", type=Path,
                            help="Use an existing reference-only selection manifest")
        if name == "engagement-scan":
            item.add_argument("--apply", action="store_true",
                              help="Persist refreshed engagement (default dry-run)")
            item.add_argument("--platforms", default=None)
            item.add_argument("--refresh", action="store_true")
            item.add_argument("--file-delay", type=float, default=10.0,
                              help="Pause between sidecars that make API calls")

    args = parser.parse_args(argv)
    if args.action == "top-gallery" and (args.file_delay < 0 or args.top < 1):
        parser.error("--file-delay must be nonnegative and --top must be positive")
    if args.action == "engagement-scan" and args.file_delay < 0:
        parser.error("--file-delay must be non-negative")
    try:
        with WorkflowLog(args.action.replace("-", "_"), args.log_dir) as log:
            try:
                # Preserve a single JSON stdout line regardless of underlying
                # CLI progress; never send captions/FFmpeg output to the agent.
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    details = _process(args, log)
                summary = {"ok": not details.get("partial", False),
                           "operation": args.action, "run_id": log.run_id,
                           "log_path": str(log.path), **details}
                if not summary["ok"]:
                    log.event("error", status="partial", reason="PartialFailure")
                    print(json.dumps(summary, ensure_ascii=False))
                    raise SystemExit(3)
                print(json.dumps(summary, ensure_ascii=False))
            except SystemExit as error:
                if error.code == 3:
                    raise
                log.event("error", status="failed", reason="SubcommandExit")
                print(json.dumps(log.summary(ok=False), ensure_ascii=False))
                raise SystemExit(2) from None
            except Exception as error:
                log.event("error", status="failed", reason=type(error).__name__)
                result = log.summary(ok=False)
                if hasattr(error, "stage"):
                    result["failed_stage"] = error.stage
                    # Bounded, explicit validation reason; never return traceback
                    # or raw API diagnostics in the compact agent result.
                    if error.stage in {"archive", "promote"}:
                        # Top-gallery validation errors are curated and safe
                        # to return as a bounded diagnostic.
                        result["reason"] = str(error)[:500]
                if isinstance(error, PublishOutcomeUncertain):
                    result["outcome_uncertain"] = True
                    result["message"] = "Inspect remote platform before retrying"
                print(json.dumps(result, ensure_ascii=False))
                raise SystemExit(2) from None
    except OSError:
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()
