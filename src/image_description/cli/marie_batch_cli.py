"""Marie-Parie UAT batch workflow, with predictable folder names.

Lucy attachments export originals into Pictures/marie-parie/incoming/batch-<id>.
Use the batch ID for every subsequent command. Raw originals are never altered.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from image_description.marie_workspace import batch_paths
from image_description.marie_storyboard import (
    StoryboardError, default_storyboard, file_sha256, read_storyboard, save_storyboard,
)
from image_description.cli.marie_prepare_cli import main as prepare_main, images_in
from image_description.cli.marie_inspect_cli import inspect_batch
from image_description.cli.marie_video_cli import main as video_main
from image_description.cli.marie_describe_cli import main as describe_main
from image_description.cli.marie_rename_cli import rename as rename_web


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path,
                        help="Workspace root (default: ~/Pictures/marie-parie)")
    parser.add_argument("--batch", required=True,
                        help="Batch name returned by Lucy attachments export")
    command = parser.add_subparsers(dest="action", required=True)
    command.add_parser("paths", help="Print source, prepared and output paths as JSON")
    command.add_parser("inspect", help="Assess crop vs contain, without AI")

    resize = command.add_parser("resize", help="Prepare web or Reel images")
    resize.add_argument("--format", choices=["web", "reel"], required=True)
    resize.add_argument("--fit", choices=["auto", "natural", "contain", "contain-blur", "cover"], default="auto")
    resize.add_argument("--background", default="white",
                        help="Canvas fill for solid contain (ignored by contain-blur)")
    resize.add_argument("--overwrite", action="store_true",
                        help="Regenerate previously prepared images")

    describe = command.add_parser("describe", help="Generate suggested web image names and descriptions using AI")
    describe.add_argument("--overwrite", action="store_true", help="Regenerate AI metadata (may replace edits)")
    describe.add_argument("--model", help="AI model override")
    describe.add_argument("--provider", help="AI provider override")
    describe.add_argument("--credential-path", help="AI credentials override")

    board = command.add_parser("storyboard", help="Create, inspect or update ordered image selection")
    board.add_argument("--create", action="store_true", help="Create from the prepared Reel images")
    board.add_argument("--overwrite", action="store_true", help="Reset an existing storyboard when creating")
    board.add_argument("--update-from", type=Path, help="JSON manifest containing revised image order and inclusion")
    board.add_argument("--expected-sha", help="SHA-256 returned by storyboard inspect; required for updates")

    command.add_parser("review-names", help="Show proposed web image renames without making changes")
    rename = command.add_parser("rename", help="Apply reviewed web image filenames and their sidecars")
    rename.add_argument("--apply", action="store_true",
                        help="Rename only after explicit user approval; otherwise preview")

    reel = command.add_parser("reel", help="Render a Reel from prepared/reel batch images")
    reel.add_argument("--seconds-per-image", type=float, default=2.0)
    reel.add_argument("--seconds", type=float, help="Optional total video duration")
    reel.add_argument("--fade", type=float, default=0.4)
    reel.add_argument("--fps", type=int, default=30)
    reel.add_argument("--movement", choices=["zoom", "zoom-out", "none"], default="zoom")
    reel.add_argument("--expected-images", type=int,
                      help="Optional expected count; defaults to the count of original images in this batch")
    reel.add_argument("--supersample", type=int, choices=[1, 2, 3], default=2)
    reel.add_argument("--render-log", type=Path, help="File for verbose FFmpeg subprocess output")
    reel.add_argument("--overwrite", action="store_true",
                      help="Replace existing Reel output")

    args = parser.parse_args(argv)
    try:
        paths = batch_paths(args.batch, args.workspace)
    except ValueError as error:
        parser.error(str(error))

    if args.action == "paths":
        print(json.dumps(paths.as_dict(), indent=2))
        return

    if not paths.incoming.is_dir():
        parser.error(f"Original batch not found: {paths.incoming}")

    if args.action == "inspect":
        try:
            print(json.dumps(inspect_batch(paths.incoming), indent=2))
        except (ValueError, OSError) as error:
            parser.error(str(error))
        return

    if args.action == "storyboard":
        try:
            if args.create and args.update_from:
                parser.error("--create and --update-from are mutually exclusive")
            if args.create:
                manifest = default_storyboard(args.batch, paths.reel_images)
                sha = save_storyboard(paths.storyboard, manifest, paths.reel_images,
                                      args.batch, overwrite=args.overwrite)
            elif args.update_from is not None:
                if not args.expected_sha:
                    parser.error("--expected-sha is required when updating a storyboard")
                candidate = json.loads(args.update_from.read_text(encoding="utf-8"))
                sha = save_storyboard(paths.storyboard, candidate, paths.reel_images,
                                      args.batch, expected_sha=args.expected_sha)
                manifest = read_storyboard(paths.storyboard, paths.reel_images, args.batch)
            else:
                manifest = read_storyboard(paths.storyboard, paths.reel_images, args.batch)
                sha = file_sha256(paths.storyboard)
            print(json.dumps({"path": str(paths.storyboard), "sha256": sha,
                              "storyboard": manifest}, indent=2, ensure_ascii=False))
        except (StoryboardError, OSError, json.JSONDecodeError) as error:
            parser.error(str(error))
        return

    if args.action == "resize":
        destination = paths.web if args.format == "web" else paths.reel_images
        arguments = [
            str(paths.incoming), "--output", str(destination), "--format",
            args.format, "--fit", args.fit, "--background", args.background,
            "--no-describe",
        ]
        if args.overwrite:
            arguments.append("--overwrite")
        prepare_main(arguments)
        return

    if args.action == "describe":
        if not paths.web.is_dir():
            parser.error(f"Prepare web images first: {paths.web}")
        arguments = [str(paths.web)]
        for option in ("model", "provider", "credential_path"):
            value = getattr(args, option)
            if value is not None:
                arguments += ["--" + option.replace("_", "-"), value]
        if args.overwrite:
            arguments.append("--overwrite")
        describe_main(arguments)
        return

    if args.action in ("review-names", "rename"):
        if not paths.web.is_dir():
            parser.error(f"Prepare web images first: {paths.web}")
        try:
            rename_web(paths.web, apply=(args.action == "rename" and args.apply))
        except (ValueError, OSError, json.JSONDecodeError) as error:
            parser.error(str(error))
        return

    if args.action == "reel":
        if not paths.reel_images.is_dir():
            parser.error(f"Prepare Reel images first: {paths.reel_images}")
        if paths.reel_video.exists() and not args.overwrite:
            parser.error("Finished Reel already exists; pass --overwrite to replace")
        originals = images_in(paths.incoming)
        expected = args.expected_images if args.expected_images is not None else len(originals)
        if expected < 1:
            parser.error("No original images in batch; cannot verify Reel completeness")
        arguments = [
            str(paths.reel_images), "--expected-images", str(expected),
            "--output", str(paths.reel_video),
            "--seconds-per-image", str(args.seconds_per_image),
            "--fade", str(args.fade), "--fps", str(args.fps),
            "--movement", args.movement, "--supersample", str(args.supersample),
        ]
        if args.seconds is not None:
            arguments.extend(["--seconds", str(args.seconds)])
        if args.render_log is not None:
            arguments.extend(["--render-log", str(args.render_log)])
        if paths.storyboard.exists():
            try:
                read_storyboard(paths.storyboard, paths.reel_images, args.batch)
            except StoryboardError as error:
                parser.error(str(error))
            arguments.extend(["--storyboard", str(paths.storyboard)])
        video_main(arguments)


if __name__ == "__main__":
    main()
