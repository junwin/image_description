# One-call media workflows (draft)

The new `media-workflow` entry point composes existing `image_description`
CLIs without making an LLM manage each intermediate command. Install with the
documented `python -m pip install -e ".[dev]"`. Each call returns **one
machine-readable JSON line** on stdout, with `ok`, `run_id` and `log_path`.
The run's `started`, intermediate milestones and `finished` events are
recorded in an owner-only JSONL log under
`~/.local/state/image_description/workflows/`. Override with `--log-dir`
**before** the subcommand.

## C. Render a storyboard Reel in one invocation

```bash
media-workflow reel --batch batch-14d315a49faa \
    --require-storyboard --seconds-per-image 5 --movement zoom-out
```

Optional: `--workspace ~/Pictures/marie-parie`, `--seconds 30`,
`--fade 0.4`, `--fit contain-blur`, `--overwrite`.

This validates the original batch inventory, prepares missing Reel images,
loads the existing saved storyboard when present, renders in saved order using
only enabled images, checks the actual MP4 duration using ffprobe and returns
its output path, selected filenames and image count. It will **not** silently
overwrite an existing MP4; re-render requires `--overwrite`. By default,
`--require-storyboard` is not set for backwards compatibility. Set it
whenever the caller explicitly requests a storyboard Reel.

Verbose FFmpeg output is redirected to a separate private `.ffmpeg.log`
file alongside the workflow JSONL log, rather than being sent to the LLM.
No video is served or published by this CLI; Lucy's `serve_video` remains
a separate approved operation. For failures, inspect the JSONL/FFmpeg logs.
The lower-level `marie-batch reel` and `marie-video` commands remain
supported as before.

## D. Reference-only selection batches

Use `batch-create` to freeze a set of root-relative image/sidecar references.
It doesn't copy or change originals.

```bash
media-workflow batch-create --root ~/Pictures/photography \
    --output ~/Pictures/collections/somerset.json \
    --hashtag '#somerset' --hashtag '#landscape'
media-workflow batch-create --root ~/Pictures/photography \
    --output ~/Pictures/collections/handpicked.json \
    --image 2026/photo-1.jpg --sidecar 2026/photo-2.json
media-workflow batch-create --root ~/Pictures/photography \
    --output ~/Pictures/collections/agent-picks.json \
    --agent-selection /private/approved-image-list.json
media-workflow batch-show ~/Pictures/collections/handpicked.json
```

Agent selection is a JSON array of root-relative image paths, or objects
with `image` and optional `sidecar` paths. The manifest records an ID,
absolute source root and ordered image/sidecar references. Hashtag filtering
is case-insensitive and requires **all** requested hashtags. It snapshots
membership when created; changes to hashtags do not silently add new images
to an existing batch. Existing manifest files will not be replaced. Files
and sidecars are validated on consumption. Symlinks, traversal and missing
images are rejected. **Source files are referenced, not made immutable.**

### Dynamic candidate discovery

A batch is the **canonical, immutable, ordered selection contract**,
regardless of whether it is consumed by an editor, Reel, blog or publisher.
Candidate discovery examines current sidecars once; it does **not**
continuously update an existing batch when eligibility changes.

```bash
# All currently ready, not yet published to Mastodon:
media-workflow batch-create --root /path/to/output \
  --ready --unpublished --platform mastodon \
  --output /path/to/batches/mastodon-ready.json

# Up to 12 random candidates, repeatable with the same candidate pool/seed:
media-workflow batch-create --root /path/to/output \
  --ready --unpublished --platform mastodon \
  --random 12 --seed 27 \
  --output /path/to/batches/mastodon-sample.json

# Random hashtag candidates for a possible blog or Reel:
media-workflow batch-create --root /path/to/output \
  --hashtag somerset --random 20 \
  --output /path/to/batches/somerset-candidates.json
```

`--ready` requires `can_publish=true`. `--unpublished` excludes
photographs with a valid publication record (both platform and post_id).
Without `--platform`, the exclusion applies across **all** platforms;
with `--platform` it excludes only publication to that destination.
`--platform` requires `--unpublished`. Discovery also requires an
existing, matching image and JSON sidecar; orphaned sidecars are skipped.
Filtering can be combined with hashtag criteria. Random selection never
samples with replacement and selects **up to** N candidates. A seed makes
its order reproducible for an unchanged candidate pool. No publication,
image changes or sidecar edits occur at batch creation.

Candidate filters and random sampling cannot be combined with explicit
`--image`, `--sidecar` or `--agent-selection` arguments. Use the
revision step below for deliberate edits to an existing collection.

### Canonical order and immutable revisions

**The order of `images[]` is the sole authoritative order.** Consumers
must not introduce secondary order fields, resort filenames or silently
reinterpret selection order. To edit a batch, write a JSON array of
root-relative image paths in the intended order, containing only images
from the existing batch:

```json
["2026/photo-3.jpg", "2026/photo-1.jpg"]
```

Then create a **new** version-1 manifest:

```bash
media-workflow batch-revise \
  --manifest /path/to/batches/candidates.json \
  --selection /path/to/edited-order.json \
  --output /path/to/batches/final.json
media-workflow batch-show /path/to/batches/final.json
```

Revisions can reorder or exclude members, but cannot add outside images,
duplicate entries, change sidecar references or replace an existing
manifest. They include a `parent_batch` identifier for provenance, and
the original remains unchanged. An empty revision is rejected. Consumers
still validate referenced images and sidecar identities when reading.
**This freezes selection, not the image files themselves**: metadata or
publishing status can change after batch creation.

At publication time, platform-specific readiness and `publish_history`
must be rechecked for the frozen selection to prevent duplicates. This
does not change batch membership or order. An editor should *consume* the
canonical batch and output a revision selection; the core format does not
depend on any named editor or presentation framework.

## E. Publish selected sidecars or refresh engagement

```bash
# Offline preflight, no post or external API call:
media-workflow publish --manifest /path/to/collection.json --platform mastodon

# Only after the user explicitly approves the selected images:
media-workflow publish --manifest /path/to/collection.json \
    --platform mastodon --approve

# Update engagement for ALL published sidecars in a folder. No batch required:
media-workflow engagement-scan --folder /path/to/published_work --apply

# Dry-run inventory (no API calls, no sidecar writes):
media-workflow engagement-scan --folder /path/to/published_work

# Existing collection manifests are also supported:
media-workflow engagement-scan --manifest /path/to/collection.json \
    --apply --platforms mastodon,tumblr

# Recalculate saved scores offline, directly from a folder:
media-workflow engagement-score --folder /path/to/published_work
```

The publisher reuses existing Mastodon, Facebook, Bluesky, Pixelfed and
Tumblr `cmd_post` methods. Only one platform per invocation is supported.
The entire selection is preflighted: each unposted image must have a sidecar
with `can_publish=true`; previously published images for the requested
platform are skipped based on `publish_history`. `--approve` is mandatory
for real publishing. After each post the sidecar must record an event before
the next post proceeds. If the remote post outcome cannot be confirmed,
**do not automatically retry**; inspect the platform to avoid duplicates.
A batch might partially publish if a later platform call fails; check the
sidecar history and JSONL logs before retrying. API credentials are read by
the existing platform-specific CLIs.

**Important: when a user supplies a folder and asks to update engagement,
pass that folder directly with `--folder ... --apply`. Do not build a batch,
enumerate images, require an image for every sidecar, or rewrite image identity
metadata.** The ratings scanner discovers JSON sidecars with a
`publish_history` list recursively and ignores unrelated JSON files.
The folder-based option also works for `engagement-score`. Use `--manifest`
only when the user specifically wants engagement for a saved selection.
`--folder` and `--manifest` are mutually exclusive.

Engagement scans use the existing rate-limiting, caching, sampling and
scoring rules. `--apply` is required to contact remote APIs; the default
preview is offline. The scan honours `--file-delay` (10 seconds by
default) between files making live calls.

The summary deliberately excludes captions, tokens and raw platform
responses. Logs contain only structured counts, statuses and errors by type.

## F. Move published photographs and sidecars between folders

This operation is designed for tidying completed work: move files that have
a valid `publish_history` event (`platform` and `post_id`) from folder A
to folder B, keeping each image alongside its JSON sidecar. It is
**independent of batch creation** and does not call social APIs.

```bash
# Safe preview, no files moved:
media-workflow move-published \
    --source /path/to/folder-A --destination /path/to/folder-B

# Move after checking the preview:
media-workflow move-published \
    --source /path/to/folder-A --destination /path/to/folder-B --apply
```

The command scans **direct children** of the source only. It moves published
`<stem>.json` with adjacent `<stem>.jpg`, `<stem>.jpeg` and/or
`<stem>.png` files; if present, `<stem>.social.json` moves too.
Unpublished sidecars and their images remain untouched. Publication status
comes from `publish_history`, not from `can_publish=false`.

Safety rules:
- Preview is default. `--apply` must be supplied for actual moves.
- Check all groups before moving; abort on a missing published image,
  ambiguous filenames, symlinks, unreadable JSON or destination conflicts.
- Do not overwrite destination files. The move requires both folders on the
  **same filesystem**, using filesystem hardlink+unlink operations.
- On a runtime error, attempt to restore already moved files; if restoration
  is incomplete, stop and inspect both folders instead of retrying blindly.
- Preserve sidecar JSON bytes, publishing history, filenames and originals.
  Existing `image_relative_path` fields are **not rewritten**; if an external
  consumer relies on their old directory references, update them through a
  separately reviewed metadata-migration workflow.
- One compact JSON result on stdout and an owner-only structured JSONL log.
  This is a multi-file move, not a single atomic filesystem transaction;
  avoid simultaneous writers to source/destination.

## G. Single-command top-four website gallery update

Use this for the recurring **top-four website promotion**. It replaces four
separate Lumia tool invocations with a single orchestrated command:

1. Move already-published sidecar + JPG/PNG (+ optional `.social.json`)
   groups from the output folder into the published archive.
2. Refresh engagement for all published sidecars, preserving the existing
   cache, older-post sampling, and rate limits.
3. Recalculate normalized scores using the existing ratings code.
4. Copy the highest-scoring **four** images to the local
   `junwin.github.io/assets/images` checkout and update `gallery/gallery.json`.
   By default, merge the selected images with existing gallery records.

**Preview, without moving files or calling platform APIs:**

```bash
media-workflow top-gallery \
  --source /home/junwin/pishare/photography/work/2026/output \
  --published /home/junwin/pishare/photography/work/2026/output/published_work
```

The preview shows the number of groups to archive and any already-ranked
sidecars. Its top candidates are provisional because engagement has not been
refreshed and source files have not yet been archived.

**Execute, after reviewing the preview:**

```bash
media-workflow top-gallery \
  --source /home/junwin/pishare/photography/work/2026/output \
  --published /home/junwin/pishare/photography/work/2026/output/published_work \
  --apply
```

### Re-ranking an existing published folder

If you only want to change the number of images shown (for example, Top 4
to Top 50) **without moving anything from output**, skip archive as well as
the engagement scan when the saved statistics are suitable:

```bash
media-workflow top-gallery \
  --source /home/junwin/pishare/photography/work/2026/output \
  --published /home/junwin/pishare/photography/work/2026/output/published_work \
  --top 50 --skip-archive --skip-engagement --apply
```

This recalculates local scores and promotes the selection without any social
API requests or archive preflight. In particular, an unrelated published
sidecar missing its image in the **source** folder cannot block a rerank.
Use without `--skip-engagement` to check per-platform 12-hour freshness
and fetch only eligible stale statistics.

An archive failure now returns a bounded, actionable `reason` in the compact
JSON response. Example: `Published sidecar has no adjacent JPG/PNG image:
photo.json`. Do not change original sidecar metadata merely to bypass the
validation; inspect that specific file or use `--skip-archive` when archiving
is intentionally unnecessary.

Optional: `--top 4` (default), `--assets DIR`, `--gallery DIR`,
`--replace-gallery` (explicit destructive replacement instead of merging),
`--raw`, `--refresh`, `--file-delay 10`, and
`--skip-engagement` (resume after engagement has **already been updated**).

### Reusing statistics when changing the top count

Engagement freshness is checked **independently for every platform post**
using the `publish_history[].engagement.scanned_at` timestamp. The default
cache window is **12 hours**. A scan within that window reuses the stored
statistics, rather than requesting the platform again; stale or missing
statistics are fetched as required. Existing older-post sampling still
applies once a cache is stale. The `--refresh` flag overrides freshness
and sampling.

For example, after a Top 4 update, choose a Top 50 using the same command:

```bash
media-workflow top-gallery \
  --source /home/junwin/pishare/photography/work/2026/output \
  --published /home/junwin/pishare/photography/work/2026/output/published_work \
  --top 50 --apply
```

If all posts were successfully scanned within 12 hours, this requires
**no additional social API requests**. If some are stale, only those
eligible posts are fetched. Use `--skip-engagement` to deliberately
bypass all social API checks and score the already-stored data regardless
of age. The existing gallery is merged by default; `--replace-gallery`
requires explicit selection.

### Top N eligibility and troubleshooting

The gallery workflow ranks all scored published sidecars, then chooses the
highest-ranked **N eligible photographs**. An entry is ineligible if its
image cannot be found **inside the published archive**, if the
`image_description` required for accessible gallery alt text is missing, or
if it references a duplicate photograph. Ineligible entries are skipped and
the next ranked entry is considered until the requested count is met.

The one-line JSON result reports `excluded_ineligible` and up to five
`excluded_examples`. If there are fewer than N eligible photographs, the
workflow exits without changing the website and returns `failed_stage=promote`
with a bounded `reason` identifying the missing count and example sidecars.
The website preflight also blocks filename collisions with different existing
assets and includes the conflicting filename in the reason. The workflow
**never silently writes fewer than the requested N**.

For a Top 4 -> Top 50 rerank, use `--skip-archive --skip-engagement` to
reuse existing sidecars and scores. Existing gallery merging is still the
default. On every run the newly selected Top N are written **first, in
descending engagement score order**, and any historical gallery entries not
in that selection follow in their previous relative order. Existing selected
entries are updated (including alt text) rather than remaining at older
positions. Thus `--replace-gallery` is necessary if the website should show
**exactly** the selected Top N rather than retain earlier selections.

If engagement fails for any post, **the website is left unchanged**; previously
completed archive and sidecar writes may remain. The returned compact
`ok=false` result includes `failed_stage`, and structured logs show the
last completed stage. Don't rerun the entire operation blindly.
For example, after verifying a successful earlier engagement scan,
`--skip-engagement` can resume scoring and promotion without another long
network scan. The command also checks that the top N have images and alt text
before writing website assets, and refuses to promote fewer than requested.

The operation **does not make a Git commit, push a branch, deploy GitHub
Pages, or publish to any social network**. It updates the local website
working tree only. Review the changed files and commit/push separately.

The command is deliberately limited to the existing `junwin.github.io`
website layout and its configured `gallery.json` format. The source and
published folders must reside on the same filesystem because the archive move
is designed to avoid overwriting originals. If an archive step fails,
inspect the filesystem before proceeding.

## Validation

```bash
pytest -q tests/test_media_selection.py tests/test_media_workflow_cli.py
pytest -q tests/test_marie_batch.py tests/test_marie_storyboard.py tests/test_marie_media.py
pytest -q
```

Run real publishing tests only with an approved, non-production or
controlled account. This feature branch is a **draft**, not approved for
unattended publishing.
