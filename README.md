# Image Description Tools

## Install and verify (Linux/macOS)

**Python 3.11 or newer is required.** From a fresh clone:

```bash
cd image_description   # or your checkout directory (e.g. image-description)
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pip check
python -c "import yaml, PIL, requests, image_description; print('Dependencies OK')"
pytest -q
```

The **single installation command** is `python -m pip install -e ".[dev]"`.
It installs the project, its required runtime dependencies (including PyYAML),
the command-line entry points, and pytest. You do **not** need to hunt through
this README or install individual Python modules by hand. No API credentials
are needed to install or run offline tests.

For normal use without pytest, run `python -m pip install -e .`.
For a published distribution, replace `-e .` with its package installation
command. To update an existing checkout, reactivate its virtual environment
and rerun `python -m pip install -e ".[dev]"`.

On Debian/Ubuntu, if `python3 -m venv` reports `ensurepip` missing,
install `python3-venv` using your package manager. Image metadata embedding
requires the **external** `exiftool` program; video rendering requires
`ffmpeg` and `ffprobe`. These are not Python dependencies; install them
only for the corresponding features (see Prerequisites below).

If the installer cannot resolve the `galet` dependency from your configured
package index, and you have a sibling Galet source checkout, use:

```bash
python -m pip install -e ../galet -e ".[dev]"
```

**Dependency source of truth:** `pyproject.toml`. The `requirements.txt`
file is only a compatibility alias for installing this package; don't maintain
a second, conflicting dependency list.

---

This project helps you generate rich, consistent metadata for your photographs using OpenAI vision models, and then export that metadata into formats you can reuse (JSON sidecars, Markdown/YAML exports, and Jekyll blog posts).

## One-command media workflows (draft feature)

For batch selection, storyboard-to-Reel rendering, social publishing,
engagement processing, moving published sidecar/image groups and the
**one-command top-four website promotion**, see
[Media workflows](docs/media-workflows.md).
After installation, run `media-workflow --help` for the new subcommands.
Live publishing requires explicit `--approve`; previews do not publish.

---

## What these tools do (overview)

This repo is a small pipeline:

1. **Describe images** with an OpenAI vision model and save the results as **JSON sidecar files** next to your images.
2. Optionally **embed** the chosen title/description/keywords back into the image file as **IPTC metadata** (via ExifTool).
3. **Export** the sidecar metadata into formats you can reuse:
   - Markdown/YAML snippets (for notes, captions, etc.)
   - A ready-to-commit Jekyll post in a GitHub Pages repo

The three main CLIs are:

- **`image_cli`** – scans images, calls the OpenAI API, and writes JSON sidecar files; can also embed metadata back into the image files via `exiftool`.
- **`post_builder_cli`** – reads one JSON sidecar and exports the metadata as **Markdown** or **YAML** (optionally including a "prompt for social post").
- **`blog_post_builder_cli`** – reads one JSON sidecar and writes a **Jekyll** post into a GitHub Pages repo (`_posts/`), optionally copying the image into the repo under `/assets/...`.

What it does *not* try to be:

- A photo library manager
- A publishing tool (it writes files; you commit/publish)
- A general EXIF editor (it focuses on a small set of IPTC fields)

---

## Design notes (important behavior changes)

- The JSON sidecar next to an image is the *factual core* for the image. It contains objective fields (titles, descriptions, keywords) produced by the model or read from existing IPTC.
- Social post content (platform-specific hashtags, short social captions, etc.) is written to a separate derived file with the suffix `.social.json` (for example `IMG_0001.json` is the factual core and `IMG_0001.social.json` contains the social/post variants). This keeps the core data factual and stable while social prompts/hashtags can be regenerated or edited independently.
- When the CLI requests platform-specific hashtags (e.g. for Twitter/X, Instagram, Mastodon), the tool validates the model output. If the model returns an empty list for any requested platform, the CLI will print a clear warning to stderr and exit with a non-zero status. This validation prevents silently publishing posts with missing required tags.
- CLI behavior follows standard patterns used elsewhere in the repo: argparse-style flags, clear warnings printed to stderr, non-zero exit codes on validation failures, and explicit overwrite flags to avoid accidental changes.

---

## CLI usage (recommended)

### Build a website gallery from sidecars

`gallery-builder` assembles existing image sidecars into an ordered `gallery.json`
array. Gwen or Lumia can generate sidecars for new images first; this exporter
does not call a model, copy images, or publish social posts.

From the `image_description` checkout, process a whole folder:

```bash
python scripts/build_gallery.py "assets/Ooh La La Bijoux" \
  --image-root ../marie-parie-web
```

For a selected gallery, give image filenames in the desired display order:

```bash
python scripts/build_gallery.py "assets/Ooh La La Bijoux" \
  --image-root ../marie-parie-web \
  --images "necklace.jpg" "earrings.png"
```

The same command works for a folder in `junwin.github.io` with that checkout as
`--image-root`. After installation, `gallery-builder` is the equivalent console
command; `python -m src.image_description.cli.gallery_builder_cli` also works
from the source checkout.

- Folder mode includes supported JPG/JPEG/PNG images directly in the folder,
  alphabetically by filename. It does not recurse or scan JSON files as images.
- With `--image-root`, the folder argument must be relative to the website home
  folder, and sidecar identities are validated against that root. Without it,
  the folder itself is the metadata root. Output `file` is always a basename
  relative to the gallery folder, matching the website popup format.
- Each selected image needs its existing `<image_stem>.json` sidecar. Full
  metadata, including custom fields, captions, hashtags, `can_publish` and
  `publish_history`, stays in those sidecars. Gallery records contain only
  `file` and `alt`. Publishing readiness does not filter gallery selection.
- `alt` comes from `image_description` (legacy
  `visually_challenged_description` is accepted). `image_relative_path` is
  validated against the actual image and metadata root when present; `file`
  contains only the selected image's original filename, without the folder prefix.
  Names remain unencoded in JSON, preserving spaces and original filenames.
- The output is `<folder>/gallery.json`, replaced atomically after all entries
  pass validation. An empty folder, missing sidecar, blank alt text, conflicting
  image identity or invalid path exits with status 2 and keeps the previous
  gallery intact. Unselected images and individual sidecars are never changed.
- Images sharing a stem (for example `photo.jpg` and `photo.png`) cannot both use
  `photo.json`. The image stem `gallery` is reserved for the output filename.
- Website consumers should resolve `file` relative to the directory containing
  `gallery.json`, as the Marie Parie popup already does.

Example output:

```json
[
  {
    "file": "necklace.jpg",
    "alt": "A gold-colored pendant on a fine chain."
  }
]
```

Directory-based social-post generation ignores `gallery.json`; it continues to
use the individual sidecars as the source of publishing metadata.

To see the available options for the CLIs use the module invocation (recommended when running from the repo):

- `python -m src.image_description.cli.image_cli --help`
- `python -m src.image_description.cli.post_builder_cli --help`
- `python -m src.image_description.cli.blog_post_builder_cli --help`

Notes on flags and behavior you should expect:

- Overwrite policy: when a JSON sidecar already exists the `describe` command will skip that image by default. To force regeneration of the factual sidecar use `--overwrite-sidecar` (also available as `--overwrite`).
- Warnings and exits: validation issues (for example, empty hashtags for a requested platform) are printed to stderr as warnings and cause the CLI to exit with a non-zero status. The intent is to make these problems obvious in automation/CI.
- Sidecar naming: the factual core is `<image_basename>.json`. The social derivative is `<image_basename>.social.json` and may contain platform keys with arrays of hashtags or short prompts for each platform.

### Why `python -m src.image_description...`?

This repo uses a `src/` layout. When you run the tools directly from the repo in a virtualenv (without doing an editable install), Python will not automatically find the `image_description` package unless you include `src.` in the module path.

So, from the repo root, this works reliably:

- `python -m src.image_description.cli.image_cli ...`

Whereas this may fail unless you have installed the package (e.g. `pip install -e .`) or otherwise adjusted `PYTHONPATH`:

- `python -m image_description.cli.image_cli ...`

Target-state console scripts (when the package is installed) would be:

- `image`
- `post-builder`
- `blog-post-builder`

These console scripts map to the same CLI entry points as the module invocations above.

---

The design is:

- **General, reusable metadata first** (titles, descriptions, keywords).
- **Tailored prompts later**, when you actually want to create a social post or blog entry.

---

## 1. Prerequisites

### 1.1 Python and virtual environment

You'll need Python 3.11 or newer (Galet requires 3.11+).

From the project directory:

```bash
cd ~/src/repos/image_description
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

The `pyproject.toml` is the single source of runtime dependencies and CLI entry points.
The command installs the project and all declared Python dependencies,
including `pytest` and `PyYAML`. If you intentionally develop against a sibling
Galet checkout, see the alternative command in **Install and verify** above.
Optional extras: `.[ngrok]` and `.[gemini]`.
`requirements.txt` remains only as a compatibility shortcut to `-e .`.

### 1.2 OpenAI credentials

The project expects your OpenAI API key to be stored in a small JSON file, and the path to that file is configured via `config.json`.

1. Create a credentials directory, for example:

   ```bash
   mkdir -p /home/junwin/credential
   ```

2. Create `oaicred.json` inside that directory:

   ```json
   {
     "openai_api_key": "sk-...your-key-here..."
   }
   ```

3. In the project root (`~/src/repos/image_description`), create a `config.json`:

   ```json
   {
     "credential_path": "/home/junwin/credential"
   }
   ```

On Windows you can either:

- Use a different `credential_path` in `config.json` (e.g. `"C:/Users/you/credential"`), or
- Set the `CREDENTIAL_PATH` environment variable to override the path.

The code will look for `oaicred.json` in `credential_path` and read `openai_api_key` from there.

You can also override the key via the `OPENAI_API_KEY` environment variable if you prefer.

### 1.3 exiftool (required for IPTC read/write)

The image tool reads and writes **IPTC metadata** (title/description/keywords) by calling the command-line tool **ExifTool**.

Install it and make sure it's on your `PATH`:

- **Ubuntu/Debian**:

  ```bash
  sudo apt-get update
  sudo apt-get install exiftool
  ```

- **macOS** (Homebrew):

  ```bash
  brew install exiftool
  ```

- **Windows**:

  - Download from https://exiftool.org/
  - Put `exiftool(-k).exe` somewhere stable (e.g. `C:\Tools\exiftool\exiftool.exe`).
  - Add that folder to your `PATH`.

Verify it works:

```bash
exiftool -ver
```

> Note: If you only use `describe` (JSON sidecars) you can get pretty far without ExifTool, but `embed` requires it.

---

## 2. `image_cli` – generate and embed metadata

`image_cli` is the main tool that talks to the OpenAI API and manages JSON sidecar files.

It has two subcommands:

- `describe` – generate JSON metadata sidecars for images.
- `embed` – write metadata from JSON back into the image files.

### 2.1 Command-line interface

```bash
python -m src.image_description.cli.image_cli describe PATH [--preset PRESET]
python -m src.image_description.cli.image_cli embed DIRECTORY
```

- `PATH` can be a single image file or a directory of images.
- `describe` prints the image and JSON sidecar paths for each successful write, gives a reason for each skipped image, and ends with counts for images described, sidecars created or updated, and images skipped.
- `DIRECTORY` must be a directory containing images and their JSON sidecars.
- `PRESET` selects which prompt preset to use (see below).

### 2.2 Basic usage: describe a directory of images

From the project root:

```bash
cd ~/src/repos/image_description
source .venv/bin/activate

python -m src.image_description.cli.image_cli describe /path/to/your/images
```

For each supported image file (e.g. `.jpg`, `.jpeg`, `.png`) in that directory, the script will:

1. Read existing IPTC metadata (title, description, keywords) if present.
2. Call the OpenAI vision model with a prompt preset.
3. Receive structured JSON from the model.
4. Merge existing and new keywords.
5. Write a JSON sidecar file next to the image, e.g.:

```
2A9A8326.jpg   -> 2A9A8326.json
2A9A8326.social.json  -> derived social prompts/hashtags (optional)
```

The factual JSON sidecar (the core) includes objective fields such as:

```json
{
  "original_title": "...",
  "original_description": "...",
  "title": "...",
  "image_description": "...",
  "enhanced_description": "...",
  "keywords": ["...", "..."]
}
```

Social/post-specific variants (hashtags, platform captions) are written to `*.social.json`. Example:

```json
{
  "platforms": {
    "instagram": {
      "hashtags": ["#city", "#streetphotography"],
      "caption": "Short caption tailored for Instagram."
    },
    "x": {
      "hashtags": ["#city", "#photo"],
      "caption": "Short caption for X (Twitter)."
    }
  }
}
```

If you request platform hashtags during the `describe` step, the CLI validates the hashtags arrays: if the model returns an empty array for any requested platform the tool will print a warning and exit with a non-zero status.

### 2.3 Prompt presets

Named prompt presets control how the model describes the image. Two presets are currently defined:

- `orwell_basic` – simple, clear description and keywords.
- `orwell_ways_of_seeing` – inspired by John Berger's "Ways of Seeing", with a focus on what the image is trying to say.

Choose a preset with `--preset`:

```bash
python -m src.image_description.cli.image_cli describe /path/to/images --preset orwell_basic
python -m src.image_description.cli.image_cli describe /path/to/images --preset orwell_ways_of_seeing
```

If you omit `--preset`, the default is `orwell_ways_of_seeing`.

### 2.4 Describe a single image

```bash
python -m src.image_description.cli.image_cli describe /path/to/images/2A9A8326.jpg
```

This will create `/path/to/images/2A9A8326.json` (and `2A9A8326.social.json` if social prompts/hashtags were requested).

### 2.5 Embed metadata back into images

Once you're happy with the JSON sidecars, you can write the metadata back into the image files using `embed`:

```bash
python -m src.image_description.cli.image_cli embed /path/to/images
```

For each image with a matching JSON file, the script will:

- Set the IPTC title from `title` (or `original_title` if `title` is missing).
- Set the IPTC description from `enhanced_description` (or `original_description` if missing).
- Set IPTC keywords from the `keywords` list.

This uses `exiftool` under the hood.

> Tip: keep backups of your original images (or work on copies) when experimenting with metadata embedding.

---

## 3. `post_builder_cli` – export metadata as YAML or Markdown

`post_builder_cli` reads one of the JSON sidecar files and produces a clean YAML or Markdown file containing the metadata.

### 3.1 YAML output

```bash
python -m src.image_description.cli.post_builder_cli \
  /path/to/images/2A9A8326.json \
  --format yaml
```

This will print YAML to stdout (or you can use `--output` to write a file).

### 3.2 Markdown output

```bash
python -m src.image_description.cli.post_builder_cli /path/to/images/2A9A8326.json
```

This prints Markdown to stdout (or use `--output` to write a file).

### 3.3 Social prompts and image path

- `post_builder_cli` can optionally include social prompts/hashtags in its output when a corresponding `*.social.json` exists.
- Use `--no-prompt` to omit the social prompt from the generated output.
- You can also pass `--image-path` to specify the path to the image as it should appear in the final document.

---

## 4. `blog_post_builder_cli` – write a Jekyll post into a repo

`blog_post_builder_cli` takes a JSON sidecar and writes a Jekyll-compatible Markdown post into a GitHub Pages repo.

### 4.1 Command-line interface

```bash
python -m src.image_description.cli.blog_post_builder_cli JSON_PATH --out-root /path/to/jekyll/repo [options]
```

### 4.2 Example

```bash
python -m src.image_description.cli.blog_post_builder_cli \
  /home/junwin/nucshare/2025/Brisbane/Output/web/R0004509.json \
  --date 2025-12-24 \
  --out-root /home/junwin/src/repos/junwin.github.io \
  --image /assets/images/junwin/2025/R0004509.jpg \
  --categories photography
```

Important detail (matches the current code):

- The **output filename** always uses **today's date**, not `--date`:
- `<out-root>/_posts/<TODAY>-<json_basename>.md`

---

## 5. Tests and CI

- Tests are located in the `tests/` directory in the repo. Run them with `pytest -q` from the project root inside the virtualenv.
- The test suite includes validation-related tests that ensure the CLI prints warnings and returns non-zero exit codes when social hashtag generation returns empty arrays for requested platforms. If you modify the CLI behavior, update these tests accordingly.

---

## 6. VS Code integration

Use the `.vscode/launch.json` configurations to run the tools via `module` (equivalent to `python -m ...`).

You can edit the paths in `"args"` to point at whatever directory you are currently working on.

There are also presets for `post_builder_cli` that operate on the currently open file:

- **Python: Build post from JSON (YAML) [module]**
- **Python: Build post from JSON (Markdown) [module]**


## Facebook Page photo publishing

Facebook joins Mastodon, Pixelfed, Bluesky and Tumblr as a separate publishing CLI.
It uses the same sidecar caption rules (`original_description`, with fallback to
`image_description`, plus title and hashtags) and appends to `publish_history`
after a successful upload. Only JPEG files are supported at present.

Store the long-lived Page access token **outside the repository** as JSON:

```json
{
  "page_id": "YOUR_FACEBOOK_PAGE_ID",
  "page_access_token": "YOUR_LONG_LIVED_PAGE_TOKEN"
}
```

By default the CLI reads `~/.config/facebook/page_credentials.json`, matching
the token setup script. On another machine, set `FACEBOOK_CREDENTIAL_PATH`
to the absolute path of your saved JSON credential file, or use
`--credentials PATH`. Never commit the file or log its contents.

From an editable installation (`pip install -e .`):

```bash
facebook post "/path/to/photo.jpg" --dry-run
facebook post "/path/to/photo.jpg"
facebook post "/path/to/photo.jpg" --caption-field social_caption
```

Or from a source checkout with `src` on your Python path:

```bash
python -m image_description.cli.facebook_cli post "/path/to/photo.jpg" --dry-run
```

Publishing uploads to Graph API `/{page_id}/photos`. Successful responses
record the Facebook post ID (or photo ID when no post ID is returned) in the
JSON sidecar. Dry runs need no Facebook credentials and do not alter sidecars.
The Page token must have `pages_manage_posts` and `pages_read_engagement`.


## Instagram photo publishing

Instagram publishing follows the Facebook CLI's sidecar caption and history rules.
The Instagram Login API uses **separate** credentials and requires the JPEG to
be accessible at a public HTTPS URL. The local image is used to locate its
sidecar; Instagram fetches the bytes from `--image-url`. Ensure the URL points
to the same photograph as the local file. Publishing is a real public post.

Save the Instagram Login token outside the repository, by default at
`~/.config/instagram/jdunwin_credentials.json`:

```json
{
  "instagram_user_id": "YOUR_INSTAGRAM_ACCOUNT_ID",
  "username": "jdunwin",
  "access_token": "YOUR_INSTAGRAM_ACCESS_TOKEN"
}
```

Override with `INSTAGRAM_CREDENTIAL_PATH` or `--credentials PATH`.
Keep the token secret. This does not modify Facebook credentials.

After `pip install -e .`:

```bash
instagram post "/path/to/photo.jpg" --image-url "https://example.com/photo.jpg" --dry-run
instagram post "/path/to/photo.jpg" --image-url "https://example.com/photo.jpg"
instagram post "/path/to/photo.jpg" --image-url "https://example.com/photo.jpg" --caption-field social_caption
```

Or run `python -m image_description.cli.instagram_cli post ...`.

The publisher creates a container, polls until status `FINISHED`, calls
`media_publish`, then attempts to retrieve the permalink. Once the publish
response returns a media ID, a permalink lookup failure does not retry
publication; the media ID is still recorded in `publish_history`.
Dry runs require no credentials or network calls and never update sidecars.
Do not repeat a publish after an uncertain network failure without checking
Instagram first to avoid duplicates.

Instagram automatic cross-posting to Threads has **not** been established
for API-created posts and is not tracked by this CLI.

### Read comments on recent Instagram posts

Use the existing Instagram Login credentials to read comments on the ten most
recent posts returned by Instagram, including posts created outside this tool:

```bash
instagram comments --posts 10
instagram comments --posts 10 --json > instagram-comments.json
instagram comments --posts 10 --no-replies
instagram comments --posts 5 --credentials /path/to/instagram_credentials.json
```

Or use `python -m image_description.cli.instagram_cli comments --posts 10`.
`--posts` defaults to 10 and must be positive. This is a read-only operation:
it neither publishes/moderates comments nor changes local sidecars or history.
No local images or ngrok tunnel are needed.

The text report groups comments beneath each post's date, caption, media ID and
permalink. Comment IDs, timestamps, author usernames (where returned by Meta),
and text are shown, with replies indented beneath their parent comment. JSON
output contains an `instagram_user_id` and a `posts` array with nested
`comments` and `replies`. Missing author information is shown as "unknown author"
in text output. A post with an empty comments response remains in the report.

The reader follows cursor pagination for posts, comments and replies. Replies
are included by default; use `--no-replies` to reduce requests (otherwise each
parent comment needs its own replies request, plus any additional pages). Only
comments exposed to the token by Instagram can be reported.

The Instagram Login route requires `instagram_business_basic` and
`instagram_business_manage_comments`. If these were already granted to your
existing token, no credential change is needed. Requesting a permission in the
app dashboard does not by itself establish that an existing token has that
grant. Authorization failures print the API error and a permission hint;
expired tokens retain their original error. Errors exit nonzero without
printing a misleading empty or partial report. This command does not inspect
or change token grants.

API reference: [Meta Instagram comment moderation](https://developers.facebook.com/docs/instagram-platform/instagram-api-with-instagram-login/comment-moderation/).

### Instagram publishing through temporary ngrok hosting

For a local JPEG that is not already available on a public site, install the
optional extra and configure your ngrok **authtoken** (not your Instagram token)
using the ngrok CLI/config or `NGROK_AUTHTOKEN`:

```bash
pip install -e '.[ngrok]'
ngrok config add-authtoken YOUR_NGROK_AUTHTOKEN
instagram post /path/to/photo.jpg --ngrok --dry-run
instagram post /path/to/photo.jpg --ngrok
```

The `--ngrok` option starts a short-lived server bound to localhost which
serves **only the requested JPEG** at a random path, starts a pyngrok HTTPS
tunnel, and keeps both alive through Instagram container creation, readiness
polling, and publishing. It closes the tunnel and server after the publish
attempt, even on errors. No directory listing or other local file is served.

`--ngrok` and `--image-url` are mutually exclusive. Both work with the
existing caption-building, sidecar publishing history, and `--credentials`
options. A dry run does not open a tunnel or publish anything.

**Be aware:** running without `--dry-run` creates a **real public Instagram
post**. Ensure the JPEG's matching sidecar is present. After an uncertain
publish network failure, check Instagram before retrying to avoid duplicates.
ngrok requires internet access and your account may impose tunnel limits;
if a manual ngrok agent is already running, stop it if your plan disallows
multiple agents/tunnels.

## Instagram Reels (standalone)

Reels are deliberately **outside** the normal image description/publishing
pipeline. They reuse the existing Instagram Login credentials and require an
MP4 plus an adjacent JSON sidecar of the same stem.

A simple sidecar is enough (image-specific fields are optional):

```json
{
  "original_title": "A walk in Somerset",
  "original_description": "A brief video from the countryside.",
  "hashtags": "#somerset #video"
}
```

After `pip install -e '.[ngrok]'`, run:

```bash
instagram-reel /path/to/video.mp4 --ngrok --dry-run
instagram-reel /path/to/video.mp4 --ngrok
instagram-reel /path/to/video.mp4 --video-url https://example.com/video.mp4
```

The ngrok mode serves **only** the selected MP4, with HTTP Range support.
It stays available until Instagram finishes processing/publishing the Reel,
then closes. You can use `--no-share-to-feed` to request Reels-only placement,
or `--caption-field`, `--text`, and `--credentials` as with photo publishing.

A successful publication adds an `instagram` entry to the video sidecar's
`publish_history`. The existing photo publisher, gallery generation,
and engagement scanning are **not** changed. Video metadata generation,
codec conversion and Threads cross-posting are not included.

This is a live publishing command: if a network failure occurs near
`media_publish`, check Instagram before retrying to avoid duplicate Reels.

## Collect engagement stats

From the source checkout:

```bash
python -m src.image_description.cli.ratings_cli scan /path/to/photos
```

The scanner reuses stats checked within the last day. For each platform post
older than three weeks that already has stats, it then fetches with probability
0.2 per eligible run. Weekly scans check an older post every five runs on average;
there is no guaranteed maximum interval. Recent posts, posts without stats, and
posts with missing or invalid publication dates are fetched normally.

Override the defaults with `--older-than-weeks 3 --older-post-probability 0.2`.
The threshold accepts non-negative weeks and the probability must be between
0 and 1. Use probability 1 to disable sampling while retaining the one-day cache,
or `--refresh` to bypass both the cache and sampling. Existing platform filters
still apply.

Scan output includes `last checked` for fetched, cached, skipped older posts,
and failed fetches (the last successful check). JSON rows expose `scanned_at`.
Skipped entries show `skipped (older post)` in the scan output (and
`"skipped": "older post"` in JSON rows). They keep their saved counts and
`scanned_at`; scores are still recalculated from stored data. Only live fetches
incur the existing request/file delays. `--dry-run` still fetches eligible posts
without saving changes.


## Marie-Parie fitting and smoother Reel motion

Before preparing a mixed batch, Gwen can inspect all image dimensions **without
calling an AI model**:

```bash
marie-inspect /home/junwin/Pictures/incomming-mp/batch-XXXX --format reel --json
```

This reports each photo's dimensions, orientation, estimated percentage lost
under a central 9:16 crop, and a conservative fit recommendation. Geometry
alone cannot locate faces, garments, or other important subjects; the final
choice belongs to Arla.

Resizing retains existing modes, now with custom padding colour:

```bash
# Keep every part of a square/landscape photograph on a grey 9:16 canvas.
marie-resize INPUT --output OUTPUT --format reel --fit contain --background "#888888"

# Fill 9:16 by cropping the sides or top/bottom (Arla should review the crop).
marie-resize INPUT --output OUTPUT --format reel --fit cover

# Preserve original proportions; no artificial border (web/editorial use).
marie-resize INPUT --output OUTPUT --format web --fit natural
```

A fit option applies to the whole call: for a mixed batch that needs different
fits per photo, run the resize command separately on selected subsets and
assemble approved results in their final Reel input folder.

```bash
# Two-times intermediate motion rendering is the default. Set 1 to compare
# the original renderer, or 3 for higher quality at greater CPU/memory cost.
marie-video INPUT --output OUTPUT/reel.mp4 --movement zoom --supersample 2
```

The supersampled zoom reduces pixel-grid stepping by sampling movement on a
larger frame, then downsampling with Lanczos. It does not guarantee zero jitter:
frame rate, display refresh rate and source patterns can also affect smoothness.

AI-assisted reframing / generative expansion is deliberately **not** part of
this stage; it would require separate user opt-in, model cost approval and a
clear distinction between original merchandise photos and synthesized content.


## Marie-Parie UAT workspace (new batches)

The workflow uses a single workspace under `~/Pictures/marie-parie`. Lucy's
`attachments export` operation should use `external_root="pictures"` and
`relative_path="marie-parie/incoming"`, which creates a fresh
`batch-xxxxxxxxxxxx` folder automatically.

```text
~/Pictures/marie-parie/
├── incoming/
│   └── batch-0123456789ab/        # Original exported uploads, unchanged
├── prepared/
│   ├── web/
│   │   └── batch-0123456789ab/    # Resized website photos + sidecars
│   └── reel/
│       └── batch-0123456789ab/    # Images with approved Reel fitting
└── output/
    └── reels/
        └── batch-0123456789ab.mp4 # Finished Reel
```

The `marie-batch` command translates one returned batch ID into all paths,
so the agent or operator does not have to assemble destination paths manually.
It accepts an optional `--workspace` to override the default location.
It never modifies the original `incoming` files.

```bash
# Inspect the batch and see recommended crop/contain options (no AI calls)
marie-batch --batch batch-0123456789ab inspect

# Preserve whole photos on a neutral grey 9:16 frame
marie-batch --batch batch-0123456789ab resize \
  --format reel --fit contain --background "#888888"

# Alternative: crop the photographs to fill the 9:16 canvas
marie-batch --batch batch-0123456789ab resize \
  --format reel --fit cover --overwrite

# Generate the completed MP4, including gentle supersampled zoom
marie-batch --batch batch-0123456789ab reel --seconds 15

# Prepare web images separately; naming/description/publishing continues
# through the existing marie-describe, marie-rename, and marie-publish CLIs
marie-batch --batch batch-0123456789ab resize --format web

# Print all locations for scripts and agent handlers
marie-batch --batch batch-0123456789ab paths
```

A fit choice applies to an entire resize invocation. When mixing styles
per image, use the existing `marie-resize` command on selected source subsets
and the same batch's destination folder. New folders are created as needed;
no migration or renaming of historical batches is performed.

The batch output path is deterministic. The Reel command refuses to overwrite
an existing MP4 unless explicitly called with `--overwrite`. This makes
repeat operations in an agent-driven session safer.

### Reel background options for Arla

Reel resizing now defaults to `--fit contain-blur`: the entire original is
kept sharp and uncropped, while an enlarged, blurred, dimmed copy fills 9:16.
This does not call an AI model.

```bash
marie-batch --batch batch-0123456789ab resize --format reel
marie-batch --batch batch-0123456789ab resize --format reel --fit contain --background '#888888' --overwrite
marie-batch --batch batch-0123456789ab resize --format reel --fit cover --overwrite
```

Website resizing still defaults to natural proportions. When changing the
fitting of images already prepared, specify `--overwrite` to regenerate them.

### Website descriptions and approved descriptive filenames

After resizing website images, **before copying them to the private gallery preview**:

```bash
marie-batch --batch batch-0123456789ab describe
marie-batch --batch batch-0123456789ab review-names
# Only after Arla approves the proposed filenames:
marie-batch --batch batch-0123456789ab rename --apply
```

`describe` uses the existing Marie-Parie AI preset and creates or refreshes
JSON/YAML metadata and numbered descriptive filename suggestions. It incurs
model requests for images without descriptions. `review-names` makes no changes.
`rename --apply` renames the prepared JPG and matching sidecars together,
never the uploaded originals; there is also a non-destructive `rename` preview.
The finished web folder is then ready for `marie-publish` into an isolated
website preview worktree. For a repeat batch, check existing sidecars and avoid
`describe --overwrite` unless metadata regeneration is explicitly wanted.


### Reel count, timing and zoom direction

When Arla requests "five seconds per image", treat this as final video duration
including transitions: six photos × five seconds = **30 seconds**. The renderer
overlaps adjacent source clips internally while preserving the requested final
duration. `--seconds` remains an explicit total-duration override.

Prepare Reel JPEGs from the originals (full photograph on a blurred background):

```bash
marie-batch --batch batch-cbf6e10ca08f resize --format reel
marie-batch --batch batch-cbf6e10ca08f reel \
  --seconds-per-image 5 --movement zoom-out --fade 0.4 --overwrite
```

`marie-batch reel` automatically expects as many prepared JPEGs as there are
original input images in the same batch. It refuses to render if the counts
differ. For standalone `marie-video`, use `--expected-images N` to enforce
the same check. The renderer prints the selected filenames and final
duration before invoking FFmpeg. Only serve the output after the render
succeeds. `--movement zoom` zooms in; `--movement zoom-out` zooms out.



## Media storyboards (experimental)

A storyboard records a deliberate image order and an enabled/disabled selection
without renaming, copying or modifying the original or prepared photographs. It
is designed to support a future Lucy thumbnail editor for Reels and other image
publishing. Storyboards currently use the prepared Reel images in a Marie-Parie
batch; other publishing workflows can reuse the validation/model layer.

```bash
# First, prepare Reel images normally.
marie-batch --batch batch-xxxxxxxxxxxx resize --format reel --fit contain-blur

# Create a storyboard in ~/Pictures/marie-parie/storyboards/<batch>.json.
marie-batch --batch batch-xxxxxxxxxxxx storyboard --create

# Inspect its current order, enabled flags, optional cached sidecar summaries and SHA.
marie-batch --batch batch-xxxxxxxxxxxx storyboard

# Save edits from an external JSON file, using the last retrieved SHA.
marie-batch --batch batch-xxxxxxxxxxxx storyboard \
  --update-from edited-storyboard.json --expected-sha <sha256>

# Any subsequent Reel uses the saved selection and exact order automatically.
marie-batch --batch batch-xxxxxxxxxxxx reel --seconds-per-image 5 --movement zoom-out
```

Each manifest contains `version: 1`, the batch identifier, and an ordered
`images` array with `filename`, `enabled`, and `summary` fields. To remove
a photo from the resulting Reel, change its `enabled` field to `false`;
the photograph remains on disk. The sequence can be rearranged without
renaming images. All prepared images must be represented exactly once, even
when disabled. The Reel refuses stale, incomplete, duplicate, or path-escaping
manifests. At least one image must remain enabled.

Existing batches without a storyboard are unchanged and retain sorted
filename order. Cached `.json` sidecar descriptions are reused when creating
the initial storyboard; descriptions do not trigger AI calls. A saved
storyboard does not authorize publication or website updates.

`--create --overwrite` explicitly **resets** a storyboard and discards
its prior ordering. Interactive editors should read the SHA first and
include it with updates to reject stale edits.
