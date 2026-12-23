import os
from collections import Counter
from typing import List, Literal, Optional

from ..paths import is_image_file, iter_images, sidecar_path_for_image
from ..sidecar import Sidecar
from .iptc import get_exif_date, show_image_iptc_meta, write_iptc_meta
from .openai_client import generate_openai_description_and_keywords


MAX_FILE_SIZE_MB = 20
DescribeStatus = Literal["created", "updated", "skipped"]


def file_size_mb(path: str) -> float:
    return os.path.getsize(path) / (1024 * 1024)


def merge_keywords(existing: List[str], new: List[str]) -> List[str]:
    """Normalize and deduplicate keywords, including legacy comma-packed lists."""
    seen = set()
    merged: List[str] = []
    for item in (existing or []) + (new or []):
        if item is None:
            continue
        for piece in str(item).split(","):
            keyword = piece.strip()
            if keyword and keyword.casefold() not in seen:
                seen.add(keyword.casefold())
                merged.append(keyword)
    return merged


def build_hashtags(keywords: List[str]) -> str:
    """Build a space-separated hashtag string from keywords.

    Notes:
    - Keywords sometimes come back as a single comma-separated string
      (e.g. "photography, photo, Nature"). We split those into individual tags.
    - We normalize by lowercasing and removing spaces.
    - We de-duplicate case-insensitively.
    """

    seen = set()
    tags: List[str] = []

    for kw in keywords:
        if kw is None:
            continue

        # Split comma-separated keyword strings into individual tokens
        parts = [p.strip() for p in str(kw).split(",")]
        for part in parts:
            if not part:
                continue

            normalized = part.replace(" ", "").lower()
            if not normalized:
                continue

            if normalized not in seen:
                seen.add(normalized)
                tags.append("#" + normalized)

    return " ".join(tags)


def process_image(
    image_path: str,
    preset: str,
    overwrite: bool = False,
    max_side: Optional[int] = None,
    model: str = "gpt-4o-mini",
    provider: Optional[str] = None,
    credential_path: Optional[str] = None,
    image_root: Optional[str] = None,
    suggest_filename: bool = False,
) -> DescribeStatus:
    """Process a single image and write a JSON sidecar.

    If a sidecar already exists and overwrite is False, the image will be skipped
    early (before any model calls) to avoid unnecessary network usage.
    Returns the outcome after saving the sidecar or deciding to skip the image.

    Args:
        image_path: Path to the image file.
        preset: Prompt preset name to use when calling the model.
        overwrite: If True, existing sidecar files will be overwritten. Default False.
        image_root: Optional root used to record image_relative_path. The image
                    must resolve inside this root. Without a root, the basename
                    is recorded as the relative path.
        max_side: If set, downscale image in-memory before sending to the API.
                  Longest side will not exceed this many pixels. Original file
                  is never modified.
        model: Model name (default gpt-4o-mini).
        provider: Explicit galet provider; None -> routing (openai fallback).
        credential_path: Directory with galet credential files; None -> galet defaults.
    """
    if not is_image_file(image_path):
        print(f"Skipping non-image file: {image_path}")
        return "skipped"

    size_mb = file_size_mb(image_path)
    if size_mb > MAX_FILE_SIZE_MB:
        print(
            f"Skipping {image_path}: file size {size_mb:.2f} MB exceeds limit of {MAX_FILE_SIZE_MB} MB"
        )
        return "skipped"

    json_file_path = sidecar_path_for_image(image_path)
    sidecar_exists = os.path.exists(json_file_path)
    if sidecar_exists and not overwrite:
        print(f"Skipping {image_path}: sidecar {json_file_path} already exists")
        return "skipped"

    # Image identity is essential sidecar data. Calculate it before constructing
    # and saving the sidecar so an incomplete sidecar is never written.
    image_abs = os.path.realpath(image_path)
    if image_root is not None:
        root_abs = os.path.realpath(image_root)
        try:
            common = os.path.commonpath([root_abs, image_abs])
        except ValueError as exc:
            raise ValueError(
                f"Image path cannot be resolved against image root: {image_path}"
            ) from exc
        if common != root_abs:
            raise ValueError(
                f"Image path is outside image root: image={image_abs}, root={root_abs}"
            )
        image_relative_path = os.path.relpath(image_abs, start=root_abs)
    else:
        image_relative_path = os.path.basename(image_abs)

    if max_side is not None:
        print(f"Processing {image_path} ({size_mb:.2f} MB, max-side={max_side})")
    else:
        print(f"Processing {image_path} ({size_mb:.2f} MB)")

    existing_title, existing_description, existing_keywords, existing_alt_text = show_image_iptc_meta(image_path)
    capture_datetime = get_exif_date(image_path)

    generated = generate_openai_description_and_keywords(
        image_path,
        existing_title,
        existing_description,
        existing_keywords,
        preset=preset,
        max_side=max_side,
        model=model,
        provider=provider,
        credential_path=credential_path,
        **({"include_filename": True} if suggest_filename else {}),
    )
    img_desc, enhanced_desc, social_caption, new_keywords = generated[:4]
    suggested_name = generated[4] if suggest_filename and len(generated) > 4 else ""

    # Use existing IPTC alt text if present, otherwise the AI-generated one.
    image_description = existing_alt_text if existing_alt_text else img_desc

    merged_keywords = merge_keywords(existing_keywords, new_keywords)
    hashtags = build_hashtags(merged_keywords)

    sidecar = Sidecar(
        original_title=existing_title,
        original_description=existing_description,
        title=existing_title,
        image_description=image_description,
        enhanced_description=enhanced_desc,
        keywords=merged_keywords,
        hashtags=hashtags,
        social_caption=social_caption,
        capture_datetime=capture_datetime,
        image_filename=os.path.basename(image_abs),
        image_relative_path=image_relative_path,
    )

    if suggest_filename:
        sidecar.extra["suggested_filename"] = suggested_name
    sidecar.save(json_file_path, image_root=image_root)
    status = "updated" if sidecar_exists else "created"
    print(f"{status.capitalize()} sidecar: {json_file_path} (image: {image_path})")
    return status


def process_directory(
    directory: str,
    preset: str,
    overwrite: bool = False,
    max_side: Optional[int] = None,
    model: str = "gpt-4o-mini",
    provider: Optional[str] = None,
    credential_path: Optional[str] = None,
    image_root: Optional[str] = None,
) -> Counter[DescribeStatus]:
    """Process all images in a directory and count each outcome.

    Args:
        directory: Directory to search for images.
        preset: Prompt preset name to pass to process_image.
        overwrite: If True, existing sidecar files will be overwritten. Default False.
        image_root: Optional root used to record each image's relative path.
        max_side: If set, downscale images in-memory before sending to the API.
                  Original files are never modified.
        model: Model name (default gpt-4o-mini).
        provider: Explicit galet provider; None -> routing (openai fallback).
        credential_path: Directory with galet credential files; None -> galet defaults.
    """
    return Counter(
        process_image(path, preset=preset, overwrite=overwrite, image_root=image_root,
                      max_side=max_side, model=model, provider=provider,
                      credential_path=credential_path)
        for path in iter_images(directory)
    )


def embed_metadata(directory: str) -> None:
    """Read JSON sidecars and write selected fields back into image IPTC."""
    for path in iter_images(directory):
        json_file_path = sidecar_path_for_image(path)
        if not os.path.exists(json_file_path):
            continue

        try:
            sidecar = Sidecar.load(json_file_path)
        except Exception as e:  # noqa: BLE001
            print(f"Error reading {json_file_path}: {e}")
            continue

        title = sidecar.title or sidecar.original_title
        description = sidecar.original_description or sidecar.enhanced_description
        keywords = sidecar.keywords or []
        alt_text = sidecar.image_description or ""

        write_iptc_meta(
            path,
            title=title,
            description=description,
            keywords=keywords,
            alt_text=alt_text,
        )
