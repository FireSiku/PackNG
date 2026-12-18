"""Lossless image discovery, loading, metadata extraction, and export."""

from __future__ import annotations

import hashlib
import io
import logging
import os
import re
import struct
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, PngImagePlugin

from packng.models import ExportMode, MetadataRef, UnpackConfig, VariantSpec

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
)
_NATURAL_SPLIT_RE = re.compile(r"(\d+)")
_PNG_SIGNATURE: bytes = b"\x89PNG\r\n\x1a\n"
_HIGH_BIT_MODES: frozenset[str] = frozenset(
    {"I", "I;16", "I;16B", "I;16L", "I;16N", "F", "RGB;16B", "RGB;16L"}
)


@dataclass(frozen=True, slots=True)
class DiscoveredImage:
    """Image file discovered during input directory traversal."""

    abs_path: Path
    relative_path: str
    width: int
    height: int
    file_size: int
    mtime_ns: int


@dataclass(frozen=True, slots=True)
class RawMetadata:
    """Extracted metadata prior to binary blob deduplication."""

    dpi: tuple[float, float] | None
    srgb: int | None
    gamma: float | None
    text: dict[str, str]
    icc_bytes: bytes | None
    exif_bytes: bytes | None


@dataclass(frozen=True, slots=True)
class LoadedImage:
    """Decoded 8-bit image with canonical pixel array, digest, and metadata."""

    abs_path: Path
    relative_path: str
    source_format: str
    export_mode: ExportMode
    pixels: np.ndarray
    pixel_sha256: str
    mtime_ns: int
    file_size: int
    raw_metadata: RawMetadata
    fast_png_bgr: bool = False


@dataclass(frozen=True, slots=True)
class ImageCompareResult:
    """Pixel-level comparison summary between two image files."""

    path_a: Path
    path_b: Path
    bytes_a: int
    bytes_b: int
    shape_a: tuple[int, ...]
    shape_b: tuple[int, ...]
    mode_a: str
    mode_b: str
    sha256_a: str
    sha256_b: str
    pixels_identical: bool
    differing_pixels: int
    max_channel_delta: int


def _natural_tokens(text: str) -> tuple[tuple[int, int | str], ...]:
    parts = _NATURAL_SPLIT_RE.split(text)
    key: list[tuple[int, int | str]] = []
    for part in parts:
        if part.isdigit():
            key.append((0, int(part)))
        elif part:
            key.append((1, part.lower()))
    return tuple(key)


def natural_sort_key(
    text: str,
) -> tuple[tuple[tuple[tuple[int, int | str], ...], ...], tuple[tuple[int, int | str], ...], str]:
    """Build a natural-order sort key comparing filename stems before extensions.

    Ensures bare base filenames (e.g. 'portrait.jpg') sort before suffixed variants
    (e.g. 'portrait (smiling).jpg' or 'portrait Alt.jpg') while ordering numbers naturally.

    Args:
        text: Path or filename string.

    Returns:
        Comparable tuple ordering parent folders, stem naturally, then suffix.
    """
    path = Path(text)
    parent_keys = tuple(
        _natural_tokens(part) for part in path.parent.parts if part not in ("", ".")
    )
    return (parent_keys, _natural_tokens(path.stem), path.suffix.lower())


def discover_images(inputs: list[Path]) -> tuple[list[DiscoveredImage], int]:
    """Recursively discover supported image files and read lightweight headers.

    Args:
        inputs: List of files and/or directories to inspect.

    Returns:
        Tuple of (naturally sorted list of DiscoveredImage, skipped non-image count).

    Raises:
        FileNotFoundError: If an input path does not exist.
        ValueError: If no supported images are found or duplicate relative paths collide.
    """
    candidates: list[tuple[Path, str]] = []
    skipped = 0

    for item in inputs:
        resolved = item.resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"Input path does not exist: {item}")
        if resolved.is_file():
            if resolved.suffix.lower() in SUPPORTED_EXTENSIONS:
                candidates.append((resolved, resolved.name))
            else:
                skipped += 1
        elif resolved.is_dir():
            for child in resolved.rglob("*"):
                if not child.is_file():
                    continue
                if child.suffix.lower() in SUPPORTED_EXTENSIONS:
                    rel = child.relative_to(resolved).as_posix()
                    candidates.append((child, rel))
                else:
                    skipped += 1

    if not candidates:
        raise ValueError("No supported image files found in inputs")

    candidates.sort(key=lambda pair: natural_sort_key(pair[1]))

    seen_rel: set[str] = set()
    for _, rel_path in candidates:
        if rel_path in seen_rel:
            raise ValueError(f"Duplicate relative image path detected: {rel_path}")
        seen_rel.add(rel_path)

    if len(candidates) <= 8:
        discovered = [_inspect_discovered_candidate(pair) for pair in candidates]
    else:
        workers = max(1, min(12, os.cpu_count() or 1, len(candidates)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            discovered = list(pool.map(_inspect_discovered_candidate, candidates))

    return discovered, skipped


def _inspect_discovered_candidate(pair: tuple[Path, str]) -> DiscoveredImage:
    abs_path, rel_path = pair
    _validate_png_bit_depth(abs_path)
    stat = abs_path.stat()
    with Image.open(abs_path) as im:
        if im.mode in _HIGH_BIT_MODES:
            raise ValueError(
                f"Unsupported >8-bit image mode {im.mode!r} in {abs_path}"
            )
        width, height = im.size
    return DiscoveredImage(
        abs_path=abs_path,
        relative_path=rel_path,
        width=width,
        height=height,
        file_size=stat.st_size,
        mtime_ns=stat.st_mtime_ns,
    )


def load_image(entry: DiscoveredImage) -> LoadedImage:
    """Load an 8-bit image, extract lossless pixels, metadata, and SHA-256 digest.

    Args:
        entry: DiscoveredImage descriptor.

    Returns:
        LoadedImage with canonical RGB or RGBA uint8 pixel array and exact export_mode digest.

    Raises:
        ValueError: If the image uses >8-bit color depth or an unsupported mode.
    """
    raw_bytes = entry.abs_path.read_bytes()
    _validate_png_header_bytes(raw_bytes, entry.abs_path)

    fast_png_bgr = False
    with Image.open(io.BytesIO(raw_bytes)) as im:
        source_format = (im.format or entry.abs_path.suffix.lstrip(".")).upper()
        if im.mode in _HIGH_BIT_MODES:
            raise ValueError(
                f"Unsupported >8-bit image mode {im.mode!r} in {entry.abs_path}"
            )

        raw_meta = _extract_metadata(im)
        export_mode = _resolve_export_mode(im)
        can_use_cv2_png = (
            source_format == "PNG"
            and im.mode in ("RGB", "RGBA")
            and "transparency" not in im.info
            and "icc_profile" not in im.info
        )
        expected_channels = 4 if im.mode == "RGBA" else 3
        expected_shape = (im.size[1], im.size[0])

        pixels: np.ndarray | None = None
        if can_use_cv2_png:
            cv_arr = cv2.imdecode(
                np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_UNCHANGED
            )
            if (
                cv_arr is not None
                and cv_arr.dtype == np.uint8
                and cv_arr.ndim == 3
                and cv_arr.shape[:2] == expected_shape
                and cv_arr.shape[2] == expected_channels
            ):
                conv = (
                    cv2.COLOR_BGRA2RGBA
                    if expected_channels == 4
                    else cv2.COLOR_BGR2RGB
                )
                pixels = np.ascontiguousarray(cv2.cvtColor(cv_arr, conv))
                fast_png_bgr = True

        if pixels is None:
            if export_mode in ("RGBA", "LA"):
                rgba = im.convert("RGBA")
                pixels = np.ascontiguousarray(np.asarray(rgba, dtype=np.uint8))
            else:
                rgb = im.convert("RGB")
                pixels = np.ascontiguousarray(np.asarray(rgb, dtype=np.uint8))

    export_pixels = convert_canvas_to_export_mode(pixels, export_mode)
    digest = compute_pixel_sha256(export_pixels)

    return LoadedImage(
        abs_path=entry.abs_path,
        relative_path=entry.relative_path,
        source_format=source_format,
        export_mode=export_mode,
        pixels=pixels,
        pixel_sha256=digest,
        mtime_ns=entry.mtime_ns,
        file_size=entry.file_size,
        raw_metadata=raw_meta,
        fast_png_bgr=fast_png_bgr,
    )


def load_image_pixels_only(
    abs_path: Path,
    export_mode: ExportMode,
    fast_png_bgr: bool = False,
) -> tuple[np.ndarray, bool]:
    """Decode only canonical 8-bit pixels without recomputing metadata or SHA-256.

    When fast_png_bgr is True, returns raw OpenCV BGR/BGRA uint8 pixels with
    is_bgr=True to avoid a full-canvas color swap prior to sparse coordinate packing.

    Args:
        abs_path: Path to an already-validated image file.
        export_mode: Previously resolved ExportMode for this image.
        fast_png_bgr: Whether the image was verified eligible for fast OpenCV PNG decode.

    Returns:
        Tuple of (uint8 pixel array (H, W, 3|4), is_bgr boolean flag).
    """
    if fast_png_bgr:
        raw_bytes = abs_path.read_bytes()
        cv_arr = cv2.imdecode(
            np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_UNCHANGED
        )
        expected_ch = 4 if export_mode == "RGBA" else 3
        if (
            cv_arr is not None
            and cv_arr.dtype == np.uint8
            and cv_arr.ndim == 3
            and cv_arr.shape[2] == expected_ch
        ):
            return cv_arr, True

    with Image.open(abs_path) as im:
        target = "RGBA" if export_mode in ("RGBA", "LA") else "RGB"
        return np.ascontiguousarray(np.asarray(im.convert(target), dtype=np.uint8)), False


def convert_canvas_to_export_mode(
    canvas: np.ndarray, export_mode: ExportMode
) -> np.ndarray:
    """Convert an internal 3- or 4-channel uint8 canvas to a variant's exact export_mode.

    Args:
        canvas: Contiguous uint8 array of shape (H, W, 3) or (H, W, 4).
        export_mode: Target Pillow/PackNG export mode ('RGB', 'RGBA', 'L', or 'LA').

    Returns:
        Contiguous uint8 pixel array matching export_mode channel layout.

    Raises:
        ValueError: If canvas shape or export_mode is invalid.
    """
    if canvas.ndim != 3 or canvas.shape[2] not in (3, 4):
        raise ValueError(f"Expected (H, W, 3|4) canvas, got shape {canvas.shape}")

    channels = canvas.shape[2]
    if export_mode == "RGB":
        return np.ascontiguousarray(canvas[:, :, :3])
    if export_mode == "RGBA":
        if channels == 4:
            return np.ascontiguousarray(canvas)
        alpha = np.full(canvas.shape[:2] + (1,), 255, dtype=np.uint8)
        return np.ascontiguousarray(np.concatenate((canvas, alpha), axis=2))
    if export_mode == "L":
        return np.ascontiguousarray(canvas[:, :, 0])
    if export_mode == "LA":
        lum = canvas[:, :, 0:1]
        if channels == 4:
            alp = canvas[:, :, 3:4]
        else:
            alp = np.full(canvas.shape[:2] + (1,), 255, dtype=np.uint8)
        return np.ascontiguousarray(np.concatenate((lum, alp), axis=2))
    raise ValueError(f"Unsupported export_mode: {export_mode!r}")


def compute_pixel_sha256(pixels: np.ndarray) -> str:
    """Compute canonical SHA-256 hex digest over C-contiguous uint8 pixel bytes.

    Args:
        pixels: Image pixel array of dtype uint8.

    Returns:
        64-character lowercase hexadecimal SHA-256 digest.
    """
    contiguous = np.ascontiguousarray(pixels, dtype=np.uint8)
    return hashlib.sha256(memoryview(contiguous)).hexdigest()


def deduplicate_metadata(
    raw: RawMetadata, blob_store: dict[str, bytes]
) -> MetadataRef:
    """Register binary ICC/EXIF blobs by SHA-256 and return a compact MetadataRef.

    Args:
        raw: Extracted raw metadata from a single image.
        blob_store: Mutable mapping of sha256_hex -> raw binary bytes.

    Returns:
        MetadataRef referencing deduplicated binary blobs.
    """
    icc_hash: str | None = None
    if raw.icc_bytes is not None and len(raw.icc_bytes) > 0:
        icc_hash = hashlib.sha256(raw.icc_bytes).hexdigest()
        blob_store.setdefault(icc_hash, raw.icc_bytes)

    exif_hash: str | None = None
    if raw.exif_bytes is not None and len(raw.exif_bytes) > 0:
        exif_hash = hashlib.sha256(raw.exif_bytes).hexdigest()
        blob_store.setdefault(exif_hash, raw.exif_bytes)

    return MetadataRef(
        dpi=raw.dpi,
        srgb=raw.srgb,
        gamma=raw.gamma,
        text=dict(raw.text),
        icc_blob=icc_hash,
        exif_blob=exif_hash,
    )


def save_variant_image(
    pixels: np.ndarray,
    variant: VariantSpec,
    blobs: dict[str, bytes],
    destination: Path,
    options: UnpackConfig | None = None,
) -> Path:
    """Save reconstructed pixels as lossless PNG (default) or requested JPEG.

    Args:
        pixels: Internal RGB or RGBA uint8 array of shape (H, W, 3|4).
        variant: VariantSpec supplying export_mode, metadata, and mtime_ns.
        blobs: Deduplicated binary metadata blob map (sha256_hex -> bytes).
        destination: Target file path to write.
        options: Optional UnpackConfig controlling format, compression, and mtime.

    Returns:
        Path to the written image file.
    """
    cfg = options if options is not None else UnpackConfig()
    metadata = variant.metadata
    destination.parent.mkdir(parents=True, exist_ok=True)
    export_arr = convert_canvas_to_export_mode(pixels, variant.export_mode)

    if cfg.output_format == "jpg":
        rgb_arr = convert_canvas_to_export_mode(pixels, "RGB")
        im = Image.fromarray(rgb_arr, mode="RGB")
        save_kwargs: dict[str, object] = {
            "format": "JPEG",
            "quality": cfg.jpeg_quality,
            "subsampling": 0,
        }
        if metadata.dpi is not None:
            save_kwargs["dpi"] = metadata.dpi
        if metadata.icc_blob is not None and metadata.icc_blob in blobs:
            save_kwargs["icc_profile"] = blobs[metadata.icc_blob]
        if metadata.exif_blob is not None and metadata.exif_blob in blobs:
            save_kwargs["exif"] = blobs[metadata.exif_blob]
        im.save(destination, **save_kwargs)
    else:
        im = Image.fromarray(export_arr, mode=variant.export_mode)
        pnginfo = PngImagePlugin.PngInfo()
        if (
            metadata.srgb is not None
            and metadata.icc_blob is None
            and 0 <= metadata.srgb <= 3
        ):
            pnginfo.add(b"sRGB", bytes([metadata.srgb]))
        if metadata.gamma is not None and metadata.gamma > 0:
            gamma_int = int(round(metadata.gamma * 100_000))
            pnginfo.add(b"gAMA", struct.pack(">I", gamma_int))
        for key, value in metadata.text.items():
            try:
                value.encode("latin-1")
                pnginfo.add_text(key, value)
            except UnicodeEncodeError:
                pnginfo.add_itxt(key, value)

        png_kwargs: dict[str, object] = {
            "format": "PNG",
            "compress_level": cfg.png_compress_level,
            "pnginfo": pnginfo,
        }
        if metadata.dpi is not None:
            png_kwargs["dpi"] = metadata.dpi
        if metadata.icc_blob is not None and metadata.icc_blob in blobs:
            png_kwargs["icc_profile"] = blobs[metadata.icc_blob]
        if metadata.exif_blob is not None and metadata.exif_blob in blobs:
            png_kwargs["exif"] = blobs[metadata.exif_blob]
        im.save(destination, **png_kwargs)

    if cfg.restore_mtime and variant.mtime_ns is not None:
        try:
            os.utime(destination, ns=(variant.mtime_ns, variant.mtime_ns))
        except OSError as exc:
            logger.warning("Could not restore mtime on %s: %s", destination, exc)

    return destination


def remap_output_path(relative_path: str, output_format: str) -> Path:
    """Remap a variant's relative path extension to match output_format losslessly.

    Args:
        relative_path: Original POSIX relative path from manifest.
        output_format: Target format ('png' or 'jpg').

    Returns:
        Relative Path with appropriate extension (.png or .jpg).
    """
    rel = Path(relative_path)
    target_suffix = ".jpg" if output_format == "jpg" else ".png"
    if rel.suffix.lower() == target_suffix:
        return rel
    return rel.with_suffix(target_suffix)


def compare_images(path_a: Path, path_b: Path) -> ImageCompareResult:
    """Compare two image files pixel-for-pixel independent of container compression.

    Args:
        path_a: First image path.
        path_b: Second image path.

    Returns:
        ImageCompareResult reporting file sizes, SHA-256 pixel digests, differing
        pixel count, and maximum per-channel delta.

    Raises:
        FileNotFoundError: If either image path does not exist.
    """
    resolved_a = path_a.resolve()
    resolved_b = path_b.resolve()
    if not resolved_a.exists():
        raise FileNotFoundError(f"Image not found: {path_a}")
    if not resolved_b.exists():
        raise FileNotFoundError(f"Image not found: {path_b}")

    with Image.open(resolved_a) as im_a, Image.open(resolved_b) as im_b:
        mode_a, mode_b = im_a.mode, im_b.mode
        arr_a = np.ascontiguousarray(np.asarray(im_a, dtype=np.uint8))
        arr_b = np.ascontiguousarray(np.asarray(im_b, dtype=np.uint8))

    sha_a = compute_pixel_sha256(arr_a)
    sha_b = compute_pixel_sha256(arr_b)

    if arr_a.shape != arr_b.shape:
        diff_px = int(max(arr_a.shape[0] * arr_a.shape[1], arr_b.shape[0] * arr_b.shape[1]))
        max_delta = 255
        identical = False
    else:
        if arr_a.ndim == 2:
            diff_mask = arr_a != arr_b
        else:
            diff_mask = np.any(arr_a != arr_b, axis=2)
        diff_px = int(diff_mask.sum())
        identical = diff_px == 0 and mode_a == mode_b
        max_delta = (
            int(np.max(np.abs(arr_a.astype(np.int16) - arr_b.astype(np.int16))))
            if diff_px > 0
            else 0
        )

    return ImageCompareResult(
        path_a=resolved_a,
        path_b=resolved_b,
        bytes_a=resolved_a.stat().st_size,
        bytes_b=resolved_b.stat().st_size,
        shape_a=tuple(int(d) for d in arr_a.shape),
        shape_b=tuple(int(d) for d in arr_b.shape),
        mode_a=mode_a,
        mode_b=mode_b,
        sha256_a=sha_a,
        sha256_b=sha_b,
        pixels_identical=identical,
        differing_pixels=diff_px,
        max_channel_delta=max_delta,
    )


def _validate_png_bit_depth(path: Path) -> None:
    """Read PNG IHDR bit depth directly to prevent silent 16-bit truncation."""
    if path.suffix.lower() != ".png":
        return
    with path.open("rb") as handle:
        header = handle.read(26)
    _validate_png_header_bytes(header, path)


def _validate_png_header_bytes(header: bytes, path: Path) -> None:
    if path.suffix.lower() != ".png":
        return
    if len(header) < 26 or header[:8] != _PNG_SIGNATURE or header[12:16] != b"IHDR":
        return
    bit_depth = header[24]
    if bit_depth > 8:
        raise ValueError(
            f"Unsupported {bit_depth}-bit PNG in {path}; PackNG v1 requires <=8-bit depth"
        )


def _resolve_export_mode(im: Image.Image) -> ExportMode:
    if im.mode == "RGBA":
        return "RGBA"
    if im.mode == "RGB":
        return "RGB"
    if im.mode == "LA":
        return "LA"
    if im.mode == "L":
        return "L"
    if im.mode == "P":
        return "RGBA" if "transparency" in im.info else "RGB"
    if im.mode == "1":
        return "L"
    if "A" in im.mode or "transparency" in im.info:
        return "RGBA"
    return "RGB"


def _extract_metadata(im: Image.Image) -> RawMetadata:
    info = im.info
    dpi: tuple[float, float] | None = None
    raw_dpi = info.get("dpi")
    if isinstance(raw_dpi, tuple) and len(raw_dpi) == 2:
        dpi = (float(raw_dpi[0]), float(raw_dpi[1]))

    srgb: int | None = None
    raw_srgb = info.get("srgb")
    if isinstance(raw_srgb, int):
        srgb = raw_srgb

    gamma: float | None = None
    raw_gamma = info.get("gamma")
    if isinstance(raw_gamma, (int, float)):
        gamma = float(raw_gamma)

    text: dict[str, str] = {}
    if isinstance(im, PngImagePlugin.PngImageFile):
        for key, value in im.text.items():
            if isinstance(key, str) and isinstance(value, str):
                text[key] = value

    raw_icc = info.get("icc_profile")
    icc_bytes = raw_icc if isinstance(raw_icc, bytes) else None

    raw_exif = info.get("exif")
    exif_bytes = raw_exif if isinstance(raw_exif, bytes) else None

    return RawMetadata(
        dpi=dpi,
        srgb=srgb,
        gamma=gamma,
        text=text,
        icc_bytes=icc_bytes,
        exif_bytes=exif_bytes,
    )
