"""Lossless pixel layer payload codecs (ZSTF, PNG, and JXL) for PackNG."""

from __future__ import annotations

import io
import os
import struct
from dataclasses import dataclass

import numpy as np
from PIL import Image

from packng.models import LayerSpec

try:
    import imagecodecs
except ImportError:
    imagecodecs = None  # type: ignore[assignment]

try:
    from compression import zstd  # type: ignore[import-not-found]
except ImportError:
    from backports import zstd  # type: ignore[no-redef]

ZSTF_MAGIC: bytes = b"ZSTF"
ZSTF_VERSION: int = 1
ZSTF_HEADER_STRUCT = struct.Struct("<4sBBBBII")

FLAG_HAS_MASK: int = 0x01
FLAG_RCT_SUB_GREEN: int = 0x02
FLAG_PRED_MASK: int = 0x0C
PRED_NONE: int = 0x00
PRED_SUB: int = 0x04
PRED_UP: int = 0x08

_MT_THRESHOLD_BYTES: int = 1_048_576
JXL_LARGE_LAYER_AREA: int = 1_000_000
_JXL_FORWARD_FILL_EDGE_RATIO: float = 0.15


@dataclass(frozen=True, slots=True)
class ZstfEncodeOptions:
    """Encoding options for the ZSTF lossless payload codec."""

    level: int = 16
    workers: int = 0
    predictor: int = PRED_SUB
    use_rct: bool = True


def encode_zstf(
    pixels: np.ndarray,
    mask: np.ndarray | None = None,
    options: ZstfEncodeOptions | None = None,
) -> bytes:
    """Encode an 8-bit RGB/RGBA patch and optional 1-bit mask to ZSTF bytes.

    Args:
        pixels: uint8 array of shape (H, W, 3) or (H, W, 4).
        mask: Optional boolean array of shape (H, W) indicating active pixels.
        options: Optional ZstfEncodeOptions controlling Zstd level and predictor.

    Returns:
        Complete ZSTF binary payload (16-byte header + Zstd frame).

    Raises:
        ValueError: If array shapes, dtypes, or predictor flags are invalid.
    """
    cfg = options if options is not None else ZstfEncodeOptions()
    _validate_patch_inputs(pixels, mask)
    if cfg.predictor not in (PRED_NONE, PRED_SUB, PRED_UP):
        raise ValueError(f"Unsupported ZSTF predictor flag: {cfg.predictor:#x}")

    height, width, channels = pixels.shape
    work = (
        _fill_masked_pixels_for_predictor(pixels, mask, cfg.predictor)
        if mask is not None
        else pixels
    )

    pixel_bytes = channels * height * width
    mask_row_bytes = (width + 7) // 8
    mask_bytes = height * mask_row_bytes if mask is not None else 0
    raw_buffer = np.empty(pixel_bytes + mask_bytes, dtype=np.uint8)
    filtered_view = raw_buffer[:pixel_bytes].reshape(channels, height, width)

    planes = _to_planes(work, cfg.use_rct)
    del work
    _apply_predictor_into(planes, cfg.predictor, filtered_view)
    del planes

    flags = cfg.predictor | (FLAG_RCT_SUB_GREEN if cfg.use_rct else 0)
    if mask is not None:
        packed_mask = np.packbits(mask.view(np.uint8), axis=1, bitorder="big")
        raw_buffer[pixel_bytes:] = packed_mask.ravel()
        del packed_mask
        flags |= FLAG_HAS_MASK

    zstd_options = _build_zstd_options(raw_buffer.nbytes, cfg.level, cfg.workers)
    compressed = zstd.compress(memoryview(raw_buffer), options=zstd_options)

    header = ZSTF_HEADER_STRUCT.pack(
        ZSTF_MAGIC, ZSTF_VERSION, channels, 8, flags, width, height
    )
    return header + compressed


@dataclass(frozen=True, slots=True)
class CompactDecodedLayer:
    """Memory-efficient decoded RGBA layer in either sparse or dense representation.

    In sparse mode (`flat_indices is not None`), `flat_indices` stores 1D canvas
    pixel offsets (`y * canvas_width + x`) and `sparse_rgba_u32` stores packed
    RGBA uint32 pixel values (only for active masked pixels).
    In dense mode (`rgba_pixels is not None`), `rgba_pixels` has shape (H, W, 4)
    with optional boolean `mask` of shape (H, W).
    """

    width: int
    height: int
    source_channels: int
    nbytes: int
    rgba_pixels: np.ndarray | None = None
    mask: np.ndarray | None = None
    flat_indices: np.ndarray | None = None
    sparse_rgba_u32: np.ndarray | None = None


def _parse_zstf_header(
    payload: bytes,
) -> tuple[int, int, int, int, bool, bool]:
    if len(payload) < ZSTF_HEADER_STRUCT.size:
        raise ValueError("ZSTF payload is shorter than 16-byte header")

    magic, version, channels, bit_depth, flags, width, height = (
        ZSTF_HEADER_STRUCT.unpack_from(payload, 0)
    )
    if magic != ZSTF_MAGIC:
        raise ValueError(f"Invalid ZSTF magic: {magic!r}")
    if version != ZSTF_VERSION:
        raise ValueError(f"Unsupported ZSTF version: {version}")
    if channels not in (3, 4):
        raise ValueError(f"Unsupported ZSTF channel count: {channels}")
    if bit_depth != 8:
        raise ValueError(f"Unsupported ZSTF bit depth: {bit_depth}")
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid ZSTF dimensions: {width}x{height}")
    if flags & 0xF0:
        raise ValueError(f"Unsupported reserved ZSTF flags: {flags:#x}")

    predictor = flags & FLAG_PRED_MASK
    if predictor not in (PRED_NONE, PRED_SUB, PRED_UP):
        raise ValueError(f"Unsupported ZSTF predictor bits: {predictor:#x}")

    has_mask = bool(flags & FLAG_HAS_MASK)
    use_rct = bool(flags & FLAG_RCT_SUB_GREEN)
    return channels, width, height, predictor, has_mask, use_rct


def _decompress_zstf_raw(
    payload: bytes, channels: int, width: int, height: int, has_mask: bool
) -> tuple[bytes, int, int]:
    try:
        raw = zstd.decompress(payload[ZSTF_HEADER_STRUCT.size :])
    except zstd.ZstdError as exc:
        raise ValueError(f"Corrupt ZSTF compressed stream: {exc}") from exc

    pixel_bytes = channels * height * width
    mask_row_bytes = (width + 7) // 8
    mask_bytes = height * mask_row_bytes if has_mask else 0
    expected_bytes = pixel_bytes + mask_bytes
    if len(raw) != expected_bytes:
        raise ValueError(
            f"ZSTF decoded length mismatch: expected {expected_bytes}, got {len(raw)}"
        )
    return raw, pixel_bytes, mask_row_bytes


def decode_zstf(payload: bytes) -> tuple[np.ndarray, np.ndarray | None]:
    """Decode a ZSTF binary payload back to exact pixels and optional boolean mask.

    Args:
        payload: Complete ZSTF bytes starting with the 16-byte header.

    Returns:
        Tuple of (pixels uint8 array of shape (H, W, C), optional boolean mask (H, W)).

    Raises:
        ValueError: If the header is corrupt, unsupported, or payload length mismatches.
    """
    channels, width, height, predictor, has_mask, use_rct = _parse_zstf_header(payload)
    raw, pixel_bytes, mask_row_bytes = _decompress_zstf_raw(
        payload, channels, width, height, has_mask
    )

    planes = np.frombuffer(raw, dtype=np.uint8, count=pixel_bytes).reshape(
        channels, height, width
    )
    restored_planes = _invert_predictor(planes, predictor)
    pixels = _from_planes(restored_planes, use_rct)

    mask: np.ndarray | None = None
    if has_mask:
        mask_bytes = height * mask_row_bytes
        packed = np.frombuffer(
            raw, dtype=np.uint8, count=mask_bytes, offset=pixel_bytes
        ).reshape(height, mask_row_bytes)
        unpacked = np.unpackbits(packed, axis=1, count=width, bitorder="big")
        mask = unpacked.astype(bool)

    return pixels, mask


def decode_zstf_compact(
    payload: bytes,
    bbox_x: int,
    bbox_y: int,
    canvas_width: int,
    canvas_height: int,
) -> CompactDecodedLayer:
    """Decode a ZSTF layer directly into compact sparse RGBA uint32 or dense RGBA.

    When a masked patch is sparse (active pixels occupy significantly less memory
    as `(flat_indices, rgba_u32)` than a dense RGBA patch + mask), avoids allocating
    the full dense `(H, W, 4)` array altogether.

    Args:
        payload: Complete ZSTF bytes starting with the 16-byte header.
        bbox_x: Layer bounding box X offset on the scene canvas.
        bbox_y: Layer bounding box Y offset on the scene canvas.
        canvas_width: Full scene canvas width in pixels.
        canvas_height: Full scene canvas height in pixels.

    Returns:
        CompactDecodedLayer ready for fast compositing and low-RAM caching.

    Raises:
        ValueError: If the header is corrupt, unsupported, or payload length mismatches.
    """
    channels, width, height, predictor, has_mask, use_rct = _parse_zstf_header(payload)
    raw, pixel_bytes, mask_row_bytes = _decompress_zstf_raw(
        payload, channels, width, height, has_mask
    )

    planes = np.frombuffer(raw, dtype=np.uint8, count=pixel_bytes).reshape(
        channels, height, width
    )

    if has_mask:
        mask_bytes = height * mask_row_bytes
        packed = np.frombuffer(
            raw, dtype=np.uint8, count=mask_bytes, offset=pixel_bytes
        ).reshape(height, mask_row_bytes)
        nz_rows = np.flatnonzero(np.any(packed, axis=1))
        idx_dtype = np.int32 if (canvas_width * canvas_height) < (1 << 31) else np.int64

        if nz_rows.size == 0:
            return CompactDecodedLayer(
                width=width,
                height=height,
                source_channels=channels,
                nbytes=0,
                flat_indices=np.empty(0, dtype=idx_dtype),
                sparse_rgba_u32=np.empty(0, dtype=np.uint32),
            )

        all_rows_active = int(nz_rows.size) == height
        packed_active = packed if all_rows_active else packed[nz_rows]
        mask_sub_u8 = np.unpackbits(packed_active, axis=1, count=width, bitorder="big")
        nz_sub = np.flatnonzero(mask_sub_u8)

        sparse_bytes = int(nz_sub.size * (np.dtype(idx_dtype).itemsize + 4))
        dense_bytes = int(height * width * 5)
        if sparse_bytes < int(dense_bytes * 0.65):
            sub_y, xs = np.divmod(nz_sub, width)
            orig_ys = sub_y if all_rows_active else nz_rows[sub_y]
            flat_idx = (
                (orig_ys.astype(idx_dtype) + bbox_y) * canvas_width
                + (xs.astype(idx_dtype) + bbox_x)
            )
            p_flat = _extract_sparse_predicted_planes(
                planes, predictor, nz_rows, (sub_y, orig_ys, xs), all_rows_active
            )
            vals_u32 = _pack_sparse_planes_rgba_u32(p_flat, channels, use_rct)
            return CompactDecodedLayer(
                width=width,
                height=height,
                source_channels=channels,
                nbytes=int(flat_idx.nbytes + vals_u32.nbytes),
                flat_indices=flat_idx,
                sparse_rgba_u32=vals_u32,
            )

        if all_rows_active:
            mask: np.ndarray | None = mask_sub_u8.astype(bool)
        else:
            mask = np.zeros((height, width), dtype=bool)
            mask[nz_rows] = mask_sub_u8.astype(bool)
    else:
        mask = None

    restored_planes = _invert_predictor(planes, predictor)
    rgba = _from_planes_rgba(restored_planes, use_rct)
    nbytes = int(rgba.nbytes + (mask.nbytes if mask is not None else 0))
    return CompactDecodedLayer(
        width=width,
        height=height,
        source_channels=channels,
        nbytes=nbytes,
        rgba_pixels=rgba,
        mask=mask,
    )


def _extract_sparse_predicted_planes(
    planes: np.ndarray,
    predictor: int,
    nz_rows: np.ndarray,
    coords: tuple[np.ndarray, np.ndarray, np.ndarray],
    all_rows_active: bool,
) -> np.ndarray:
    sub_y, orig_ys, xs = coords
    if predictor == PRED_NONE:
        return planes[:, orig_ys, xs]
    if predictor == PRED_SUB:
        max_x = int(xs.max()) + 1
        sub_planes = (
            planes[:, :, :max_x] if all_rows_active else planes[:, nz_rows, :max_x]
        )
        restored_sub = np.cumsum(sub_planes, axis=2, dtype=np.uint8)
        return restored_sub[:, sub_y, xs]
    max_y = int(orig_ys.max()) + 1
    restored_up = np.cumsum(planes[:, :max_y, :], axis=1, dtype=np.uint8)
    return restored_up[:, orig_ys, xs]


def _pack_sparse_planes_rgba_u32(
    p_flat: np.ndarray, channels: int, use_rct: bool
) -> np.ndarray:
    count = int(p_flat.shape[1])
    vals_rgba = np.empty((count, 4), dtype=np.uint8)
    if use_rct:
        green = p_flat[0]
        vals_rgba[:, 1] = green
        vals_rgba[:, 0] = p_flat[1] + green
        vals_rgba[:, 2] = p_flat[2] + green
        vals_rgba[:, 3] = p_flat[3] if channels == 4 else np.uint8(255)
    else:
        vals_rgba[:, :channels] = p_flat.T
        if channels == 3:
            vals_rgba[:, 3] = 255
    return np.ascontiguousarray(vals_rgba).view(np.uint32).ravel()


def compact_pixels_to_rgba_layer(
    pixels: np.ndarray,
    mask: np.ndarray | None,
    bbox_x: int,
    bbox_y: int,
    canvas_dims: tuple[int, int],
) -> CompactDecodedLayer:
    """Convert dense decoded RGB/RGBA pixels + optional mask to CompactDecodedLayer.

    Args:
        pixels: Decoded uint8 array of shape (H, W, 3) or (H, W, 4).
        mask: Optional boolean mask of shape (H, W).
        bbox_x: Layer bounding box X offset on the scene canvas.
        bbox_y: Layer bounding box Y offset on the scene canvas.
        canvas_dims: Tuple of (canvas_width, canvas_height).

    Returns:
        CompactDecodedLayer in sparse or dense RGBA representation.
    """
    height, width, channels = pixels.shape
    canvas_width, canvas_height = canvas_dims
    if mask is not None:
        nz = np.flatnonzero(mask)
        idx_dtype = np.int32 if (canvas_width * canvas_height) < (1 << 31) else np.int64
        sparse_bytes = int(nz.size * (np.dtype(idx_dtype).itemsize + 4))
        dense_bytes = int(height * width * 5)
        if sparse_bytes < int(dense_bytes * 0.65):
            ys, xs = np.divmod(nz, width)
            flat_idx = (
                (ys.astype(idx_dtype) + bbox_y) * canvas_width
                + (xs.astype(idx_dtype) + bbox_x)
            )
            vals_src = pixels.reshape(-1, channels)[nz]
            vals_rgba = np.empty((nz.size, 4), dtype=np.uint8)
            vals_rgba[:, :channels] = vals_src
            if channels == 3:
                vals_rgba[:, 3] = 255
            vals_u32 = np.ascontiguousarray(vals_rgba).view(np.uint32).ravel()
            return CompactDecodedLayer(
                width=width,
                height=height,
                source_channels=channels,
                nbytes=int(flat_idx.nbytes + vals_u32.nbytes),
                flat_indices=flat_idx,
                sparse_rgba_u32=vals_u32,
            )

    if channels == 4:
        rgba = np.ascontiguousarray(pixels)
    else:
        rgba = np.empty((height, width, 4), dtype=np.uint8)
        rgba[:, :, :3] = pixels
        rgba[:, :, 3] = 255
    nbytes = int(rgba.nbytes + (mask.nbytes if mask is not None else 0))
    return CompactDecodedLayer(
        width=width,
        height=height,
        source_channels=channels,
        nbytes=nbytes,
        rgba_pixels=rgba,
        mask=mask,
    )


def encode_png_layer(
    pixels: np.ndarray,
    mask: np.ndarray | None = None,
    compress_level: int = 6,
) -> tuple[bytes, bytes | None, str]:
    """Encode an 8-bit RGB/RGBA patch into lossless PNG layer payload(s).

    Uses the single-file 'alpha_key' fast path whenever channels == 4 and every
    masked pixel has alpha == 255; otherwise emits 'masked_copy' with a 1-bit PNG mask.

    Args:
        pixels: uint8 array of shape (H, W, 3) or (H, W, 4).
        mask: Optional boolean array of shape (H, W).
        compress_level: zlib PNG compression level (0-9).

    Returns:
        Tuple of (image_png_bytes, optional_mask_png_bytes, layer_mode_str).
    """
    _validate_patch_inputs(pixels, mask)
    channels = pixels.shape[2]
    mode_name = "RGBA" if channels == 4 else "RGB"

    if mask is None:
        return _encode_pil_png(pixels, mode_name, compress_level), None, "opaque"

    work = np.where(mask[:, :, np.newaxis], pixels, np.uint8(0))
    if channels == 4 and bool(np.all(pixels[:, :, 3][mask] == 255)):
        return _encode_pil_png(work, "RGBA", compress_level), None, "alpha_key"

    img_bytes = _encode_pil_png(work, mode_name, compress_level)
    mask_img = Image.fromarray((mask.astype(np.uint8) * 255), mode="L").convert("1")
    mask_buf = io.BytesIO()
    mask_img.save(mask_buf, format="PNG", compress_level=compress_level)
    return img_bytes, mask_buf.getvalue(), "masked_copy"


def decode_png_layer(
    payload: bytes,
    mask_payload: bytes | None,
    mode: str,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Decode PNG layer payload(s) into exact pixels and optional boolean mask.

    Args:
        payload: PNG image bytes.
        mask_payload: Optional 1-bit PNG mask bytes (required when mode == 'masked_copy').
        mode: Layer mode ('opaque', 'alpha_key', or 'masked_copy').

    Returns:
        Tuple of (pixels uint8 array of shape (H, W, C), optional boolean mask (H, W)).

    Raises:
        ValueError: If mode is unknown or required mask_payload is missing.
    """
    with Image.open(io.BytesIO(payload)) as im:
        target = "RGBA" if im.mode in ("RGBA", "LA") else "RGB"
        pixels = np.ascontiguousarray(np.asarray(im.convert(target), dtype=np.uint8))

    if mode == "opaque":
        return pixels, None
    if mode == "alpha_key":
        if pixels.shape[2] != 4:
            raise ValueError("alpha_key PNG layer must have 4 channels (RGBA)")
        return pixels, pixels[:, :, 3] != 0
    if mode == "masked_copy":
        if mask_payload is None:
            raise ValueError("masked_copy PNG layer requires mask_payload")
        with Image.open(io.BytesIO(mask_payload)) as mask_im:
            mask_arr = np.asarray(mask_im.convert("L"), dtype=np.uint8)
        if mask_arr.shape != pixels.shape[:2]:
            raise ValueError(
                f"PNG mask shape {mask_arr.shape} mismatches pixels {pixels.shape[:2]}"
            )
        return pixels, mask_arr != 0

    raise ValueError(f"Unsupported PNG layer mode: {mode!r}")


def resolved_jxl_effort(level: int) -> int:
    """Resolve a PackConfig compression_level into a valid JPEG XL effort (1-9).

    Values above 9 (such as the Zstd default 16) map to libjxl's standard default
    effort 7 to avoid inadvertently triggering slow effort-9 encoding.

    Args:
        level: Requested compression level from PackConfig.

    Returns:
        Integer effort in [1, 9].
    """
    if level > 9:
        return 7
    return max(1, level)


def _require_imagecodecs() -> object:
    if imagecodecs is None:
        raise RuntimeError(
            "The 'jxl-lossless' codec requires the 'imagecodecs' package. "
            "Install it with: pip install imagecodecs"
        )
    return imagecodecs


def encode_jxl_layer(
    pixels: np.ndarray,
    mask: np.ndarray | None = None,
    effort: int = 7,
    numthreads: int = 1,
) -> tuple[bytes, bytes | None, str]:
    """Encode an 8-bit RGB/RGBA patch into lossless JPEG XL layer payload(s).

    Uses single-file 'alpha_key' mode whenever channels == 4 and every active pixel
    has alpha == 255; otherwise uses 'masked_copy' with a compact 1-bit JXL mask.

    Args:
        pixels: uint8 array of shape (H, W, 3) or (H, W, 4).
        mask: Optional boolean array of shape (H, W).
        effort: JPEG XL encoder effort in [1, 9] (default: 7).
        numthreads: libjxl thread count (1 for outer thread pool, 0 for auto).

    Returns:
        Tuple of (image_jxl_bytes, optional_mask_jxl_bytes, layer_mode_str).

    Raises:
        RuntimeError: If imagecodecs is not installed.
        ValueError: If input pixel/mask shapes or dtypes are invalid.
    """
    _require_imagecodecs()
    _validate_patch_inputs(pixels, mask)
    eff = max(1, min(9, effort))
    channels = pixels.shape[2]

    if mask is None:
        payload = imagecodecs.jpegxl_encode(
            pixels,
            lossless=True,
            effort=eff,
            numthreads=numthreads,
            usecontainer=False,
        )
        return bytes(payload), None, "opaque"

    is_alpha_key = channels == 4 and bool(np.all(pixels[:, :, 3][mask] == 255))
    work = _prepare_jxl_masked_pixels(pixels, mask, is_alpha_key)
    if is_alpha_key:
        payload = imagecodecs.jpegxl_encode(
            work,
            lossless=True,
            effort=eff,
            numthreads=numthreads,
            usecontainer=False,
        )
        return bytes(payload), None, "alpha_key"

    img_bytes = imagecodecs.jpegxl_encode(
        work,
        lossless=True,
        effort=eff,
        numthreads=numthreads,
        usecontainer=False,
    )
    mask_bytes = imagecodecs.jpegxl_encode(
        mask.view(np.uint8),
        lossless=True,
        effort=eff,
        bitspersample=1,
        numthreads=numthreads,
        usecontainer=False,
    )
    return bytes(img_bytes), bytes(mask_bytes), "masked_copy"


def decode_jxl_layer(
    payload: bytes,
    mask_payload: bytes | None,
    mode: str,
    numthreads: int = 1,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Decode lossless JPEG XL layer payload(s) into exact pixels and optional mask.

    Args:
        payload: JPEG XL codestream bytes.
        mask_payload: Optional 1-bit JPEG XL mask bytes (required for 'masked_copy').
        mode: Layer mode ('opaque', 'alpha_key', or 'masked_copy').
        numthreads: libjxl decoder thread count (1 for worker pool, 0 for auto).

    Returns:
        Tuple of (pixels uint8 array of shape (H, W, C), optional boolean mask (H, W)).

    Raises:
        RuntimeError: If imagecodecs is not installed.
        ValueError: If mode is unsupported, payload is corrupt, or mask mismatches.
    """
    _require_imagecodecs()
    decoded = imagecodecs.jpegxl_decode(payload, numthreads=numthreads)
    pixels = np.ascontiguousarray(decoded, dtype=np.uint8)
    if pixels.ndim != 3 or pixels.shape[2] not in (3, 4):
        raise ValueError(
            f"Unexpected JXL layer decoded shape: {pixels.shape}"
        )

    if mode == "opaque":
        return pixels, None
    if mode == "alpha_key":
        if pixels.shape[2] != 4:
            raise ValueError("alpha_key JXL layer must have 4 channels (RGBA)")
        return pixels, pixels[:, :, 3] != 0
    if mode == "masked_copy":
        if mask_payload is None:
            raise ValueError("masked_copy JXL layer requires mask_payload")
        mask_arr = imagecodecs.jpegxl_decode(mask_payload, numthreads=numthreads)
        if mask_arr.ndim == 3 and mask_arr.shape[2] == 1:
            mask_arr = mask_arr[:, :, 0]
        if mask_arr.shape != pixels.shape[:2]:
            raise ValueError(
                f"JXL mask shape {mask_arr.shape} mismatches pixels {pixels.shape[:2]}"
            )
        return pixels, mask_arr != 0

    raise ValueError(f"Unsupported JXL layer mode: {mode!r}")


def encode_jxl_jpeg(raw_jpeg: bytes, numthreads: int = 1) -> bytes:
    """Losslessly transcode raw JPEG file bytes into a JPEG XL container.

    Preserves the exact JPEG bitstream (reconstructible byte-for-byte via
    ``decode_jxl_jpeg_bytes``) while typically shrinking file size by 15-25%.

    Args:
        raw_jpeg: Complete original JPEG file bytes.
        numthreads: libjxl thread count (1 for outer thread pool, 0 for auto).

    Returns:
        JPEG XL container bytes containing the lossless JPEG reconstruction box.

    Raises:
        RuntimeError: If imagecodecs is unavailable or rejects the JPEG bitstream.
    """
    _require_imagecodecs()
    return bytes(
        imagecodecs.jpegxl_encode_jpeg(
            raw_jpeg,
            usecontainer=True,
            numthreads=numthreads,
        )
    )


def try_encode_jxl_jpeg(raw_jpeg: bytes, numthreads: int = 1) -> bytes | None:
    """Attempt lossless JPEG-to-JXL transcoding, returning None if unsupported.

    Args:
        raw_jpeg: Complete original JPEG file bytes.
        numthreads: libjxl thread count (1 for outer thread pool, 0 for auto).

    Returns:
        Transcoded JPEG XL bytes if smaller than or equal to ``raw_jpeg``,
        otherwise None so callers can fall back cleanly to pixel-level encoding.
    """
    if imagecodecs is None or not hasattr(imagecodecs, "jpegxl_encode_jpeg"):
        return None
    try:
        jxl_bytes = bytes(
            imagecodecs.jpegxl_encode_jpeg(
                raw_jpeg,
                usecontainer=True,
                numthreads=numthreads,
            )
        )
    except (RuntimeError, ValueError):
        return None
    return jxl_bytes if len(jxl_bytes) <= len(raw_jpeg) else None


def decode_jxl_jpeg_bytes(payload: bytes, numthreads: int = 1) -> bytes:
    """Reconstruct exact original JPEG file bytes from a ``jxl-jpeg`` payload.

    Args:
        payload: JPEG XL container bytes produced by ``encode_jxl_jpeg``.
        numthreads: libjxl thread count (1 for worker pool, 0 for auto).

    Returns:
        Bit-identical original JPEG file bytes.
    """
    _require_imagecodecs()
    return bytes(imagecodecs.jpegxl_decode_jpeg(payload, numthreads=numthreads))


def decode_jxl_jpeg_layer(
    payload: bytes,
    mode: str,
    numthreads: int = 1,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Decode a ``jxl-jpeg`` opaque layer to exact canonical 8-bit RGB pixels.

    Reconstructs the original JPEG bytes first and decodes through Pillow so the
    resulting RGB array matches ``load_image()`` bit-for-bit for SHA-256 verification.

    Args:
        payload: JPEG XL container bytes produced by ``encode_jxl_jpeg``.
        mode: Layer mode (must be ``"opaque"``).
        numthreads: libjxl thread count (1 for worker pool, 0 for auto).

    Returns:
        Tuple of (RGB uint8 array of shape (H, W, 3), None).

    Raises:
        ValueError: If mode is not ``"opaque"``.
    """
    if mode != "opaque":
        raise ValueError(f"jxl-jpeg layers only support opaque mode, got {mode!r}")
    raw_jpeg = decode_jxl_jpeg_bytes(payload, numthreads=numthreads)
    with Image.open(io.BytesIO(raw_jpeg)) as im:
        pixels = np.ascontiguousarray(np.asarray(im.convert("RGB"), dtype=np.uint8))
    return pixels, None


def expand_base_to_rgba(pixels: np.ndarray) -> np.ndarray:
    """Convert an RGB or RGBA base canvas to a contiguous (H, W, 4) RGBA uint8 array.

    Args:
        pixels: Decoded uint8 base canvas of shape (H, W, 3) or (H, W, 4).

    Returns:
        Contiguous uint8 array of shape (H, W, 4).
    """
    if pixels.shape[2] == 4:
        return np.ascontiguousarray(pixels)
    height, width = pixels.shape[:2]
    rgba = np.empty((height, width, 4), dtype=np.uint8)
    rgba[:, :, :3] = pixels
    rgba[:, :, 3] = 255
    return rgba


def decode_layer_pixels(
    layer: LayerSpec,
    payload: bytes,
    mask_bytes: bytes | None = None,
    jxl_threads: int = 0,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Decode any supported PackNG layer payload to dense pixels and optional mask.

    Args:
        layer: LayerSpec describing codec, mode, and expected bounding box.
        payload: Primary compressed layer payload bytes.
        mask_bytes: Optional separate mask payload bytes (for PNG/JXL masked_copy).
        jxl_threads: Thread count passed to libjxl when codec is 'jxl-lossless'.

    Returns:
        Tuple of (pixels uint8 array (H, W, C), optional boolean mask (H, W)).

    Raises:
        ValueError: If the codec is unsupported or decoded shape mismatches bbox.
    """
    if layer.codec == "zstd-filtered":
        pixels, mask = decode_zstf(payload)
    elif layer.codec == "png":
        pixels, mask = decode_png_layer(payload, mask_bytes, layer.mode)
    elif layer.codec == "jxl-lossless":
        pixels, mask = decode_jxl_layer(
            payload, mask_bytes, layer.mode, numthreads=jxl_threads
        )
    elif layer.codec == "jxl-jpeg":
        pixels, mask = decode_jxl_jpeg_layer(
            payload, layer.mode, numthreads=jxl_threads
        )
    else:
        raise ValueError(f"Unsupported layer codec: {layer.codec!r}")

    expected_shape = (layer.bbox.height, layer.bbox.width)
    if pixels.shape[:2] != expected_shape:
        raise ValueError(
            f"Layer {layer.layer_id} decoded shape {pixels.shape[:2]} "
            f"mismatches bbox {expected_shape}"
        )
    return pixels, mask


def decode_layer_compact(
    layer: LayerSpec,
    payload: bytes,
    mask_bytes: bytes | None,
    canvas_dims: tuple[int, int],
    jxl_threads: int = 1,
) -> CompactDecodedLayer:
    """Decode any supported PackNG layer payload into a CompactDecodedLayer.

    Args:
        layer: LayerSpec describing codec, mode, and expected bounding box.
        payload: Primary compressed layer payload bytes.
        mask_bytes: Optional separate mask payload bytes.
        canvas_dims: Full scene canvas dimensions as (width, height).
        jxl_threads: Thread count passed to libjxl when codec is 'jxl-lossless'.

    Returns:
        Validated CompactDecodedLayer ready for fast compositing or verification.

    Raises:
        ValueError: If the codec is unsupported or decoded shape mismatches bbox.
    """
    canvas_w, canvas_h = canvas_dims
    if layer.codec == "zstd-filtered":
        compact = decode_zstf_compact(
            payload, layer.bbox.x, layer.bbox.y, canvas_w, canvas_h
        )
    elif layer.codec == "png":
        pix, msk = decode_png_layer(payload, mask_bytes, layer.mode)
        compact = compact_pixels_to_rgba_layer(
            pix, msk, layer.bbox.x, layer.bbox.y, canvas_dims
        )
    elif layer.codec == "jxl-lossless":
        pix, msk = decode_jxl_layer(
            payload, mask_bytes, layer.mode, numthreads=jxl_threads
        )
        compact = compact_pixels_to_rgba_layer(
            pix, msk, layer.bbox.x, layer.bbox.y, canvas_dims
        )
    elif layer.codec == "jxl-jpeg":
        pix, msk = decode_jxl_jpeg_layer(
            payload, layer.mode, numthreads=jxl_threads
        )
        compact = compact_pixels_to_rgba_layer(
            pix, msk, layer.bbox.x, layer.bbox.y, canvas_dims
        )
    else:
        raise ValueError(f"Unsupported layer codec: {layer.codec!r}")

    expected_shape = (layer.bbox.height, layer.bbox.width)
    if (compact.height, compact.width) != expected_shape:
        raise ValueError(
            f"Layer {layer.layer_id} decoded shape "
            f"{(compact.height, compact.width)} mismatches bbox {expected_shape}"
        )
    return compact


def _validate_patch_inputs(pixels: np.ndarray, mask: np.ndarray | None) -> None:
    if pixels.dtype != np.uint8:
        raise ValueError(f"Expected uint8 pixels, got {pixels.dtype}")
    if pixels.ndim != 3 or pixels.shape[2] not in (3, 4):
        raise ValueError(f"Expected (H, W, 3|4) pixels, got shape {pixels.shape}")
    if pixels.shape[0] <= 0 or pixels.shape[1] <= 0:
        raise ValueError(f"Patch dimensions must be positive, got {pixels.shape}")
    if mask is not None:
        if mask.dtype != np.bool_ or mask.shape != pixels.shape[:2]:
            raise ValueError(
                f"Mask must be bool array of shape {pixels.shape[:2]}, "
                f"got {mask.dtype} {mask.shape}"
            )


def _prepare_jxl_masked_pixels(
    pixels: np.ndarray, mask: np.ndarray, is_alpha_key: bool
) -> np.ndarray:
    """Prepare masked pixels for JXL Modular, gating horizontal forward-fill on fragmentation.

    Clean solid masks compress better with zero-filled voids (no horizontal streaks
    fighting JXL's 2D predictor), while fragmented masks (high perimeter-to-area ratio)
    benefit strongly from horizontal forward-fill yielding zero West-predictor residuals.
    """
    active = int(np.count_nonzero(mask))
    if active == mask.size:
        return pixels
    if active > 0:
        h_edges = int(np.count_nonzero(mask[:, 1:] != mask[:, :-1]))
        v_edges = int(np.count_nonzero(mask[1:, :] != mask[:-1, :]))
        if (h_edges + v_edges) >= active * _JXL_FORWARD_FILL_EDGE_RATIO:
            work = _fill_masked_pixels_for_predictor(pixels, mask, PRED_SUB)
            if is_alpha_key:
                work[~mask, 3] = 0
            return work
    return np.where(mask[:, :, np.newaxis], pixels, np.uint8(0))


def _fill_masked_pixels_for_predictor(
    pixels: np.ndarray, mask: np.ndarray, predictor: int
) -> np.ndarray:
    """Fill inactive mask pixels along the predictor axis to avoid zero-boundary spikes.

    For PRED_SUB (horizontal), carries the nearest preceding active pixel forward
    across each row; for PRED_UP (vertical), carries down each column. Inactive
    positions emit zero deltas while active pixels following a gap predict from
    the last real pixel instead of zero.
    """
    if bool(mask.all()):
        return pixels
    if predictor == PRED_NONE:
        return np.where(mask[:, :, np.newaxis], pixels, np.uint8(0))

    height, width = mask.shape
    if predictor == PRED_SUB:
        idx_dtype = np.uint16 if width < 65_535 else np.int32
        col_1based = np.arange(1, width + 1, dtype=idx_dtype)
        idx = np.where(mask, col_1based, idx_dtype(0))
        np.maximum.accumulate(idx, axis=1, out=idx)
        has_prev = idx > 0
        np.subtract(idx, 1, out=idx, where=has_prev)
        work = pixels[np.arange(height, dtype=np.intp)[:, None], idx]
        work[~has_prev] = 0
        return work

    idx_dtype = np.uint16 if height < 65_535 else np.int32
    row_1based = np.arange(1, height + 1, dtype=idx_dtype)[:, None]
    idx = np.where(mask, row_1based, idx_dtype(0))
    np.maximum.accumulate(idx, axis=0, out=idx)
    has_prev = idx > 0
    np.subtract(idx, 1, out=idx, where=has_prev)
    work = pixels[idx, np.arange(width, dtype=np.intp)]
    work[~has_prev] = 0
    return work


def _to_planes(pixels: np.ndarray, use_rct: bool) -> np.ndarray:
    height, width, channels = pixels.shape
    planes = np.empty((channels, height, width), dtype=np.uint8)
    if use_rct:
        green = pixels[:, :, 1]
        planes[0] = green
        planes[1] = pixels[:, :, 0] - green
        planes[2] = pixels[:, :, 2] - green
        if channels == 4:
            planes[3] = pixels[:, :, 3]
    else:
        for ch in range(channels):
            planes[ch] = pixels[:, :, ch]
    return planes


def _from_planes(planes: np.ndarray, use_rct: bool) -> np.ndarray:
    channels, height, width = planes.shape
    pixels = np.empty((height, width, channels), dtype=np.uint8)
    if use_rct:
        green = planes[0]
        pixels[:, :, 1] = green
        pixels[:, :, 0] = planes[1] + green
        pixels[:, :, 2] = planes[2] + green
        if channels == 4:
            pixels[:, :, 3] = planes[3]
    else:
        for ch in range(channels):
            pixels[:, :, ch] = planes[ch]
    return pixels


def _from_planes_rgba(planes: np.ndarray, use_rct: bool) -> np.ndarray:
    channels, height, width = planes.shape
    pixels = np.empty((height, width, 4), dtype=np.uint8)
    if use_rct:
        green = planes[0]
        pixels[:, :, 1] = green
        pixels[:, :, 0] = planes[1] + green
        pixels[:, :, 2] = planes[2] + green
        pixels[:, :, 3] = planes[3] if channels == 4 else np.uint8(255)
    else:
        for ch in range(channels):
            pixels[:, :, ch] = planes[ch]
        if channels == 3:
            pixels[:, :, 3] = 255
    return pixels


def _apply_predictor_into(
    planes: np.ndarray, predictor: int, out: np.ndarray
) -> None:
    if predictor == PRED_NONE:
        np.copyto(out, planes)
        return
    if predictor == PRED_SUB:
        out[:, :, 0] = planes[:, :, 0]
        if planes.shape[2] > 1:
            np.subtract(planes[:, :, 1:], planes[:, :, :-1], out=out[:, :, 1:])
        return
    out[:, 0, :] = planes[:, 0, :]
    if planes.shape[1] > 1:
        np.subtract(planes[:, 1:, :], planes[:, :-1, :], out=out[:, 1:, :])


def _invert_predictor(planes: np.ndarray, predictor: int) -> np.ndarray:
    if predictor == PRED_NONE:
        return planes
    if predictor == PRED_SUB:
        return np.cumsum(planes, axis=2, dtype=np.uint8)
    return np.cumsum(planes, axis=1, dtype=np.uint8)


def _build_zstd_options(
    raw_len: int, level: int, workers: int
) -> dict[zstd.CompressionParameter, int]:
    opts: dict[zstd.CompressionParameter, int] = {
        zstd.CompressionParameter.compression_level: level,
        zstd.CompressionParameter.checksum_flag: 1,
    }
    if raw_len >= _MT_THRESHOLD_BYTES:
        nb_workers = workers if workers > 0 else min(8, os.cpu_count() or 1)
        if nb_workers > 1:
            opts[zstd.CompressionParameter.nb_workers] = nb_workers
    return opts


def _encode_pil_png(pixels: np.ndarray, mode: str, compress_level: int) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(pixels, mode=mode).save(
        buf, format="PNG", compress_level=compress_level
    )
    return buf.getvalue()
