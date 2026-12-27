"""PackNG .packng archive reader, writer, verifier, batch packer, and ORA exporter."""

from __future__ import annotations

import io
import logging
import os
import re
import shutil
import threading
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict, deque
from collections.abc import Callable
from concurrent.futures import (
    FIRST_COMPLETED,
    Future,
    ThreadPoolExecutor,
    as_completed,
    wait,
)
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, BinaryIO

import cv2
import numpy as np
from PIL import Image, ImageDraw

from packng import __version__
from packng.codecs import (
    JXL_LARGE_LAYER_AREA,
    CompactDecodedLayer,
    ZstfEncodeOptions,
    decode_layer_compact,
    decode_layer_pixels,
    encode_jxl_layer,
    encode_png_layer,
    encode_zstf,
    expand_base_to_rgba,
    resolved_jxl_effort,
    try_encode_jxl_jpeg,
)

if TYPE_CHECKING:
    from packng.analyzer import (
        FactorizedScene,
        RawLayerPatch,
        ScannedVariantInfo,
        SceneInput,
        SceneScanResult,
    )

from packng.io_image import (
    SUPPORTED_EXTENSIONS,
    DiscoveredImage,
    compute_pixel_sha256,
    convert_canvas_to_export_mode,
    deduplicate_metadata,
    discover_images,
    natural_sort_key,
    remap_output_path,
    save_variant_image,
)
from packng.models import (
    FORMAT_MAGIC,
    FORMAT_VERSION,
    ArchiveManifest,
    BatchItemResult,
    BBox,
    CanvasSpec,
    ControlGroup,
    CuratedDuplicate,
    LayerSpec,
    PackConfig,
    PackProgress,
    PackStats,
    ProgressMonitor,
    SceneSpec,
    UnpackConfig,
    VariantSpec,
    infer_default_variant_index,
)
from packng.platform_assoc import notify_file_updated

logger = logging.getLogger(__name__)

_STREAM_ZIP_SCENE_WINDOW: int = 5
_THUMBNAIL_MAX_SIZE: int = 384
_JXL_JPEG_RAW_BLOAT_RATIO: int = 8
_PNG_MAGIC: bytes = b"\x89PNG\r\n\x1a\n"
_JPEG_MAGIC: bytes = b"\xff\xd8\xff"
_LEGACY_THUMBNAIL_ENTRIES: tuple[str, ...] = ("thumbnail.jpg", "thumbnail.png")
_ZIP_COPY_CHUNK_BYTES: int = 4 * 1024 * 1024
_INVALID_FILENAME_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
_WHITESPACE_RE = re.compile(r"\s+")
_TRAILING_SEPS_RE = re.compile(r"[\s._\-\(\[]+$")
_LEADING_SEPS_RE = re.compile(r"^[\s._\-]+")
_VARIANT_MARKER_RE = re.compile(
    r"[\s._-]+(?:p|v|ver|var|no|part|page|pg|img|pic|frame)$",
    re.IGNORECASE,
)
_DIGIT_TOKEN_PREFIX_RE = re.compile(r"^\d+(?:$|[\s._\-\(\[])")
_GENERIC_NAME_RE = re.compile(
    r"^(?:img|image|images|pic|pics|picture|photo|page|pages|pg|p|v|ver|"
    r"version|var|variant|variants|part|frame|shot|scan|file|untitled|"
    r"new|final|edit|copy|alt|base|default|dsc|pxl|screenshot)"
    r"(?:[\s._-]*\d+)*$",
    re.IGNORECASE,
)
_WINDOWS_RESERVED_STEMS: frozenset[str] = frozenset(
    {
        "con",
        "prn",
        "aux",
        "nul",
        *(f"com{i}" for i in range(1, 10)),
        *(f"lpt{i}" for i in range(1, 10)),
    }
)


@dataclass(frozen=True, slots=True)
class _EncodedLayerResult:
    spec: LayerSpec
    payload: bytes
    mask_payload: bytes | None


@dataclass(frozen=True, slots=True)
class _EncodedSceneBundle:
    scene_id: str
    label: str
    canvas: CanvasSpec
    encoded_base: _EncodedLayerResult
    encoded_deltas: tuple[_EncodedLayerResult, ...]
    variants: tuple[ScannedVariantInfo, ...]
    variant_layer_ids: tuple[tuple[str, ...], ...]
    controls: tuple[ControlGroup, ...]
    thumb_bytes: bytes | None


class _StreamingArchiveWriter:
    """Sliding-window ZIP writer keeping at most ``window_size`` encoded scenes in RAM.

    Scenes 1..window_size remain buffered in memory. When scene ``window_size + 1``
    arrives, the oldest buffered scene is flushed to the on-disk ZIP archive and
    released from memory, keeping peak payload RAM bounded on large multi-scene sets.
    """

    def __init__(
        self,
        tmp_path: Path,
        scene_count: int,
        window_size: int = _STREAM_ZIP_SCENE_WINDOW,
    ) -> None:
        if window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {window_size}")
        self._tmp_path = tmp_path
        self._window_size = window_size
        self._raw_fh: BinaryIO | None = None
        self._zf: zipfile.ZipFile | None = None
        self._preamble_written: bool = False
        self._buffer: deque[tuple[int, list[tuple[str, bytes]]]] = deque()
        self._blob_store: dict[str, bytes] = {}
        self._scene_specs: list[SceneSpec | None] = [None] * scene_count
        self._thumb_bytes: bytes | None = None
        self._flushed_scene_indices: list[int] = []

    def __enter__(self) -> _StreamingArchiveWriter:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    @property
    def buffered_scene_indices(self) -> tuple[int, ...]:
        """Return scene indices currently buffered in memory in FIFO order."""
        return tuple(idx for idx, _ in self._buffer)

    @property
    def flushed_scene_indices(self) -> tuple[int, ...]:
        """Return scene indices already flushed to disk before finalization."""
        return tuple(self._flushed_scene_indices)

    @property
    def is_disk_open(self) -> bool:
        """Return True once the underlying temporary ZIP handle has been opened."""
        return self._zf is not None

    def add_scene(self, scene_idx: int, bundle: _EncodedSceneBundle) -> None:
        """Register an encoded scene and flush the oldest scene if window is exceeded."""
        if scene_idx == 0 and bundle.thumb_bytes is not None:
            self._thumb_bytes = bundle.thumb_bytes

        payloads: list[tuple[str, bytes]] = [
            (bundle.encoded_base.spec.path, bundle.encoded_base.payload)
        ]
        for item in bundle.encoded_deltas:
            payloads.append((item.spec.path, item.payload))
            if item.spec.mask_path is not None and item.mask_payload is not None:
                payloads.append((item.spec.mask_path, item.mask_payload))

        variants: list[VariantSpec] = []
        for v_info, l_ids in zip(bundle.variants, bundle.variant_layer_ids):
            meta_ref = deduplicate_metadata(v_info.raw_metadata, self._blob_store)
            variants.append(
                VariantSpec(
                    variant_id=v_info.variant_id,
                    relative_path=v_info.relative_path,
                    source_format=v_info.source_format,
                    export_mode=v_info.export_mode,
                    mtime_ns=v_info.mtime_ns,
                    pixel_sha256=v_info.pixel_sha256,
                    layer_ids=l_ids,
                    metadata=meta_ref,
                    source_bytes=v_info.file_size,
                )
            )

        self._scene_specs[scene_idx] = SceneSpec(
            scene_id=bundle.scene_id,
            label=bundle.label,
            canvas=bundle.canvas,
            base_layer=bundle.encoded_base.spec,
            layers=tuple(item.spec for item in bundle.encoded_deltas),
            variants=tuple(variants),
            controls=bundle.controls,
        )
        self._buffer.append((scene_idx, payloads))
        if len(self._buffer) > self._window_size:
            self._flush_oldest()

    def finalize(self) -> ArchiveManifest:
        """Drain remaining buffered scenes, write metadata and manifest, and close."""
        ordered_specs: list[SceneSpec] = []
        for spec in self._scene_specs:
            if spec is None:
                raise RuntimeError("Cannot finalize archive with missing scene specs")
            ordered_specs.append(spec)

        metadata_blobs_map = {
            sha_hex: f"meta/{sha_hex}.bin" for sha_hex in sorted(self._blob_store)
        }
        manifest = ArchiveManifest(
            format_version=FORMAT_VERSION,
            created_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            generator=f"packng/{__version__}",
            scenes=tuple(ordered_specs),
            metadata_blobs=metadata_blobs_map,
        )

        if self._zf is None:
            zf = self._ensure_zip_open()
            zf.writestr("manifest.json", manifest.to_json_bytes())
            self._write_aux_entries(zf, metadata_blobs_map)
            self._drain_buffer(zf)
        else:
            zf = self._zf
            self._drain_buffer(zf)
            self._write_aux_entries(zf, metadata_blobs_map)
            zf.writestr("manifest.json", manifest.to_json_bytes())

        self.close()
        if self._thumb_bytes is not None and not self._preamble_written:
            rewrite_tmp = self._tmp_path.with_suffix(
                self._tmp_path.suffix + ".preamble.tmp"
            )
            _rewrite_archive_zip(
                self._tmp_path,
                rewrite_tmp,
                preamble=self._thumb_bytes,
            )
            self._preamble_written = True
        return manifest

    def close(self) -> None:
        """Close the open ZIP handle if active and drop buffered references."""
        try:
            if self._zf is not None:
                self._zf.close()
                self._zf = None
        finally:
            if self._raw_fh is not None:
                self._raw_fh.close()
                self._raw_fh = None
        self._buffer.clear()

    def _write_aux_entries(
        self, zf: zipfile.ZipFile, metadata_blobs_map: dict[str, str]
    ) -> None:
        for sha_hex, zip_rel in metadata_blobs_map.items():
            zf.writestr(zip_rel, self._blob_store[sha_hex])

    def _drain_buffer(self, zf: zipfile.ZipFile) -> None:
        while self._buffer:
            _, payloads = self._buffer.popleft()
            for entry_path, data in payloads:
                zf.writestr(entry_path, data)

    def _ensure_zip_open(self) -> zipfile.ZipFile:
        if self._zf is None:
            self._tmp_path.parent.mkdir(parents=True, exist_ok=True)
            raw_fh = self._tmp_path.open("wb")
            try:
                if self._thumb_bytes is not None:
                    raw_fh.write(self._thumb_bytes)
                    self._preamble_written = True
                self._zf = zipfile.ZipFile(
                    raw_fh,
                    mode="w",
                    compression=zipfile.ZIP_STORED,
                    allowZip64=True,
                )
                self._raw_fh = raw_fh
                self._zf.writestr("PACKNG_FORMAT", FORMAT_MAGIC)
            except Exception:
                raw_fh.close()
                raise
        return self._zf

    def _flush_oldest(self) -> None:
        zf = self._ensure_zip_open()
        oldest_idx, payloads = self._buffer.popleft()
        for entry_path, data in payloads:
            zf.writestr(entry_path, data)
        self._flushed_scene_indices.append(oldest_idx)


class PackngArchive:
    """Random-access reader and verifier for .packng archives."""

    def __init__(self, archive_path: Path) -> None:
        """Open and validate a .packng archive.

        Args:
            archive_path: Path to the .packng file.

        Raises:
            FileNotFoundError: If the archive file does not exist.
            ValueError: If the file is not a valid PackNG v1 archive.
        """
        self.path = archive_path.resolve()
        if not self.path.exists():
            raise FileNotFoundError(f"Archive not found: {archive_path}")
        self._zip = zipfile.ZipFile(self.path, mode="r")
        self._zip_lock = threading.Lock()
        self._closed = False
        try:
            self.manifest = self._read_and_validate_manifest()
        except Exception:
            self._zip.close()
            self._closed = True
            raise
        self._blob_cache: dict[str, bytes] | None = None

    def __enter__(self) -> PackngArchive:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying ZIP file handle."""
        with self._zip_lock:
            if not self._closed:
                self._zip.close()
                self._closed = True

    def read_thumbnail(self) -> bytes | None:
        """Return preview thumbnail bytes from the file preamble or legacy ZIP entry."""
        with self._zip_lock:
            if self._closed:
                return None
            preamble = _read_zip_preamble(self.path, self._zip)
            if preamble is not None:
                return preamble
            for legacy_name in _LEGACY_THUMBNAIL_ENTRIES:
                try:
                    return self._zip.read(legacy_name)
                except KeyError:
                    continue
            return None

    def load_metadata_blobs(self) -> dict[str, bytes]:
        """Load and cache all deduplicated binary metadata blobs from meta/."""
        if self._blob_cache is None:
            with self._zip_lock:
                if self._blob_cache is None:
                    blobs: dict[str, bytes] = {}
                    for sha_hex, zip_path in self.manifest.metadata_blobs.items():
                        blobs[sha_hex] = self._zip.read(zip_path)
                    self._blob_cache = blobs
        return self._blob_cache

    def read_layer_payloads(self, layer: LayerSpec) -> tuple[bytes, bytes | None]:
        """Read raw compressed payload bytes for a layer without decoding.

        Thread-safe via internal ZIP lock.

        Args:
            layer: LayerSpec inside this archive.

        Returns:
            Tuple of (primary_payload_bytes, optional_mask_payload_bytes).
        """
        with self._zip_lock:
            if self._closed:
                raise ValueError(f"Archive {self.path} is closed")
            payload = self._zip.read(layer.path)
            mask_bytes = (
                self._zip.read(layer.mask_path)
                if layer.mask_path is not None
                else None
            )
        return payload, mask_bytes

    def decode_layer(self, layer: LayerSpec) -> tuple[np.ndarray, np.ndarray | None]:
        """Decode a single physical layer payload to pixels and optional mask.

        Args:
            layer: LayerSpec from a SceneSpec inside this archive.

        Returns:
            Tuple of (pixels uint8 array (H, W, C), optional boolean mask (H, W)).

        Raises:
            ValueError: If the layer codec or payload is invalid.
        """
        payload, mask_bytes = self.read_layer_payloads(layer)
        return decode_layer_pixels(layer, payload, mask_bytes, jxl_threads=0)

    def reconstruct_variant(self, scene_idx: int, variant_idx: int) -> np.ndarray:
        """Reconstruct a single variant canvas in internal storage channel format.

        Args:
            scene_idx: Zero-based scene index inside manifest.scenes.
            variant_idx: Zero-based variant index inside scene.variants.

        Returns:
            Contiguous uint8 array of shape (H, W, storage_channels).
        """
        scene = self.manifest.scenes[scene_idx]
        variant = scene.variants[variant_idx]
        layer_map = scene.layer_map()

        ordered_layers = sorted(
            (layer_map[lid] for lid in variant.layer_ids),
            key=lambda item: item.z_order,
        )
        w, h = scene.canvas.width, scene.canvas.height
        full_opaque_idx = next(
            (
                idx
                for idx in range(len(ordered_layers) - 1, -1, -1)
                if ordered_layers[idx].mode == "opaque"
                and ordered_layers[idx].bbox.x == 0
                and ordered_layers[idx].bbox.y == 0
                and ordered_layers[idx].bbox.width == w
                and ordered_layers[idx].bbox.height == h
            ),
            None,
        )
        if full_opaque_idx is not None:
            top_pixels, _ = self.decode_layer(ordered_layers[full_opaque_idx])
            canvas = top_pixels.copy()
            for layer in ordered_layers[full_opaque_idx + 1 :]:
                patch, mask = self.decode_layer(layer)
                apply_layer_to_canvas(canvas, layer, patch, mask)
            return canvas

        base_pixels, _ = self.decode_layer(scene.base_layer)
        canvas = base_pixels.copy()

        for layer in ordered_layers:
            patch, mask = self.decode_layer(layer)
            apply_layer_to_canvas(canvas, layer, patch, mask)

        return canvas

    def verify_all(self, monitor: ProgressMonitor | None = None) -> int:
        """Verify 100% SHA-256 pixel integrity for every variant across all scenes.

        Uses parallel compact decoding and parallel per-variant compositing/hashing
        while preserving exact bit-for-bit SHA-256 verification.

        Args:
            monitor: Optional ProgressMonitor for dual-bar progress and cancellation.

        Returns:
            Total number of verified variants.

        Raises:
            ValueError: If any variant's reconstructed pixels fail SHA-256 check.
            PackCancelledError: If cancellation was requested via ``monitor``.
        """
        verified = 0
        total_variants = max(1, self.manifest.total_variants)

        def _emit_verify(msg: str) -> None:
            if monitor is None:
                return
            frac = min(1.0, verified / total_variants)
            monitor.emit(
                PackProgress(
                    overall_done=900 + int(frac * 100),
                    overall_total=1000,
                    step_done=verified,
                    step_total=total_variants,
                    phase="Verifying SHA-256 Integrity",
                    message=msg,
                )
            )

        _emit_verify(f"Verifying {total_variants} variant(s) across {len(self.manifest.scenes)} scene(s)...")
        max_workers = max(1, min(16, os.cpu_count() or 1))
        jxl_jpeg_scenes = [
            sc for sc in self.manifest.scenes if _is_pure_jxl_jpeg_scene(sc)
        ]
        other_scenes = [
            sc for sc in self.manifest.scenes if not _is_pure_jxl_jpeg_scene(sc)
        ]
        small_scenes = [
            sc
            for sc in other_scenes
            if len(sc.variants) <= 2 and len(sc.layers) <= 2
        ]
        large_scenes = [
            sc
            for sc in other_scenes
            if not (len(sc.variants) <= 2 and len(sc.layers) <= 2)
        ]

        if jxl_jpeg_scenes:
            jxl_refs: list[tuple[str, VariantSpec, LayerSpec]] = []
            for sc in jxl_jpeg_scenes:
                sc_lmap = sc.layer_map()
                for variant in sc.variants:
                    lyr = (
                        sc_lmap[variant.layer_ids[0]]
                        if variant.layer_ids
                        else sc.base_layer
                    )
                    jxl_refs.append((sc.scene_id, variant, lyr))

            if len(jxl_refs) > 1 and max_workers > 1:
                batch_workers = min(max_workers, len(jxl_refs))
                with ThreadPoolExecutor(max_workers=batch_workers) as pool:
                    for start in range(0, len(jxl_refs), batch_workers):
                        if monitor is not None:
                            monitor.check_cancelled()
                        batch_refs = jxl_refs[start : start + batch_workers]
                        raw_jxl_batch = [
                            (sid, var, lyr, self.read_layer_payloads(lyr)[0])
                            for sid, var, lyr in batch_refs
                        ]
                        for count_v in pool.map(
                            _verify_jxl_jpeg_variant_payload, raw_jxl_batch
                        ):
                            verified += count_v
                        _emit_verify(f"Verified {verified}/{total_variants} variants")
            else:
                for sid, var, lyr in jxl_refs:
                    if monitor is not None:
                        monitor.check_cancelled()
                    verified += _verify_jxl_jpeg_variant_payload(
                        (sid, var, lyr, self.read_layer_payloads(lyr)[0])
                    )
                    _emit_verify(f"Verified {verified}/{total_variants} variants")

        if len(small_scenes) > 2 and max_workers > 1:
            batch_workers = min(max_workers, len(small_scenes))
            with ThreadPoolExecutor(max_workers=batch_workers) as pool:
                for start in range(0, len(small_scenes), batch_workers):
                    if monitor is not None:
                        monitor.check_cancelled()
                    batch = small_scenes[start : start + batch_workers]
                    raw_batch = [
                        (
                            sc,
                            self.read_layer_payloads(sc.base_layer),
                            [
                                (lyr, *self.read_layer_payloads(lyr))
                                for lyr in sc.layers
                            ],
                        )
                        for sc in batch
                    ]
                    for count_v in pool.map(_verify_small_scene_payloads, raw_batch):
                        verified += count_v
                    _emit_verify(f"Verified {verified}/{total_variants} variants")
        else:
            large_scenes = list(other_scenes)

        for scene in large_scenes:
            if monitor is not None:
                monitor.check_cancelled()
            base_pixels, _ = self.decode_layer(scene.base_layer)
            canvas_dims = (scene.canvas.width, scene.canvas.height)
            base_rgba = expand_base_to_rgba(base_pixels)

            layer_map = scene.layer_map()
            raw_items = [
                (layer, *self.read_layer_payloads(layer)) for layer in scene.layers
            ]

            def _decode_compact_item(
                item: tuple[LayerSpec, bytes, bytes | None],
                jxl_threads: int = 1,
            ) -> tuple[str, CompactDecodedLayer]:
                lyr, payload, mask_bytes = item
                return lyr.layer_id, decode_layer_compact(
                    lyr, payload, mask_bytes, canvas_dims, jxl_threads=jxl_threads
                )

            decoded_layers: dict[str, CompactDecodedLayer] = {}
            # Only large jxl-lossless layers benefit from libjxl's internal thread pool;
            # jxl-jpeg also runs single-threaded Pillow JPEG decoding, so always route
            # jxl-jpeg through the outer ThreadPoolExecutor with jxl_threads=1.
            mt_jxl_items = [
                it
                for it in raw_items
                if it[0].codec == "jxl-lossless"
                and (
                    it[0].bbox.area >= JXL_LARGE_LAYER_AREA
                    or len(raw_items) <= 2
                )
            ]
            pool_items = [
                it
                for it in raw_items
                if not (
                    it[0].codec == "jxl-lossless"
                    and (
                        it[0].bbox.area >= JXL_LARGE_LAYER_AREA
                        or len(raw_items) <= 2
                    )
                )
            ]
            for it in mt_jxl_items:
                lid, compact = _decode_compact_item(it, jxl_threads=0)
                decoded_layers[lid] = compact

            if len(pool_items) <= 2 or max_workers <= 1:
                for it in pool_items:
                    lid, compact = _decode_compact_item(it, jxl_threads=1)
                    decoded_layers[lid] = compact
            else:
                with ThreadPoolExecutor(
                    max_workers=min(max_workers, len(pool_items))
                ) as pool:
                    for lid, compact in pool.map(_decode_compact_item, pool_items):
                        decoded_layers[lid] = compact

            def _verify_one(variant: VariantSpec) -> None:
                _verify_scene_variant(
                    scene, base_rgba, layer_map, decoded_layers, variant
                )

            if len(scene.variants) <= 2 or max_workers <= 1:
                for variant in scene.variants:
                    _verify_one(variant)
            else:
                with ThreadPoolExecutor(
                    max_workers=min(max_workers, len(scene.variants))
                ) as pool:
                    for _ in pool.map(_verify_one, scene.variants):
                        pass
            verified += len(scene.variants)
            _emit_verify(
                f"Verified {scene.label} ({verified}/{total_variants} variants)"
            )
        return verified

    def _read_and_validate_manifest(self) -> ArchiveManifest:
        names = self._zip.namelist()
        if not names or names[0] != "PACKNG_FORMAT":
            raise ValueError(
                f"Invalid PackNG archive {self.path}: missing leading PACKNG_FORMAT entry"
            )
        magic = self._zip.read("PACKNG_FORMAT")
        if magic != FORMAT_MAGIC:
            raise ValueError(
                f"Unsupported PackNG magic header in {self.path}: {magic!r}"
            )
        if "manifest.json" not in names:
            raise ValueError(f"Missing manifest.json in {self.path}")
        return ArchiveManifest.from_json_bytes(self._zip.read("manifest.json"))


def _apply_compact_layer_to_rgba(
    canvas: np.ndarray,
    canvas_u32: np.ndarray,
    layer: LayerSpec,
    entry: CompactDecodedLayer,
) -> None:
    if entry.flat_indices is not None and entry.sparse_rgba_u32 is not None:
        if entry.flat_indices.size > 0:
            canvas_u32[entry.flat_indices] = entry.sparse_rgba_u32
        return
    if entry.rgba_pixels is None:
        return
    bbox = layer.bbox
    region = canvas[bbox.y : bbox.y + bbox.height, bbox.x : bbox.x + bbox.width]
    if layer.mode == "opaque" or entry.mask is None:
        region[:, :, :] = entry.rgba_pixels
        return
    cv2.copyTo(entry.rgba_pixels, entry.mask.view(np.uint8), region)


def apply_layer_to_canvas(
    canvas: np.ndarray,
    layer: LayerSpec,
    patch: np.ndarray,
    mask: np.ndarray | None,
) -> None:
    """Apply a decoded physical layer onto canvas in-place per SPEC.md Section 3.

    Args:
        canvas: Target mutable uint8 canvas of shape (H, W, C).
        layer: LayerSpec providing bbox and compositing mode.
        patch: Decoded uint8 patch array of shape (h, w, C).
        mask: Optional boolean mask array of shape (h, w).

    Raises:
        ValueError: If layer mode is incompatible with mask/channels.
    """
    bbox = layer.bbox
    region = canvas[bbox.y : bbox.y + bbox.height, bbox.x : bbox.x + bbox.width]
    if layer.mode == "opaque":
        region[:, :, :] = patch
        return
    if layer.mode == "masked_copy":
        if mask is None:
            raise ValueError(f"Layer {layer.layer_id} requires mask for masked_copy")
        cv2.copyTo(patch, mask.view(np.uint8), region)
        return
    if layer.mode == "alpha_key":
        if patch.shape[2] != 4:
            raise ValueError(f"Layer {layer.layer_id} alpha_key requires 4 channels")
        active_u8 = (patch[:, :, 3] != 0).view(np.uint8)
        cv2.copyTo(patch, active_u8, region)
        return
    raise ValueError(f"Unsupported layer mode: {layer.mode!r}")


@dataclass(frozen=True, slots=True)
class _PreparedPackInput:
    scene_pairs: list[tuple[SceneInput, SceneScanResult | None]]
    curated: tuple[CuratedDuplicate, ...]
    skipped: int
    source_bytes: int
    started_at: float


def _sanitize_filename_stem(raw: str) -> str:
    normalized = raw.replace("\\", "/").strip("/")
    normalized = normalized.replace("/", " - ")
    cleaned = _INVALID_FILENAME_RE.sub("_", normalized)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip(" .")
    if not cleaned:
        return ""
    if cleaned.casefold() in _WINDOWS_RESERVED_STEMS:
        return f"{cleaned}_pkg"
    return cleaned


def _is_meaningful_package_name(name: str) -> bool:
    if len(name) < 2:
        return False
    if not any(ch.isalpha() for ch in name):
        return False
    return _GENERIC_NAME_RE.match(name) is None


def _infer_filename_prefix(images: tuple[DiscoveredImage, ...]) -> str | None:
    if not images:
        return None
    stems = [Path(img.relative_path).stem for img in images]
    if len(stems) == 1:
        cleaned = _sanitize_filename_stem(
            _LEADING_SEPS_RE.sub("", _TRAILING_SEPS_RE.sub("", stems[0]))
        )
        return cleaned if _is_meaningful_package_name(cleaned) else None

    folded = [s.casefold() for s in stems]
    min_len = min(len(s) for s in folded)
    lcp_len = 0
    while lcp_len < min_len and len({s[lcp_len] for s in folded}) == 1:
        lcp_len += 1
    if lcp_len == 0:
        return None

    prefix = stems[0][:lcp_len]
    if prefix[-1].isdigit() and any(
        len(s) > lcp_len and s[lcp_len].isdigit() for s in stems
    ):
        prefix = prefix.rstrip("0123456789")
        lcp_len = len(prefix)

    if not prefix:
        return None

    suffixes = [s[lcp_len:] for s in stems]
    if prefix[-1] not in " _-.([":
        all_valid_boundary = all(
            (not suf)
            or (suf[0] in " _-.([")
            or (_DIGIT_TOKEN_PREFIX_RE.match(suf) is not None)
            for suf in suffixes
        )
        if not all_valid_boundary:
            last_sep = max(prefix.rfind(sep) for sep in ("_", "-", " ", ".", "(", "["))
            if last_sep <= 0:
                return None
            prefix = prefix[:last_sep]
            suffixes = [s[last_sep:] for s in stems]

    non_empty_sufs = [suf for suf in suffixes if suf]
    if non_empty_sufs and all(
        _DIGIT_TOKEN_PREFIX_RE.match(suf) is not None for suf in non_empty_sufs
    ):
        stripped_marker = _VARIANT_MARKER_RE.sub("", prefix)
        if stripped_marker:
            prefix = stripped_marker

    prefix = _LEADING_SEPS_RE.sub("", _TRAILING_SEPS_RE.sub("", prefix))
    cleaned = _sanitize_filename_stem(prefix)
    return cleaned if _is_meaningful_package_name(cleaned) else None


def resolve_split_package_names(
    scene_inputs: list[SceneInput],
    pkg_name: str,
) -> list[str]:
    """Derive unique, filesystem-safe package stems for each split scene.

    Uses shared subfolder names first (switching to inferred filename prefixes when
    multiple scenes share a subfolder and have distinct meaningful prefixes, or
    numbering ``<subfolder> - 1, 2, ...`` otherwise), inferred filename prefixes for
    root-level scenes, and ``pkg_name`` (numbered when shared) as fallback.

    Args:
        scene_inputs: Partitioned SceneInput list in output order.
        pkg_name: Fallback package stem (typically output_path.stem).

    Returns:
        List of unique, filesystem-safe archive stems (without .packng suffix).
    """
    from packng.analyzer import _common_subfolder_prefix

    fallback_stem = _sanitize_filename_stem(pkg_name) or "archive"
    subfolders = [_common_subfolder_prefix(list(s_in.images)) for s_in in scene_inputs]
    prefixes = [_infer_filename_prefix(s_in.images) for s_in in scene_inputs]

    folder_groups: dict[str, list[int]] = defaultdict(list)
    for idx, sub in enumerate(subfolders):
        if sub:
            folder_groups[sub.casefold()].append(idx)

    use_prefix_for_folder: set[str] = set()
    for sub_key, idxs in folder_groups.items():
        if len(idxs) <= 1:
            continue
        sub_prefixes = [prefixes[i] for i in idxs]
        if all(p is not None for p in sub_prefixes) and len(
            {p.casefold() for p in sub_prefixes if p is not None}
        ) >= 2:
            use_prefix_for_folder.add(sub_key)

    raw_stems: list[str] = []
    for sub, pref in zip(subfolders, prefixes):
        if sub:
            if sub.casefold() in use_prefix_for_folder and pref is not None:
                candidate = pref
            else:
                candidate = _sanitize_filename_stem(sub) or fallback_stem
        elif pref is not None:
            candidate = pref
        else:
            candidate = fallback_stem
        raw_stems.append(candidate)

    counts: dict[str, int] = defaultdict(int)
    for stem in raw_stems:
        counts[stem.casefold()] += 1

    used: set[str] = set()
    counters: dict[str, int] = defaultdict(int)
    final_stems: list[str] = []
    for stem in raw_stems:
        key = stem.casefold()
        if counts[key] == 1 and key not in used:
            used.add(key)
            final_stems.append(stem)
            continue
        while True:
            counters[key] += 1
            numbered = f"{stem} - {counters[key]}"
            n_key = numbered.casefold()
            if n_key not in used:
                used.add(n_key)
                final_stems.append(numbered)
                break
    return final_stems


def _write_single_scene_package(
    scene_input: SceneInput,
    pre_scan: SceneScanResult | None,
    out_path: Path,
    config: PackConfig,
    callbacks: _SceneEncodeCallbacks | None = None,
) -> tuple[int, int]:
    bundle = _factorize_and_encode_scene(
        0, scene_input, pre_scan, config, callbacks=callbacks
    )
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    try:
        with _StreamingArchiveWriter(tmp_path, scene_count=1, window_size=1) as writer:
            writer.add_scene(0, bundle)
            manifest = writer.finalize()
        if config.verify_after_pack:
            with PackngArchive(tmp_path) as check:
                check.verify_all()
        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    notify_file_updated(out_path)
    return manifest.total_layers, out_path.stat().st_size


def _pack_split_packages(
    prepared: _PreparedPackInput,
    output_path: Path,
    cfg: PackConfig,
    monitor: ProgressMonitor | None = None,
) -> PackStats:
    scene_pairs = prepared.scene_pairs
    stems = resolve_split_package_names(
        [s_in for s_in, _ in scene_pairs], output_path.stem
    )
    out_dir = output_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    pkg_paths = [out_dir / f"{stem}.packng" for stem in stems]

    labeled_pairs: list[tuple[SceneInput, SceneScanResult | None]] = []
    for (s_in, pre_scan), stem in zip(scene_pairs, stems):
        if s_in.label.startswith("Scene "):
            s_in = replace(s_in, label=stem)
        labeled_pairs.append((s_in, pre_scan))

    total_workers = (
        cfg.max_workers
        if cfg.max_workers is not None
        else max(1, min(16, os.cpu_count() or 1))
    )
    small_idxs = [
        idx for idx, (s_in, _) in enumerate(labeled_pairs) if len(s_in.images) <= 2
    ]
    large_idxs = [
        idx for idx, (s_in, _) in enumerate(labeled_pairs) if len(s_in.images) > 2
    ]

    total_pkgs = max(1, len(labeled_pairs))
    total_work = max(1, sum(len(s_in.images) for s_in, _ in labeled_pairs))
    encode_span = 990 - 320
    completed_work = 0
    completed_pkgs = 0
    total_layers = 0
    archive_bytes = 0

    def _emit_pkg(
        work_pos: float,
        step_done: int,
        step_total: int,
        msg: str,
        step_is_percent: bool = False,
    ) -> None:
        if monitor is None:
            return
        overall = 320 + int(min(1.0, work_pos / total_work) * encode_span)
        monitor.emit(
            PackProgress(
                overall_done=overall,
                overall_total=1000,
                step_done=step_done,
                step_total=step_total,
                phase="Packing Separate Packages",
                message=msg,
                step_is_percent=step_is_percent,
            )
        )

    if len(small_idxs) > 1 and total_workers > 1:
        pool_workers, nested_threads = _resolve_encode_worker_budget(
            cfg, len(small_idxs)
        )
        nested_cfg = replace(cfg, zstd_workers=nested_threads, max_workers=1)
        small_total = len(small_idxs)
        small_done = 0
        _emit_pkg(
            float(completed_work),
            0,
            small_total,
            f"Packing small packages (0/{small_total})...",
        )
        pending_small = iter(small_idxs)
        in_flight: dict[Future[tuple[int, int]], int] = {}
        with ThreadPoolExecutor(max_workers=pool_workers) as pool:
            for _ in range(pool_workers):
                next_idx = next(pending_small, None)
                if next_idx is None:
                    break
                fut = pool.submit(
                    _write_single_scene_package,
                    labeled_pairs[next_idx][0],
                    labeled_pairs[next_idx][1],
                    pkg_paths[next_idx],
                    nested_cfg,
                )
                in_flight[fut] = next_idx

            while in_flight:
                if monitor is not None:
                    monitor.check_cancelled()
                done_futs, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
                for fut in done_futs:
                    s_idx = in_flight.pop(fut)
                    lyr_count, pkg_size = fut.result()
                    s_in = labeled_pairs[s_idx][0]
                    s_weight = len(s_in.images)
                    labeled_pairs[s_idx] = (s_in, None)
                    total_layers += lyr_count
                    archive_bytes += pkg_size
                    completed_work += s_weight
                    completed_pkgs += 1
                    small_done += 1
                    _emit_pkg(
                        float(completed_work),
                        small_done,
                        small_total,
                        f"Package {completed_pkgs}/{total_pkgs} ({pkg_paths[s_idx].name}): "
                        f"Small package ({small_done}/{small_total})",
                    )
                    next_idx = next(pending_small, None)
                    if next_idx is not None:
                        next_fut = pool.submit(
                            _write_single_scene_package,
                            labeled_pairs[next_idx][0],
                            labeled_pairs[next_idx][1],
                            pkg_paths[next_idx],
                            nested_cfg,
                        )
                        in_flight[next_fut] = next_idx
    else:
        for s_idx in small_idxs:
            if monitor is not None:
                monitor.check_cancelled()
            s_input, pre_scan = labeled_pairs[s_idx]
            s_weight = len(s_input.images)
            pkg_num = completed_pkgs + 1
            base_work = float(completed_work)
            pkg_name_str = pkg_paths[s_idx].name

            def _on_small_layer(
                done_l: int,
                total_l: int,
                p_name: str = pkg_name_str,
                p_num: int = pkg_num,
                weight: int = s_weight,
                start_w: float = base_work,
            ) -> None:
                _emit_pkg(
                    start_w + weight * (done_l / max(1, total_l)),
                    done_l,
                    total_l,
                    f"Package {p_num}/{total_pkgs} ({p_name}): Encoding layer {done_l}/{total_l}",
                )

            cbs = (
                _SceneEncodeCallbacks(on_layer=_on_small_layer)
                if monitor is not None
                else None
            )
            lyr_count, pkg_size = _write_single_scene_package(
                s_input, pre_scan, pkg_paths[s_idx], cfg, callbacks=cbs
            )
            labeled_pairs[s_idx] = (s_input, None)
            total_layers += lyr_count
            archive_bytes += pkg_size
            completed_work += s_weight
            completed_pkgs += 1

    for s_idx in large_idxs:
        if monitor is not None:
            monitor.check_cancelled()
        s_input, pre_scan = labeled_pairs[s_idx]
        s_weight = len(s_input.images)
        pkg_num = completed_pkgs + 1
        base_work = float(completed_work)
        pkg_name_str = pkg_paths[s_idx].name
        last_fact_pct = -1

        def _on_factorize(
            frac: float,
            p_name: str = pkg_name_str,
            p_num: int = pkg_num,
            weight: int = s_weight,
            start_w: float = base_work,
        ) -> None:
            nonlocal last_fact_pct
            if monitor is None:
                return
            monitor.check_cancelled()
            clamped = 0.0 if frac < 0.0 else (1.0 if frac > 1.0 else frac)
            pct = int(clamped * 100)
            if pct <= last_fact_pct:
                return
            last_fact_pct = pct
            _emit_pkg(
                start_w + weight * (0.3 * clamped),
                pct,
                100,
                f"Package {p_num}/{total_pkgs} ({p_name}): Factorizing {weight} variants",
                step_is_percent=True,
            )

        def _on_layer(
            done_l: int,
            total_l: int,
            p_name: str = pkg_name_str,
            p_num: int = pkg_num,
            weight: int = s_weight,
            start_w: float = base_work,
        ) -> None:
            _emit_pkg(
                start_w + weight * (0.3 + 0.7 * (done_l / max(1, total_l))),
                done_l,
                total_l,
                f"Package {p_num}/{total_pkgs} ({p_name}): Encoding layer {done_l}/{total_l}",
            )

        cbs = (
            _SceneEncodeCallbacks(
                on_factorize=_on_factorize,
                on_layer=_on_layer,
            )
            if monitor is not None
            else None
        )
        lyr_count, pkg_size = _write_single_scene_package(
            s_input, pre_scan, pkg_paths[s_idx], cfg, callbacks=cbs
        )
        labeled_pairs[s_idx] = (s_input, None)
        total_layers += lyr_count
        archive_bytes += pkg_size
        completed_work += s_weight
        completed_pkgs += 1

    if monitor is not None:
        monitor.emit(
            PackProgress(
                overall_done=1000,
                overall_total=1000,
                step_done=total_pkgs,
                step_total=total_pkgs,
                phase="Complete",
                message=f"Saved {len(pkg_paths)} package(s) in {out_dir.name or str(out_dir)}",
            )
        )

    elapsed = time.perf_counter() - prepared.started_at
    regression = archive_bytes >= prepared.source_bytes
    warning_msg: str | None = None
    if regression:
        warning_msg = (
            f"Size regression: packages ({archive_bytes:,} B) >= "
            f"source ({prepared.source_bytes:,} B). Common on small lossy JPEG sets or "
            f"unrelated images."
        )
        logger.warning("%s", warning_msg)
        if cfg.fail_on_regression:
            raise RuntimeError(warning_msg)

    return PackStats(
        scene_count=len(pkg_paths),
        variant_count=sum(len(s_in.images) for s_in, _ in labeled_pairs),
        layer_count=total_layers,
        skipped_non_images=prepared.skipped,
        source_bytes=prepared.source_bytes,
        archive_bytes=archive_bytes,
        elapsed_seconds=elapsed,
        size_regression=regression,
        warning_message=warning_msg,
        curated_duplicates=prepared.curated,
        output_paths=tuple(str(p) for p in pkg_paths),
    )


def _top_level_subfolder_key(relative_path: str) -> str:
    norm = relative_path.replace("\\", "/")
    return norm.split("/", 1)[0] if "/" in norm else ""


def _strip_top_level_prefix(img: DiscoveredImage, top_folder: str) -> DiscoveredImage:
    if not top_folder:
        return img
    prefix = f"{top_folder}/"
    rel = img.relative_path.replace("\\", "/")
    stripped = rel[len(prefix) :] if rel.startswith(prefix) else rel
    return replace(img, relative_path=stripped)


def _pack_split_subfolder_packages(
    discovered: list[DiscoveredImage],
    skipped: int,
    output_path: Path,
    cfg: PackConfig,
    monitor: ProgressMonitor | None = None,
) -> PackStats:
    """Pack each top-level input subfolder into its own .packng archive."""
    t0 = time.perf_counter()
    buckets: dict[str, list[DiscoveredImage]] = defaultdict(list)
    order: list[str] = []
    for img in discovered:
        key = _top_level_subfolder_key(img.relative_path)
        if key not in buckets:
            order.append(key)
        buckets[key].append(img)

    if len(order) == 1 and order[0] == "":
        return _pack_discovered_images(
            discovered,
            skipped,
            output_path,
            replace(cfg, split_subfolders=False),
            monitor=monitor,
        )

    out_dir = output_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    fallback_stem = _sanitize_filename_stem(output_path.stem) or "archive"

    raw_stems = [
        (_sanitize_filename_stem(top) or fallback_stem) if top else fallback_stem
        for top in order
    ]
    used: set[str] = set()
    counters: dict[str, int] = defaultdict(int)
    pkg_stems: list[str] = []
    for stem in raw_stems:
        key = stem.casefold()
        if key not in used:
            used.add(key)
            pkg_stems.append(stem)
            continue
        while True:
            counters[key] += 1
            numbered = f"{stem} - {counters[key] + 1}"
            n_key = numbered.casefold()
            if n_key not in used:
                used.add(n_key)
                pkg_stems.append(numbered)
                break

    sub_cfg = replace(cfg, split_subfolders=False)
    total_imgs = max(1, len(discovered))
    done_imgs = 0

    total_scenes = 0
    total_variants = 0
    total_layers = 0
    total_source_bytes = 0
    total_archive_bytes = 0
    all_curated: list[CuratedDuplicate] = []
    all_output_paths: list[str] = []

    for pkg_idx, (top_folder, stem) in enumerate(zip(order, pkg_stems), start=1):
        if monitor is not None:
            monitor.check_cancelled()
        raw_group = buckets[top_folder]
        group_imgs = [
            _strip_top_level_prefix(img, top_folder) for img in raw_group
        ]
        pkg_path = out_dir / f"{stem}.packng"
        weight = len(group_imgs)
        span_lo = 30 + int((done_imgs / total_imgs) * 960)
        span_hi = 30 + int(((done_imgs + weight) / total_imgs) * 960)
        label = top_folder or fallback_stem

        sub_monitor: ProgressMonitor | None = None
        if monitor is not None:
            def _make_forwarder(
                lo: int = span_lo,
                hi: int = span_hi,
                p_idx: int = pkg_idx,
                p_tot: int = len(order),
                lbl: str = label,
            ) -> Callable[[PackProgress], None]:
                def _forward(prog: PackProgress) -> None:
                    frac = (
                        prog.overall_done / max(1, prog.overall_total)
                        if prog.overall_total > 0
                        else 0.0
                    )
                    scaled = lo + int(min(1.0, max(0.0, frac)) * max(1, hi - lo))
                    monitor.emit(
                        PackProgress(
                            overall_done=scaled,
                            overall_total=1000,
                            step_done=prog.step_done,
                            step_total=prog.step_total,
                            phase=f"Package {p_idx}/{p_tot} ({lbl}): {prog.phase}",
                            message=prog.message,
                            step_is_percent=prog.step_is_percent,
                        )
                    )

                return _forward

            sub_monitor = ProgressMonitor(
                on_progress=_make_forwarder(),
                cancel_event=monitor.cancel_event,
            )

        sub_stats = _pack_discovered_images(
            group_imgs,
            0,
            pkg_path,
            sub_cfg,
            monitor=sub_monitor,
        )
        total_scenes += sub_stats.scene_count
        total_variants += sub_stats.variant_count
        total_layers += sub_stats.layer_count
        total_source_bytes += sub_stats.source_bytes
        total_archive_bytes += sub_stats.archive_bytes
        all_curated.extend(sub_stats.curated_duplicates)
        all_output_paths.extend(sub_stats.output_paths)
        done_imgs += weight

    if monitor is not None:
        monitor.emit(
            PackProgress(
                overall_done=1000,
                overall_total=1000,
                step_done=len(all_output_paths),
                step_total=max(1, len(all_output_paths)),
                phase="Complete",
                message=f"Saved {len(all_output_paths)} package(s) in {out_dir.name}",
            )
        )

    elapsed = time.perf_counter() - t0
    regression = total_archive_bytes >= total_source_bytes
    warning_msg: str | None = None
    if regression:
        warning_msg = (
            f"Size regression: total packages ({total_archive_bytes:,} B) >= "
            f"source ({total_source_bytes:,} B). Common on small lossy JPEG sets or "
            f"unrelated images."
        )
        logger.warning("%s", warning_msg)
        if cfg.fail_on_regression:
            raise RuntimeError(warning_msg)

    return PackStats(
        scene_count=total_scenes,
        variant_count=total_variants,
        layer_count=total_layers,
        skipped_non_images=skipped,
        source_bytes=total_source_bytes,
        archive_bytes=total_archive_bytes,
        elapsed_seconds=elapsed,
        size_regression=regression,
        warning_message=warning_msg,
        curated_duplicates=tuple(all_curated),
        output_paths=tuple(all_output_paths),
    )


def pack_inputs(
    inputs: list[Path],
    output_path: Path,
    config: PackConfig | None = None,
    monitor: ProgressMonitor | None = None,
) -> PackStats:
    """Pack input image files or directories into a self-verified .packng archive.

    Args:
        inputs: List of image files and/or directories to archive.
        output_path: Destination path for the .packng file.
        config: Optional PackConfig overriding codec, splitting, and verification.
        monitor: Optional ProgressMonitor for dual-bar progress and cancellation.

    Returns:
        PackStats summarizing compression ratio, timing, and any regression warning.

    Raises:
        RuntimeError: If self-verification fails or fail_on_regression triggers.
        PackCancelledError: If cancellation was requested via ``monitor``.
    """
    cfg = config if config is not None else PackConfig()
    if monitor is not None:
        monitor.emit(
            PackProgress(
                overall_done=0,
                overall_total=1000,
                step_done=0,
                step_total=0,
                phase="Discovering Images",
                message="Scanning input folders for images...",
            )
        )
    discovered, skipped = discover_images(inputs)
    if monitor is not None:
        monitor.emit(
            PackProgress(
                overall_done=30,
                overall_total=1000,
                step_done=len(discovered),
                step_total=max(1, len(discovered)),
                phase="Discovering Images",
                message=f"Found {len(discovered)} image(s) ({skipped} non-image skipped)",
            )
        )
    if cfg.split_subfolders:
        return _pack_split_subfolder_packages(
            discovered, skipped, output_path, cfg, monitor=monitor
        )
    return _pack_discovered_images(
        discovered, skipped, output_path, cfg, monitor=monitor
    )


def _pack_discovered_images(
    discovered: list[DiscoveredImage],
    skipped: int,
    output_path: Path,
    cfg: PackConfig,
    monitor: ProgressMonitor | None = None,
) -> PackStats:
    t0 = time.perf_counter()
    from packng.analyzer import curate_and_partition_scenes

    scene_pairs, curated = curate_and_partition_scenes(
        discovered, cfg, monitor=monitor
    )
    for dup in curated:
        logger.info(
            "Curated %s duplicate: %s (%dx%d) -> kept %s (%dx%d)",
            dup.reason,
            dup.skipped_path,
            dup.skipped_size[0],
            dup.skipped_size[1],
            dup.kept_path,
            dup.kept_size[0],
            dup.kept_size[1],
        )
    source_bytes = sum(img.file_size for s_in, _ in scene_pairs for img in s_in.images)
    if cfg.split_packages:
        prepared = _PreparedPackInput(
            scene_pairs=scene_pairs,
            curated=curated,
            skipped=skipped,
            source_bytes=source_bytes,
            started_at=t0,
        )
        return _pack_split_packages(prepared, output_path, cfg, monitor=monitor)

    total_workers = (
        cfg.max_workers
        if cfg.max_workers is not None
        else max(1, min(16, os.cpu_count() or 1))
    )
    small_idxs = [
        idx for idx, (s_in, _) in enumerate(scene_pairs) if len(s_in.images) <= 2
    ]
    large_idxs = [
        idx for idx, (s_in, _) in enumerate(scene_pairs) if len(s_in.images) > 2
    ]
    # Encode Scene 0 before any streaming flush when thumbnails are enabled so the
    # preamble is written upfront instead of rewriting the full archive on finalize.
    prioritize_scene_zero = (
        cfg.include_thumbnail
        and len(scene_pairs) > _STREAM_ZIP_SCENE_WINDOW
    )
    if prioritize_scene_zero:
        if 0 in small_idxs:
            small_idxs.remove(0)
        elif 0 in large_idxs:
            large_idxs.remove(0)

    total_scenes = max(1, len(scene_pairs))
    total_work = max(1, sum(len(s_in.images) for s_in, _ in scene_pairs))
    encode_end = 880 if cfg.verify_after_pack else 980
    encode_span = encode_end - 320
    completed_work = 0
    completed_scenes = 0

    def _emit_encode(
        work_pos: float,
        step_done: int,
        step_total: int,
        msg: str,
        step_is_percent: bool = False,
    ) -> None:
        if monitor is None:
            return
        overall = 320 + int(min(1.0, work_pos / total_work) * encode_span)
        monitor.emit(
            PackProgress(
                overall_done=overall,
                overall_total=1000,
                step_done=step_done,
                step_total=step_total,
                phase="Encoding Scenes",
                message=msg,
                step_is_percent=step_is_percent,
            )
        )

    def _encode_single_scene_streaming(
        writer: _StreamingArchiveWriter, s_idx: int, *, emit_factorize: bool
    ) -> None:
        nonlocal completed_work, completed_scenes
        if monitor is not None:
            monitor.check_cancelled()
        s_input, pre_scan = scene_pairs[s_idx]
        s_weight = len(s_input.images)
        scene_num = completed_scenes + 1
        base_work = float(completed_work)
        last_fact_pct = -1

        def _on_factorize(
            frac: float,
            lbl: str = s_input.label,
            s_num: int = scene_num,
            weight: int = s_weight,
            start_w: float = base_work,
        ) -> None:
            nonlocal last_fact_pct
            if monitor is None:
                return
            monitor.check_cancelled()
            clamped = 0.0 if frac < 0.0 else (1.0 if frac > 1.0 else frac)
            pct = int(clamped * 100)
            if pct <= last_fact_pct:
                return
            last_fact_pct = pct
            _emit_encode(
                start_w + weight * (0.3 * clamped),
                pct,
                100,
                f"Scene {s_num}/{total_scenes} ({lbl}): Factorizing {weight} variants",
                step_is_percent=True,
            )

        def _on_layer(
            done_l: int,
            total_l: int,
            lbl: str = s_input.label,
            s_num: int = scene_num,
            weight: int = s_weight,
            start_w: float = base_work,
            has_fact: bool = emit_factorize,
        ) -> None:
            layer_frac = done_l / max(1, total_l)
            prog = (0.3 + 0.7 * layer_frac) if has_fact else layer_frac
            _emit_encode(
                start_w + weight * prog,
                done_l,
                total_l,
                f"Scene {s_num}/{total_scenes} ({lbl}): Encoding layer {done_l}/{total_l}",
            )

        scene_cbs = (
            _SceneEncodeCallbacks(
                on_factorize=_on_factorize if emit_factorize else None,
                on_layer=_on_layer,
            )
            if monitor is not None
            else None
        )
        bundle = _factorize_and_encode_scene(
            s_idx, s_input, pre_scan, cfg, callbacks=scene_cbs
        )
        scene_pairs[s_idx] = (s_input, None)
        writer.add_scene(s_idx, bundle)
        completed_work += s_weight
        completed_scenes += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    try:
        with _StreamingArchiveWriter(
            tmp_path,
            scene_count=len(scene_pairs),
            window_size=_STREAM_ZIP_SCENE_WINDOW,
        ) as writer:
            if prioritize_scene_zero:
                _encode_single_scene_streaming(
                    writer,
                    0,
                    emit_factorize=len(scene_pairs[0][0].images) > 2,
                )

            if len(small_idxs) > 1 and total_workers > 1:
                pool_workers, nested_threads = _resolve_encode_worker_budget(
                    cfg, len(small_idxs)
                )
                nested_cfg = replace(cfg, zstd_workers=nested_threads, max_workers=1)
                small_total = len(small_idxs)
                small_done = 0
                _emit_encode(
                    float(completed_work),
                    0,
                    small_total,
                    f"Encoding small scenes (0/{small_total})...",
                )
                pending_small = iter(small_idxs)
                in_flight: dict[Future[_EncodedSceneBundle], int] = {}
                with ThreadPoolExecutor(max_workers=pool_workers) as pool:
                    for _ in range(pool_workers):
                        next_idx = next(pending_small, None)
                        if next_idx is None:
                            break
                        fut = pool.submit(
                            _factorize_and_encode_scene,
                            next_idx,
                            scene_pairs[next_idx][0],
                            scene_pairs[next_idx][1],
                            nested_cfg,
                        )
                        in_flight[fut] = next_idx

                    while in_flight:
                        if monitor is not None:
                            monitor.check_cancelled()
                        done_futs, _ = wait(
                            in_flight.keys(), return_when=FIRST_COMPLETED
                        )
                        for fut in done_futs:
                            s_idx = in_flight.pop(fut)
                            bundle = fut.result()
                            s_in = scene_pairs[s_idx][0]
                            s_weight = len(s_in.images)
                            scene_pairs[s_idx] = (s_in, None)
                            writer.add_scene(s_idx, bundle)
                            completed_work += s_weight
                            completed_scenes += 1
                            small_done += 1
                            _emit_encode(
                                float(completed_work),
                                small_done,
                                small_total,
                                f"Scene {completed_scenes}/{total_scenes} ({s_in.label}): "
                                f"Small scene ({small_done}/{small_total})",
                            )
                            next_idx = next(pending_small, None)
                            if next_idx is not None:
                                next_fut = pool.submit(
                                    _factorize_and_encode_scene,
                                    next_idx,
                                    scene_pairs[next_idx][0],
                                    scene_pairs[next_idx][1],
                                    nested_cfg,
                                )
                                in_flight[next_fut] = next_idx
            else:
                for s_idx in small_idxs:
                    _encode_single_scene_streaming(
                        writer, s_idx, emit_factorize=False
                    )

            if len(large_idxs) > 1 and total_workers > 1:
                from packng.analyzer import factorize_scene

                prefetch_workers = max(1, min(4, total_workers // 2))
                prefetch_cfg = replace(
                    cfg,
                    max_workers=prefetch_workers,
                    ram_budget_bytes=max(
                        64 * 1024 * 1024, cfg.ram_budget_bytes // 2
                    ),
                )
                cancel_only_cb = (
                    (lambda _frac: monitor.check_cancelled())
                    if monitor is not None
                    else None
                )

                def _start_prefetch(
                    pool: ThreadPoolExecutor, target_idx: int
                ) -> tuple[_SceneWorkItem, Future[FactorizedScene]]:
                    t_input, t_scan = scene_pairs[target_idx]
                    scene_pairs[target_idx] = (t_input, None)
                    work_item = _SceneWorkItem(
                        scene_idx=target_idx,
                        scene_input=t_input,
                        pre_scan=t_scan,
                    )
                    fut = pool.submit(
                        factorize_scene,
                        t_input,
                        f"S{target_idx:03d}",
                        prefetch_cfg,
                        t_scan,
                        cancel_only_cb,
                    )
                    return work_item, fut

                first_idx = large_idxs[0]
                first_input, first_scan = scene_pairs[first_idx]
                scene_pairs[first_idx] = (first_input, None)
                cur_work = _SceneWorkItem(
                    scene_idx=first_idx,
                    scene_input=first_input,
                    pre_scan=first_scan,
                )
                first_num = completed_scenes + 1
                first_weight = len(first_input.images)
                first_base_w = float(completed_work)
                first_last_pct = -1

                def _on_first_factorize(frac: float) -> None:
                    nonlocal first_last_pct
                    if monitor is None:
                        return
                    monitor.check_cancelled()
                    clamped = 0.0 if frac < 0.0 else (1.0 if frac > 1.0 else frac)
                    pct = int(clamped * 100)
                    if pct <= first_last_pct:
                        return
                    first_last_pct = pct
                    _emit_encode(
                        first_base_w + first_weight * (0.3 * clamped),
                        pct,
                        100,
                        f"Scene {first_num}/{total_scenes} ({first_input.label}): "
                        f"Factorizing {first_weight} variants",
                        step_is_percent=True,
                    )

                cur_factorized: FactorizedScene | None = factorize_scene(
                    first_input,
                    f"S{first_idx:03d}",
                    cfg,
                    pre_scan=first_scan,
                    on_progress=_on_first_factorize if monitor is not None else None,
                )

                next_pair: tuple[_SceneWorkItem, Future[FactorizedScene]] | None = None
                with ThreadPoolExecutor(max_workers=1) as prefetch_pool:
                    try:
                        for pos, s_idx in enumerate(large_idxs):
                            if monitor is not None:
                                monitor.check_cancelled()
                            if pos + 1 < len(large_idxs):
                                next_pair = _start_prefetch(
                                    prefetch_pool, large_idxs[pos + 1]
                                )
                            else:
                                next_pair = None

                            s_input = cur_work.scene_input
                            s_weight = len(s_input.images)
                            scene_num = completed_scenes + 1
                            base_work = float(completed_work)

                            def _on_pipelined_layer(
                                done_l: int,
                                total_l: int,
                                lbl: str = s_input.label,
                                s_num: int = scene_num,
                                weight: int = s_weight,
                                start_w: float = base_work,
                            ) -> None:
                                layer_frac = done_l / max(1, total_l)
                                _emit_encode(
                                    start_w + weight * (0.3 + 0.7 * layer_frac),
                                    done_l,
                                    total_l,
                                    f"Scene {s_num}/{total_scenes} ({lbl}): "
                                    f"Encoding layer {done_l}/{total_l}",
                                )

                            assert cur_factorized is not None
                            bundle = _encode_factorized_scene(
                                cur_work,
                                cur_factorized,
                                cfg,
                                on_layer=(
                                    _on_pipelined_layer if monitor is not None else None
                                ),
                            )
                            cur_factorized = None
                            writer.add_scene(s_idx, bundle)
                            del bundle
                            completed_work += s_weight
                            completed_scenes += 1

                            if next_pair is not None:
                                cur_work, next_fut = next_pair
                                if not next_fut.done() and monitor is not None:
                                    nxt_in = cur_work.scene_input
                                    _emit_encode(
                                        float(completed_work),
                                        0,
                                        100,
                                        f"Scene {completed_scenes + 1}/{total_scenes} "
                                        f"({nxt_in.label}): Factorizing "
                                        f"{len(nxt_in.images)} variants",
                                        step_is_percent=True,
                                    )
                                cur_factorized = next_fut.result()
                                next_pair = None
                    except BaseException:
                        if next_pair is not None:
                            next_pair[1].cancel()
                        raise
            else:
                for s_idx in large_idxs:
                    _encode_single_scene_streaming(
                        writer, s_idx, emit_factorize=True
                    )

            if monitor is not None:
                monitor.emit(
                    PackProgress(
                        overall_done=encode_end,
                        overall_total=1000,
                        step_done=0,
                        step_total=1,
                        phase="Writing Archive",
                        message="Flushing buffered scenes and manifest.json...",
                    )
                )
            manifest = writer.finalize()

        if cfg.verify_after_pack:
            with PackngArchive(tmp_path) as check:
                check.verify_all(monitor=monitor)

        os.replace(tmp_path, output_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    notify_file_updated(output_path)

    if monitor is not None:
        monitor.emit(
            PackProgress(
                overall_done=1000,
                overall_total=1000,
                step_done=1,
                step_total=1,
                phase="Complete",
                message=f"Saved {output_path.name}",
            )
        )

    archive_bytes = output_path.stat().st_size
    elapsed = time.perf_counter() - t0
    regression = archive_bytes >= source_bytes
    warning_msg: str | None = None
    if regression:
        warning_msg = (
            f"Size regression: archive ({archive_bytes:,} B) >= "
            f"source ({source_bytes:,} B). Common on small lossy JPEG sets or "
            f"unrelated images."
        )
        logger.warning("%s", warning_msg)
        if cfg.fail_on_regression:
            raise RuntimeError(warning_msg)

    return PackStats(
        scene_count=len(manifest.scenes),
        variant_count=manifest.total_variants,
        layer_count=manifest.total_layers,
        skipped_non_images=skipped,
        source_bytes=source_bytes,
        archive_bytes=archive_bytes,
        elapsed_seconds=elapsed,
        size_regression=regression,
        warning_message=warning_msg,
        curated_duplicates=curated,
        output_paths=(str(output_path),),
    )


def pack_batch(
    root_dir: Path,
    output_dir: Path,
    config: PackConfig | None = None,
) -> list[BatchItemResult]:
    """Pack each immediate child directory containing images into its own .packng archive.

    Args:
        root_dir: Parent directory containing one subdirectory per art set.
        output_dir: Directory where generated .packng archives will be written.
        config: Optional PackConfig shared across all child packs.

    Returns:
        List of BatchItemResult entries in natural directory order.

    Raises:
        FileNotFoundError: If root_dir does not exist or is not a directory.
    """
    resolved_root = root_dir.resolve()
    if not resolved_root.is_dir():
        raise FileNotFoundError(f"Batch root directory not found: {root_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    subdirs = sorted(
        (p for p in resolved_root.iterdir() if p.is_dir()),
        key=lambda p: natural_sort_key(p.name),
    )

    results: list[BatchItemResult] = []
    for subdir in subdirs:
        has_images = any(
            child.is_file() and child.suffix.lower() in SUPPORTED_EXTENSIONS
            for child in subdir.rglob("*")
        )
        if not has_images:
            continue
        out_file = output_dir / f"{subdir.name}.packng"
        try:
            stats = pack_inputs([subdir], out_file, config=config)
            results.append(
                BatchItemResult(
                    source_dir=str(subdir), output_path=str(out_file), stats=stats
                )
            )
        except (ValueError, RuntimeError, OSError) as exc:
            logger.error("Batch pack failed for %s: %s", subdir, exc)
            results.append(
                BatchItemResult(
                    source_dir=str(subdir),
                    output_path=str(out_file),
                    stats=None,
                    error=str(exc),
                )
            )
    return results


def _read_zip_preamble(archive_path: Path, zf: zipfile.ZipFile) -> bytes | None:
    infos = zf.infolist()
    if not infos:
        return None
    first_offset = min(info.header_offset for info in infos)
    if first_offset <= 0:
        return None
    with archive_path.open("rb") as fh:
        head = fh.read(min(first_offset, 8))
        if not (head.startswith(_PNG_MAGIC) or head.startswith(_JPEG_MAGIC)):
            return None
        if first_offset <= len(head):
            return head
        return head + fh.read(first_offset - len(head))


def _copy_zip_entry(
    src_zip: zipfile.ZipFile,
    dst_zip: zipfile.ZipFile,
    info: zipfile.ZipInfo,
) -> None:
    out_info = zipfile.ZipInfo(info.filename)
    out_info.compress_type = zipfile.ZIP_STORED
    with (
        src_zip.open(info, mode="r") as src_fh,
        dst_zip.open(
            out_info,
            mode="w",
            force_zip64=info.file_size >= zipfile.ZIP64_LIMIT,
        ) as dst_fh,
    ):
        shutil.copyfileobj(src_fh, dst_fh, _ZIP_COPY_CHUNK_BYTES)


def _rewrite_archive_zip(
    src_path: Path,
    tmp_path: Path,
    *,
    preamble: bytes | None,
    manifest_bytes: bytes | None = None,
    drop_names: frozenset[str] = frozenset(),
) -> None:
    skip = set(drop_names)
    skip.add("PACKNG_FORMAT")
    if manifest_bytes is not None:
        skip.add("manifest.json")
    try:
        with (
            zipfile.ZipFile(src_path, mode="r") as src_zip,
            tmp_path.open("wb") as raw_fh,
        ):
            if preamble is not None:
                raw_fh.write(preamble)
            with zipfile.ZipFile(
                raw_fh,
                mode="w",
                compression=zipfile.ZIP_STORED,
                allowZip64=True,
            ) as dst_zip:
                dst_zip.writestr("PACKNG_FORMAT", FORMAT_MAGIC)
                if manifest_bytes is not None:
                    dst_zip.writestr("manifest.json", manifest_bytes)
                for info in src_zip.infolist():
                    if info.filename in skip:
                        continue
                    _copy_zip_entry(src_zip, dst_zip, info)
        os.replace(tmp_path, src_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _compose_stacked_thumbnail(image: Image.Image, max_size: int) -> Image.Image:
    max_step = max(3, round(max_size * 0.045))
    inner_budget = max(1, max_size - max_step * 2)
    image.thumbnail((inner_budget, inner_budget), Image.Resampling.LANCZOS)
    art = image if image.mode == "RGBA" else image.convert("RGBA")
    w, h = art.size
    step = max(3, min(max_step, round(max(w, h) * 0.048)))
    cw = w + step * 2
    ch = h + step * 2
    border_w = max(1, round(max(cw, ch) * 0.008))
    radius = max(2, round(max(cw, ch) * 0.018))

    canvas = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle(
        [step * 2, 0, cw - 1, h - 1],
        radius=radius,
        fill=(196, 202, 212, 255),
        outline=(45, 50, 62, 255),
        width=border_w,
    )
    draw.rounded_rectangle(
        [step, step, cw - step - 1, h + step - 1],
        radius=radius,
        fill=(232, 236, 244, 255),
        outline=(45, 50, 62, 255),
        width=border_w,
    )
    canvas.paste(art, (0, step * 2))
    draw.rectangle(
        [0, step * 2, w - 1, ch - 1],
        outline=(35, 40, 50, 255),
        width=border_w,
    )
    return canvas


def encode_preview_thumbnail(
    pixels: np.ndarray,
    *,
    max_size: int = _THUMBNAIL_MAX_SIZE,
) -> bytes:
    """Encode an RGB or RGBA image as a stacked-pages 256-color PNG-8 preview.

    Preserves the artwork's aspect ratio behind two stepped top/right page cards
    on a transparent canvas so Windows Explorer renders clean corners on both
    Light and Dark themes.

    Args:
        pixels: Image uint8 array of shape (H, W, 3) or (H, W, 4).
        max_size: Maximum output canvas edge in pixels (must be >= 16).

    Returns:
        Compact PNG-8 bytes with alpha transparency (tRNS).

    Raises:
        ValueError: If pixels does not have 3 or 4 channels or max_size < 16.
    """
    if max_size < 16:
        raise ValueError(f"max_size must be >= 16, got {max_size}")
    if pixels.ndim != 3 or pixels.shape[2] not in (3, 4):
        raise ValueError(
            f"Expected (H, W, 3) or (H, W, 4) pixel array, got shape {pixels.shape}"
        )
    src_mode = "RGBA" if pixels.shape[2] == 4 else "RGB"
    framed = _compose_stacked_thumbnail(
        Image.fromarray(pixels, mode=src_mode), max_size
    )
    quantized = framed.quantize(
        colors=256,
        method=Image.Quantize.FASTOCTREE,
        dither=Image.Dither.FLOYDSTEINBERG,
    )
    buf = io.BytesIO()
    quantized.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def update_manifest(archive_path: Path, manifest: ArchiveManifest) -> None:
    """Rewrite manifest.json inside an existing .packng archive without re-encoding layers.

    Preserves any preview preamble and copies all layer and metadata ZIP entries
    byte-for-byte into a temporary archive before atomically replacing archive_path.

    Args:
        archive_path: Path to the existing .packng archive.
        manifest: Updated validated ArchiveManifest to write.
    """
    resolved = archive_path.resolve()
    tmp_path = resolved.with_suffix(resolved.suffix + ".manifest.tmp")
    with zipfile.ZipFile(resolved, mode="r") as src_zip:
        preamble = _read_zip_preamble(resolved, src_zip)
    _rewrite_archive_zip(
        resolved,
        tmp_path,
        preamble=preamble,
        manifest_bytes=manifest.to_json_bytes(),
    )


def update_archive_thumbnail(
    archive_path: Path,
    pixels: np.ndarray,
    *,
    max_size: int = _THUMBNAIL_MAX_SIZE,
) -> int:
    """Replace an archive's Explorer preview preamble without re-encoding any layers.

    Also strips any legacy inner thumbnail.png or thumbnail.jpg ZIP entry to avoid
    duplicate storage, and notifies Windows Explorer to refresh its cached preview.

    Args:
        archive_path: Path to the existing .packng archive.
        pixels: RGB or RGBA uint8 pixel array to encode as the stacked preview.
        max_size: Maximum output preview canvas edge in pixels.

    Returns:
        Byte length of the newly written preview preamble.
    """
    resolved = archive_path.resolve()
    thumb_bytes = encode_preview_thumbnail(pixels, max_size=max_size)
    tmp_path = resolved.with_suffix(resolved.suffix + ".thumb.tmp")
    _rewrite_archive_zip(
        resolved,
        tmp_path,
        preamble=thumb_bytes,
        drop_names=frozenset(_LEGACY_THUMBNAIL_ENTRIES),
    )
    notify_file_updated(resolved)
    return len(thumb_bytes)


def verify_archive(archive_path: Path) -> int:
    """Verify SHA-256 pixel integrity of all scenes and variants in a .packng file.

    Args:
        archive_path: Path to the .packng archive.

    Returns:
        Total number of verified variants.
    """
    with PackngArchive(archive_path) as archive:
        return archive.verify_all()


def unpack_archive(
    archive_path: Path,
    output_dir: Path,
    options: UnpackConfig | None = None,
) -> list[Path]:
    """Unpack variants from a .packng archive to lossless PNG (or requested JPEG).

    Restores original relative subfolder paths, preserved metadata chunks, and
    original mtime timestamps.

    Args:
        archive_path: Path to the .packng archive.
        output_dir: Root directory where unpacked files will be written.
        options: Optional UnpackConfig filtering scenes/variants and output format.

    Returns:
        List of written file paths.

    Raises:
        ValueError: If verification fails for any unpacked variant.
    """
    cfg = options if options is not None else UnpackConfig()
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    scene_filter_set = set(cfg.scene_filter) if cfg.scene_filter is not None else None
    variant_filter_set = (
        set(cfg.variant_filter) if cfg.variant_filter is not None else None
    )

    with PackngArchive(archive_path) as archive:
        blobs = archive.load_metadata_blobs()
        for scene in archive.manifest.scenes:
            if (
                scene_filter_set is not None
                and scene.scene_id not in scene_filter_set
                and scene.label not in scene_filter_set
            ):
                continue

            selected_variants = [
                v
                for v in scene.variants
                if variant_filter_set is None
                or v.relative_path in variant_filter_set
                or Path(v.relative_path).name in variant_filter_set
                or str(v.variant_id) in variant_filter_set
            ]
            if not selected_variants:
                continue

            base_pixels, _ = archive.decode_layer(scene.base_layer)
            layer_map = scene.layer_map()
            needed_ids = {lid for v in selected_variants for lid in v.layer_ids}
            decoded_layers = {
                lid: archive.decode_layer(layer_map[lid]) for lid in needed_ids
            }

            for variant in selected_variants:
                canvas = base_pixels.copy()
                ordered = sorted(
                    (layer_map[lid] for lid in variant.layer_ids),
                    key=lambda item: item.z_order,
                )
                for layer in ordered:
                    patch, mask = decoded_layers[layer.layer_id]
                    apply_layer_to_canvas(canvas, layer, patch, mask)

                if cfg.verify:
                    export_arr = convert_canvas_to_export_mode(
                        canvas, variant.export_mode
                    )
                    digest = compute_pixel_sha256(export_arr)
                    if digest != variant.pixel_sha256:
                        raise ValueError(
                            f"Verification failed for {variant.relative_path}: "
                            f"expected {variant.pixel_sha256}, got {digest}"
                        )

                rel_out = remap_output_path(variant.relative_path, cfg.output_format)
                dest = output_dir / rel_out
                save_variant_image(canvas, variant, blobs, dest, options=cfg)
                written.append(dest)

    return written


def export_ora(
    archive_path: Path,
    output_ora: Path,
    scene_index: int = 0,
) -> list[str]:
    """Export one scene of a .packng archive to an OpenRaster 0.0.5 (.ora) file.

    Args:
        archive_path: Source .packng archive.
        output_ora: Destination .ora path.
        scene_index: Zero-based index of the scene to export.

    Returns:
        List of warning strings (e.g., if any layer contains alpha-decreasing edits
        that OpenRaster's SRC_OVER blending cannot represent identically).

    Raises:
        IndexError: If scene_index is out of range.
    """
    warnings: list[str] = []
    output_ora.parent.mkdir(parents=True, exist_ok=True)

    with PackngArchive(archive_path) as archive:
        scene = archive.manifest.scenes[scene_index]
        width, height = scene.canvas.width, scene.canvas.height

        base_pixels, _ = archive.decode_layer(scene.base_layer)
        merged_canvas = archive.reconstruct_variant(scene_index, 0)
        merged_rgba = convert_canvas_to_export_mode(merged_canvas, "RGBA")

        root_el = ET.Element("image", {"version": "0.0.5", "w": str(width), "h": str(height)})
        root_stack = ET.SubElement(root_el, "stack")

        data_entries: list[tuple[str, bytes]] = []
        ordered_deltas = sorted(scene.layers, key=lambda lyr: lyr.z_order, reverse=True)
        for layer in ordered_deltas:
            patch, mask = archive.decode_layer(layer)
            rgba_patch = _patch_to_ora_rgba(patch, mask, layer, warnings)
            buf = io.BytesIO()
            Image.fromarray(rgba_patch, mode="RGBA").save(buf, format="PNG", compress_level=6)
            src_rel = f"data/{layer.layer_id}.png"
            data_entries.append((src_rel, buf.getvalue()))
            visible = "visible" if layer.layer_id in scene.variants[0].layer_ids else "hidden"
            ET.SubElement(
                root_stack,
                "layer",
                {
                    "name": layer.layer_id,
                    "src": src_rel,
                    "x": str(layer.bbox.x),
                    "y": str(layer.bbox.y),
                    "opacity": "1.0",
                    "visibility": visible,
                },
            )

        base_rgba = convert_canvas_to_export_mode(base_pixels, "RGBA")
        base_buf = io.BytesIO()
        Image.fromarray(base_rgba, mode="RGBA").save(base_buf, format="PNG", compress_level=6)
        base_src = f"data/{scene.base_layer.layer_id}.png"
        data_entries.append((base_src, base_buf.getvalue()))
        ET.SubElement(
            root_stack,
            "layer",
            {
                "name": scene.base_layer.layer_id,
                "src": base_src,
                "x": "0",
                "y": "0",
                "opacity": "1.0",
                "visibility": "visible",
            },
        )

        merged_buf = io.BytesIO()
        Image.fromarray(merged_rgba, mode="RGBA").save(merged_buf, format="PNG", compress_level=6)
        thumb_img = Image.fromarray(merged_rgba, mode="RGBA")
        thumb_img.thumbnail((256, 256), Image.Resampling.LANCZOS)
        thumb_buf = io.BytesIO()
        thumb_img.save(thumb_buf, format="PNG", compress_level=6)

        xml_bytes = b'<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(
            root_el, encoding="utf-8"
        )

    tmp_ora = output_ora.with_suffix(output_ora.suffix + ".tmp")
    try:
        with zipfile.ZipFile(tmp_ora, mode="w", compression=zipfile.ZIP_STORED) as zf:
            zf.writestr("mimetype", b"image/openraster")
            zf.writestr("stack.xml", xml_bytes)
            zf.writestr("mergedimage.png", merged_buf.getvalue())
            zf.writestr("Thumbnails/thumbnail.png", thumb_buf.getvalue())
            for entry_name, png_bytes in data_entries:
                zf.writestr(entry_name, png_bytes)
        os.replace(tmp_ora, output_ora)
    except Exception:
        if tmp_ora.exists():
            tmp_ora.unlink()
        raise

    return warnings


def _is_pure_jxl_jpeg_scene(scene: SceneSpec) -> bool:
    """Return True when every variant maps directly to one full-canvas jxl-jpeg layer."""
    if scene.base_layer.codec != "jxl-jpeg" or scene.base_layer.mode != "opaque":
        return False
    full_bbox = BBox(0, 0, scene.canvas.width, scene.canvas.height)
    if scene.base_layer.bbox != full_bbox:
        return False
    if any(
        lyr.codec != "jxl-jpeg" or lyr.mode != "opaque" or lyr.bbox != full_bbox
        for lyr in scene.layers
    ):
        return False
    return all(len(v.layer_ids) <= 1 for v in scene.variants)


def _verify_jxl_jpeg_variant_payload(
    item: tuple[str, VariantSpec, LayerSpec, bytes],
) -> int:
    scene_id, variant, layer, payload = item
    pixels, _ = decode_layer_pixels(layer, payload, None, jxl_threads=1)
    export_arr = convert_canvas_to_export_mode(pixels, variant.export_mode)
    digest = compute_pixel_sha256(export_arr)
    if digest != variant.pixel_sha256:
        raise ValueError(
            f"SHA-256 mismatch in scene {scene_id} variant "
            f"{variant.variant_id} ({variant.relative_path}): "
            f"expected {variant.pixel_sha256}, got {digest}"
        )
    return 1


def _verify_scene_variant(
    scene: SceneSpec,
    base_rgba: np.ndarray,
    layer_map: dict[str, LayerSpec],
    decoded_layers: dict[str, CompactDecodedLayer],
    variant: VariantSpec,
) -> None:
    canvas = base_rgba.copy()
    canvas_u32 = canvas.view(np.uint32).ravel()
    ordered = sorted(
        (layer_map[lid] for lid in variant.layer_ids),
        key=lambda entry: entry.z_order,
    )
    for lyr in ordered:
        _apply_compact_layer_to_rgba(
            canvas, canvas_u32, lyr, decoded_layers[lyr.layer_id]
        )
    export_arr = convert_canvas_to_export_mode(canvas, variant.export_mode)
    digest = compute_pixel_sha256(export_arr)
    if digest != variant.pixel_sha256:
        raise ValueError(
            f"SHA-256 mismatch in scene {scene.scene_id} variant "
            f"{variant.variant_id} ({variant.relative_path}): "
            f"expected {variant.pixel_sha256}, got {digest}"
        )


def _verify_small_scene_payloads(
    item: tuple[
        SceneSpec,
        tuple[bytes, bytes | None],
        list[tuple[LayerSpec, bytes, bytes | None]],
    ],
) -> int:
    scene, (base_payload, base_mask), raw_deltas = item
    base_pixels, _ = decode_layer_pixels(
        scene.base_layer, base_payload, base_mask, jxl_threads=1
    )
    canvas_dims = (scene.canvas.width, scene.canvas.height)
    base_rgba = expand_base_to_rgba(base_pixels)

    decoded_layers = {
        lyr.layer_id: decode_layer_compact(
            lyr, payload, mask_bytes, canvas_dims, jxl_threads=1
        )
        for lyr, payload, mask_bytes in raw_deltas
    }
    layer_map = scene.layer_map()
    for variant in scene.variants:
        _verify_scene_variant(scene, base_rgba, layer_map, decoded_layers, variant)
    return len(scene.variants)


@dataclass(frozen=True, slots=True)
class _SceneEncodeCallbacks:
    on_factorize: Callable[[float], None] | None = None
    on_layer: Callable[[int, int], None] | None = None


def _try_encode_scene_jxl_jpeg(
    scene: FactorizedScene,
    config: PackConfig,
    on_layer: Callable[[int, int], None] | None = None,
) -> tuple[_EncodedLayerResult, list[_EncodedLayerResult], tuple[tuple[str, ...], ...]] | None:
    """Transcode an all-JPEG scene into lossless opaque ``jxl-jpeg`` layers.

    Variant 0 becomes ``base_layer`` and variants 1..N-1 become full-canvas opaque
    residual layers so zero duplicate storage occurs while preserving inferred controls.
    Returns None if any variant cannot be transcoded losslessly without expansion.
    """
    variants = scene.variants
    num_variants = len(variants)
    if num_variants == 0:
        return None

    width, height = scene.canvas.width, scene.canvas.height
    full_bbox = BBox(0, 0, width, height)
    pixel_count = width * height
    scene_id = scene.scene_id
    all_var_tuple = tuple(range(num_variants))

    pool_workers, nested_threads = _resolve_encode_worker_budget(config, num_variants)
    use_pool = num_variants > 1 and pool_workers > 1
    jxl_threads = (
        nested_threads
        if use_pool
        else (config.zstd_workers if config.zstd_workers > 0 else 0)
    )

    def _transcode_one(v_idx: int) -> _EncodedLayerResult | None:
        raw_jpg = variants[v_idx].abs_path.read_bytes()
        jxl_bytes = try_encode_jxl_jpeg(raw_jpg, numthreads=jxl_threads)
        if jxl_bytes is None:
            return None
        if v_idx == 0:
            lid = f"{scene_id}_base"
            role: str = "base"
            z_ord = -1
            sup = all_var_tuple
        else:
            lid = f"{scene_id}_L{v_idx:04d}"
            role = "residual"
            z_ord = v_idx - 1
            sup = (v_idx,)
        spec = LayerSpec(
            layer_id=lid,
            layer_type="copy",
            role=role,  # type: ignore[arg-type]
            codec="jxl-jpeg",
            mode="opaque",
            path=f"layers/{lid}.jxl",
            mask_path=None,
            bbox=full_bbox,
            z_order=z_ord,
            pixel_count=pixel_count,
            compressed_bytes=len(jxl_bytes),
            support_variants=sup,
        )
        return _EncodedLayerResult(spec=spec, payload=jxl_bytes, mask_payload=None)

    results: list[_EncodedLayerResult | None] = [None] * num_variants
    if not use_pool:
        for v_idx in range(num_variants):
            res = _transcode_one(v_idx)
            if res is None:
                return None
            results[v_idx] = res
            if on_layer is not None:
                on_layer(v_idx + 1, num_variants)
    else:
        if on_layer is not None:
            on_layer(0, num_variants)
        done_count = 0
        with ThreadPoolExecutor(max_workers=pool_workers) as pool:
            fut_to_idx = {
                pool.submit(_transcode_one, v_idx): v_idx
                for v_idx in range(num_variants)
            }
            for fut in as_completed(fut_to_idx):
                v_idx = fut_to_idx[fut]
                res = fut.result()
                results[v_idx] = res
                done_count += 1
                if on_layer is not None:
                    on_layer(done_count, num_variants)
        if any(item is None for item in results):
            return None

    encoded_all = [item for item in results if item is not None]
    variant_layer_ids = tuple(
        () if v_idx == 0 else (encoded_all[v_idx].spec.layer_id,)
        for v_idx in range(num_variants)
    )
    return encoded_all[0], encoded_all[1:], variant_layer_ids


@dataclass(frozen=True, slots=True)
class _SceneWorkItem:
    scene_idx: int
    scene_input: SceneInput
    pre_scan: SceneScanResult | None


def _encode_factorized_scene(
    work: _SceneWorkItem,
    factorized: FactorizedScene,
    config: PackConfig,
    on_layer: Callable[[int, int], None] | None = None,
) -> _EncodedSceneBundle:
    """Encode an already-factorized scene into compressed layers and metadata."""
    from packng.analyzer import factorize_scene

    all_jpeg = bool(factorized.variants) and all(
        v.source_format.upper() == "JPEG" for v in factorized.variants
    )
    variant_layer_ids = factorized.variant_layer_ids
    encoded_base: _EncodedLayerResult | None = None
    encoded_deltas: list[_EncodedLayerResult] = []

    if config.jpeg_transcode and all_jpeg:
        source_jpg_bytes = sum(v.file_size for v in factorized.variants)
        # Count full bbox area for dense patches (>= 33% fill, e.g. Swiss-cheese JPEG
        # residuals) and active pixel_count for sparse combinatorial patches.
        raw_layer_bytes = (
            factorized.base_patch.bbox.area
            + sum(
                p.bbox.area if p.pixel_count * 3 >= p.bbox.area else p.pixel_count
                for p in factorized.delta_patches
            )
        ) * factorized.canvas.storage_channels
        if (
            factorized.prefer_jxl_jpeg
            or len(factorized.variants) == 1
            or raw_layer_bytes > source_jpg_bytes * _JXL_JPEG_RAW_BLOAT_RATIO
        ):
            jxl_res = _try_encode_scene_jxl_jpeg(
                factorized, config, on_layer=on_layer
            )
            if jxl_res is not None:
                encoded_base, encoded_deltas, variant_layer_ids = jxl_res
            elif factorized.prefer_jxl_jpeg:
                # Libjxl declined transcoding; run full-res pixel factorization.
                factorized = factorize_scene(
                    work.scene_input,
                    f"S{work.scene_idx:03d}",
                    replace(config, jpeg_transcode=False),
                    pre_scan=work.pre_scan,
                )
                variant_layer_ids = factorized.variant_layer_ids

    if encoded_base is None:
        encoded_base, encoded_deltas = _encode_scene_layers(
            factorized, config, on_layer=on_layer
        )
        if config.jpeg_transcode and all_jpeg and len(factorized.variants) > 1:
            source_jpg_bytes = sum(v.file_size for v in factorized.variants)
            encoded_bytes = encoded_base.spec.compressed_bytes + sum(
                d.spec.compressed_bytes for d in encoded_deltas
            )
            if encoded_bytes >= source_jpg_bytes:
                jxl_res = _try_encode_scene_jxl_jpeg(factorized, config)
                if jxl_res is not None:
                    jxl_base, jxl_deltas, jxl_vids = jxl_res
                    jxl_bytes = jxl_base.spec.compressed_bytes + sum(
                        d.spec.compressed_bytes for d in jxl_deltas
                    )
                    if jxl_bytes < encoded_bytes:
                        encoded_base = jxl_base
                        encoded_deltas = jxl_deltas
                        variant_layer_ids = jxl_vids

    thumb_bytes = (
        _build_thumbnail_bytes(factorized)
        if work.scene_idx == 0 and config.include_thumbnail
        else None
    )
    return _EncodedSceneBundle(
        scene_id=factorized.scene_id,
        label=factorized.label,
        canvas=factorized.canvas,
        encoded_base=encoded_base,
        encoded_deltas=tuple(encoded_deltas),
        variants=factorized.variants,
        variant_layer_ids=variant_layer_ids,
        controls=factorized.controls,
        thumb_bytes=thumb_bytes,
    )


def _factorize_and_encode_scene(
    scene_idx: int,
    scene_input: SceneInput,
    pre_scan: SceneScanResult | None,
    config: PackConfig,
    callbacks: _SceneEncodeCallbacks | None = None,
) -> _EncodedSceneBundle:
    from packng.analyzer import factorize_scene

    scene_id = f"S{scene_idx:03d}"
    on_factorize = callbacks.on_factorize if callbacks is not None else None
    on_layer = callbacks.on_layer if callbacks is not None else None
    factorized = factorize_scene(
        scene_input,
        scene_id,
        config,
        pre_scan=pre_scan,
        on_progress=on_factorize,
    )
    return _encode_factorized_scene(
        _SceneWorkItem(scene_idx=scene_idx, scene_input=scene_input, pre_scan=pre_scan),
        factorized,
        config,
        on_layer=on_layer,
    )


def _resolve_encode_worker_budget(
    config: PackConfig, task_count: int
) -> tuple[int, int]:
    """Split available CPU threads between concurrent tasks and per-task codec workers.

    Caps concurrent high-level Zstd (level >= 10) and JXL tasks at 8 to bound peak
    encoder RAM, while distributing remaining CPU threads to each task's internal
    codec worker pool so high-core CPUs stay saturated on large canvases.
    """
    total_workers = (
        config.max_workers
        if config.max_workers is not None
        else max(1, min(16, os.cpu_count() or 1))
    )
    high_mem_codec = (
        config.codec == "zstd-filtered" and config.compression_level >= 10
    ) or config.codec == "jxl-lossless"
    pool_cap = 8 if high_mem_codec else total_workers
    pool_workers = max(1, min(pool_cap, total_workers, max(1, task_count)))
    nested_threads = max(1, total_workers // pool_workers)
    return pool_workers, nested_threads


def _encode_scene_layers(
    scene: FactorizedScene,
    config: PackConfig,
    on_layer: Callable[[int, int], None] | None = None,
) -> tuple[_EncodedLayerResult, list[_EncodedLayerResult]]:
    all_patches: list[RawLayerPatch] = [scene.base_patch, *scene.delta_patches]
    total_layers = len(all_patches)
    pool_workers, nested_threads = _resolve_encode_worker_budget(config, total_layers)
    use_pool = total_layers > 1 and pool_workers > 1
    if use_pool:
        layer_zstd_workers = (
            min(config.zstd_workers, nested_threads)
            if config.zstd_workers > 0
            else nested_threads
        )
        jxl_threads = nested_threads
    else:
        layer_zstd_workers = config.zstd_workers
        jxl_threads = config.zstd_workers if config.zstd_workers > 0 else 0
    zstd_opts = ZstfEncodeOptions(
        level=config.compression_level,
        workers=layer_zstd_workers,
    )
    png_level = max(0, min(9, config.compression_level))
    jxl_effort = resolved_jxl_effort(config.compression_level)

    def _encode_one(patch: RawLayerPatch) -> _EncodedLayerResult:
        if config.codec == "zstd-filtered":
            payload = encode_zstf(patch.pixels, patch.mask, options=zstd_opts)
            mask_bytes: bytes | None = None
            mode_str: str = "opaque" if patch.mask is None else "masked_copy"
            ext = "zstf"
        elif config.codec == "jxl-lossless":
            payload, mask_bytes, mode_str = encode_jxl_layer(
                patch.pixels,
                patch.mask,
                effort=jxl_effort,
                numthreads=jxl_threads,
            )
            ext = "jxl"
        else:
            payload, mask_bytes, mode_str = encode_png_layer(
                patch.pixels, patch.mask, compress_level=png_level
            )
            ext = "png"

        path = f"layers/{patch.layer_id}.{ext}"
        mask_path = (
            f"layers/{patch.layer_id}.mask.{ext}" if mask_bytes is not None else None
        )
        total_bytes = len(payload) + (len(mask_bytes) if mask_bytes is not None else 0)
        spec = LayerSpec(
            layer_id=patch.layer_id,
            layer_type="copy",
            role=patch.role,
            codec=config.codec,
            mode=mode_str,  # type: ignore[arg-type]
            path=path,
            mask_path=mask_path,
            bbox=patch.bbox,
            z_order=patch.z_order,
            pixel_count=patch.pixel_count,
            compressed_bytes=total_bytes,
            support_variants=patch.support_variants,
        )
        return _EncodedLayerResult(spec=spec, payload=payload, mask_payload=mask_bytes)

    if not use_pool:
        encoded: list[_EncodedLayerResult] = []
        for idx, patch in enumerate(all_patches, start=1):
            encoded.append(_encode_one(patch))
            if on_layer is not None:
                on_layer(idx, total_layers)
        return encoded[0], encoded[1:]

    # Longest-processing-time-first ordering encodes base + deltas concurrently
    # while bounding concurrent high-level Zstd/JXL contexts to <= 8.
    order = sorted(
        range(total_layers),
        key=lambda i: all_patches[i].bbox.area,
        reverse=True,
    )
    encoded_opt: list[_EncodedLayerResult | None] = [None] * total_layers
    if on_layer is None:
        ordered_patches = [all_patches[i] for i in order]
        with ThreadPoolExecutor(max_workers=pool_workers) as pool:
            ordered_results = list(pool.map(_encode_one, ordered_patches))
        for orig_idx, res in zip(order, ordered_results):
            encoded_opt[orig_idx] = res
    else:
        on_layer(0, total_layers)
        done_count = 0
        with ThreadPoolExecutor(max_workers=pool_workers) as pool:
            fut_to_orig = {
                pool.submit(_encode_one, all_patches[orig_idx]): orig_idx
                for orig_idx in order
            }
            for fut in as_completed(fut_to_orig):
                orig_idx = fut_to_orig[fut]
                encoded_opt[orig_idx] = fut.result()
                done_count += 1
                on_layer(done_count, total_layers)
    encoded_all = [res for res in encoded_opt if res is not None]
    return encoded_all[0], encoded_all[1:]


def _build_thumbnail_bytes(scene: FactorizedScene) -> bytes:
    default_idx = infer_default_variant_index(
        scene.controls, len(scene.variant_layer_ids)
    )
    variant_idx = default_idx if default_idx is not None else 0
    canvas = scene.base_patch.pixels.copy()
    patch_map = {p.layer_id: p for p in scene.delta_patches}
    ordered_patches = sorted(
        (patch_map[lid] for lid in scene.variant_layer_ids[variant_idx]),
        key=lambda item: item.z_order,
    )
    for patch in ordered_patches:
        bbox = patch.bbox
        region = canvas[bbox.y : bbox.y + bbox.height, bbox.x : bbox.x + bbox.width]
        if patch.mask is None:
            region[:, :, :] = patch.pixels
        else:
            cv2.copyTo(patch.pixels, patch.mask.view(np.uint8), region)
    return encode_preview_thumbnail(canvas)


def _patch_to_ora_rgba(
    patch: np.ndarray,
    mask: np.ndarray | None,
    layer: LayerSpec,
    warnings: list[str],
) -> np.ndarray:
    rgba = convert_canvas_to_export_mode(patch, "RGBA").copy()
    if mask is not None:
        if patch.shape[2] == 4 and bool(np.any(patch[:, :, 3][mask] < 255)):
            warnings.append(
                f"Layer {layer.layer_id} modifies semi-transparent/erased alpha pixels; "
                f"OpenRaster SRC_OVER blending may not reproduce those pixels bit-identically."
            )
        rgba[~mask] = 0
    return rgba
