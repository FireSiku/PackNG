"""Multi-scene partitioning, pixel-partition factorization, and UI group inference."""

from __future__ import annotations

import heapq
import logging
import os
import re
import tempfile
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

import cv2
import networkx as nx
import numpy as np
from PIL import Image

from packng.cache import ByteLRU
from packng.io_image import (
    DiscoveredImage,
    LoadedImage,
    RawMetadata,
    load_image,
    load_image_pixels_only,
    natural_sort_key,
)
from packng.models import (
    BBox,
    CanvasSpec,
    ControlGroup,
    CuratedDuplicate,
    DedupeReason,
    ExportMode,
    LayerRole,
    PackConfig,
    PackProgress,
    ProgressMonitor,
    TraitOption,
    find_dependent_group_ids,
)

logger = logging.getLogger(__name__)

_TOKEN_SPLIT_RE = re.compile(r"[\s_\-\(\)\[\]\{\}\.]+")
_GRID_CELL: int = 32
_MAX_GRID_SPLIT_BOXES: int = 12
_MIN_SPLIT_SAVING_PX: int = 400_000
_MAX_SPLIT_AREA_RATIO: float = 0.6
_MAX_RAW_GRID_ISLANDS: int = 64
_CHUNK_PIXELS: int = 16_384
_LOSSLESS_SOURCE_FORMATS: frozenset[str] = frozenset({"PNG", "BMP", "TIFF", "TIF"})
_DEDUPE_THUMB_SIZE: int = 256
_DEDUPE_THUMB_BLOCK: int = 8
_DEDUPE_VERIFY_BLOCK: int = 16
_DEDUPE_SCREEN_MAX_SIGNED_BLK: float = 14.0
_DEDUPE_SCREEN_MAX_MAE: float = 6.0
_DEDUPE_MAX_GLOBAL_MAE: float = 4.0
_DEDUPE_MAX_ABS_BLOCK: float = 18.0
_DEDUPE_MAX_SIGNED_BLOCK: float = 8.0
_DEDUPE_MAX_ASPECT_REL_DIFF: float = 0.02
_DEDUPE_MIN_LOSSY_DIM: int = 128
_DEDUPE_COARSE_GRID: int = 16
_WITNESS_MERGE_MIN_PIXEL_RATIO: float = 0.15
_JXL_FASTPATH_MAX_EDGE: int = 1024
_JXL_FASTPATH_MAX_CAPTURE_VARIANTS: int = 64
_JXL_FASTPATH_BASE_L1_RATIO: float = 1.50
_JXL_FASTPATH_EC_MIN_FRAC: float = 0.45
_JXL_FASTPATH_EC_L1_RATIO: float = 0.90
_JPEG_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg"})
# Exact Holder upper bound on 16x16x3 squared L2 distance for any pair passing
# _thumbs_pass_dedupe_screen (covers both RGB and mixed RGBA with safety margin).
_DEDUPE_COARSE_MAX_DIST2: float = (
    (4.0 * _DEDUPE_SCREEN_MAX_SIGNED_BLK)
    * ((4.0 / 3.0) * _DEDUPE_SCREEN_MAX_MAE)
    * (_DEDUPE_COARSE_GRID * _DEDUPE_COARSE_GRID * 3)
    * 1.05
)
_SCENE_EXTREME_WHITE: int = 250
_SCENE_EXTREME_BLACK: int = 5
_SCENE_GRAD_ORI_SIZE: int = 128
_SCENE_GRAD_ORI_FLOOR: float = 2.0
_SCENE_GRAD_ORI_THRESHOLD: float = 0.28
_SCENE_HIGH_EDGE_THRESHOLD: float = 0.75
_SCENE_HIGH_ORI_THRESHOLD: float = 0.65
_SCENE_AFFINE_MIN_INLIERS: float = 0.45
_SCENE_AFFINE_MIN_CORR: float = 0.95
_SCENE_AFFINE_MAX_RESIDUAL: float = 4.0
_MAX_OCCLUSION_EVIDENCE_KEYS: int = 50_000
_OCCLUSION_NOISE_MIN_COUNT: int = 4
_MIN_SINGLETON_OCCLUSION_PX: int = 16
_MAX_SING_OCCLUSION_RATIO: float = 1.25
_STORY_MIN_RESIDUAL_PX: int = 1_024
_STORY_MIN_CANVAS_RATIO: float = 0.02
_STORY_BIMODAL_RATIO: int = 4
_STORY_OVERLAP_MAX_RATIO: float = 0.25
STORY_GROUP_LABEL: str = "Story / Overlay"
_ItemT = TypeVar("_ItemT")
_ResT = TypeVar("_ResT")


def _iter_parallel_bounded(
    items: Sequence[_ItemT],
    worker_fn: Callable[[_ItemT], _ResT],
    max_workers: int,
) -> Iterator[_ResT]:
    """Run worker_fn over items with at most max_workers futures in flight."""
    if not items:
        return
    if max_workers <= 1 or len(items) == 1:
        for item in items:
            yield worker_fn(item)
        return
    in_flight_cap = min(max_workers, len(items))
    pending = iter(items)
    in_flight: set[Future[_ResT]] = set()
    with ThreadPoolExecutor(max_workers=in_flight_cap) as pool:
        for _ in range(in_flight_cap):
            in_flight.add(pool.submit(worker_fn, next(pending)))
        while in_flight:
            done, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
            for fut in done:
                result = fut.result()
                try:
                    next_item = next(pending)
                except StopIteration:
                    pass
                else:
                    in_flight.add(pool.submit(worker_fn, next_item))
                yield result


@dataclass(frozen=True, slots=True)
class SceneInput:
    """Group of same-resolution images assigned to a single root scene."""

    scene_index: int
    label: str
    width: int
    height: int
    images: tuple[DiscoveredImage, ...]


@dataclass(frozen=True, slots=True)
class ScannedVariantInfo:
    """Per-variant metadata collected during Pass 1 without retaining pixels."""

    variant_id: int
    abs_path: Path
    relative_path: str
    source_format: str
    export_mode: ExportMode
    pixel_sha256: str
    mtime_ns: int
    file_size: int
    raw_metadata: RawMetadata
    fast_png_bgr: bool = False


@dataclass(slots=True)
class SceneScanResult:
    """Output of Pass 1 streaming scan for one scene."""

    scene_input: SceneInput
    storage_channels: int
    ever_changed: np.ndarray
    reference_canvas: np.ndarray
    variants: tuple[ScannedVariantInfo, ...]
    downsampled_frames: tuple[np.ndarray, ...] | None = None


@dataclass(slots=True)
class ActiveMatrix:
    """Sparse (N, M) uint32 matrix of active pixels backed by RAM or memmap."""

    data: np.ndarray
    ever_changed_ys: np.ndarray
    ever_changed_xs: np.ndarray
    used_memmap: bool
    _temp_dir: tempfile.TemporaryDirectory[str] | None = None

    def close(self) -> None:
        """Release any temporary memmap backing file."""
        if self._temp_dir is not None:
            self.data = np.empty((0, 0), dtype=np.uint32)
            self._temp_dir.cleanup()
            self._temp_dir = None


@dataclass(slots=True)
class _CompactRunStore:
    cols: np.ndarray
    vals: np.ndarray
    mask_ids: np.ndarray
    id_to_mask: list[int]


@dataclass(slots=True)
class SupportDecomposition:
    """Medoid, tie-broken modal base, and exact support-bitmask pixel counts."""

    medoid_index: int
    base_active: np.ndarray
    mask_counts: dict[int, int]
    total_nonbase_states: int
    run_store: _CompactRunStore | None = None


@dataclass(slots=True)
class RawLayerPatch:
    """In-memory rasterized layer patch ready for codec encoding."""

    layer_id: str
    role: LayerRole
    z_order: int
    bbox: BBox
    pixels: np.ndarray
    mask: np.ndarray | None
    pixel_count: int
    support_variants: tuple[int, ...]


@dataclass(slots=True)
class FactorizedScene:
    """Fully factorized scene with base canvas, delta patches, and UI controls."""

    scene_id: str
    label: str
    canvas: CanvasSpec
    base_patch: RawLayerPatch
    delta_patches: tuple[RawLayerPatch, ...]
    variants: tuple[ScannedVariantInfo, ...]
    variant_layer_ids: tuple[tuple[str, ...], ...]
    controls: tuple[ControlGroup, ...]
    prefer_jxl_jpeg: bool = False


@dataclass(frozen=True, slots=True)
class _SceneFingerprint:
    grid_rgb: np.ndarray
    textured_mask: np.ndarray
    edge_vec: np.ndarray
    grad_ori_vec: np.ndarray


@dataclass(slots=True)
class _CuratedScanRecord:
    entry: DiscoveredImage
    info: ScannedVariantInfo
    is_opaque: bool
    fingerprint: _SceneFingerprint
    thumb_256: np.ndarray


@dataclass(slots=True)
class _ScannedResBucket:
    width: int
    height: int
    records: list[_CuratedScanRecord]
    ref_path: Path
    ref_pixels: np.ndarray | None
    ever_changed: np.ndarray | None
    had_non_exact_drop: bool = False


def _top_level_subfolder(relative_path: str) -> str:
    """Return the first path component of a relative POSIX path, or '' for root files."""
    norm = relative_path.replace("\\", "/")
    return norm.split("/", 1)[0] if "/" in norm else ""


def curate_and_partition_scenes(
    discovered: list[DiscoveredImage],
    config: PackConfig,
    monitor: ProgressMonitor | None = None,
) -> tuple[list[tuple[SceneInput, SceneScanResult | None]], tuple[CuratedDuplicate, ...]]:
    """Curate duplicate inputs and partition surviving images into scenes in one pass.

    Removes exact pixel duplicates, same-resolution lossy re-encodes (keeping the
    lossless or higher-bitrate copy), and lower-resolution downscaled copies whose
    matching higher-resolution variant is present, while reusing Pass 1 decodes so
    no redundant full-image decoding occurs on clean sets.

    Args:
        discovered: Naturally sorted list of DiscoveredImage entries.
        config: PackConfig controlling deduplication and scene splitting.
        monitor: Optional ProgressMonitor for dual-bar progress and cancellation.

    Returns:
        Tuple of (list of (SceneInput, optional precomputed SceneScanResult) pairs,
        tuple of CuratedDuplicate records describing every omitted input).
    """
    if monitor is not None:
        monitor.check_cancelled()
    any_dedupe = (
        config.dedupe_exact
        or config.dedupe_lower_res
        or config.dedupe_lossy_reencodes
    )
    if not any_dedupe or len(discovered) <= 1:
        return partition_and_scan_scenes(discovered, config, monitor=monitor), ()

    total_imgs = len(discovered)
    scanned_imgs = 0

    def _emit_scan(done_imgs: int, msg: str) -> None:
        if monitor is None:
            return
        frac = min(1.0, done_imgs / max(1, total_imgs))
        monitor.emit(
            PackProgress(
                overall_done=30 + int(frac * 170),
                overall_total=1000,
                step_done=done_imgs,
                step_total=total_imgs,
                phase="Scanning & Curating",
                message=msg,
            )
        )

    res_groups: dict[tuple[int, int], list[DiscoveredImage]] = defaultdict(list)
    res_order: list[tuple[int, int]] = []
    for item in discovered:
        res_key = (item.width, item.height)
        if res_key not in res_groups:
            res_order.append(res_key)
        res_groups[res_key].append(item)

    scanned_buckets: dict[tuple[int, int], _ScannedResBucket] = {}
    curated: list[CuratedDuplicate] = []
    scan_ram_cap = min(
        1024 * 1024 * 1024, max(64 * 1024 * 1024, config.ram_budget_bytes // 2)
    )
    dedupe_cache_bytes = min(
        256 * 1024 * 1024, max(32 * 1024 * 1024, config.ram_budget_bytes // 4)
    )
    retained_scan_bytes = 0

    _emit_scan(0, f"Scanning images (0/{total_imgs})...")

    singleton_keys = [rk for rk in res_order if len(res_groups[rk]) == 1]
    if singleton_keys:
        s_workers = _resolve_io_workers(config.max_workers, len(singleton_keys))

        def _scan_singleton_key(
            rk: tuple[int, int],
        ) -> tuple[tuple[int, int], _ScannedResBucket]:
            return rk, _scan_singleton_bucket(res_groups[rk][0])

        for rk, bucket in _iter_parallel_bounded(
            singleton_keys, _scan_singleton_key, s_workers
        ):
            scanned_buckets[rk] = bucket
            scanned_imgs += 1
            _emit_scan(
                scanned_imgs, f"Scanning images ({scanned_imgs}/{total_imgs})..."
            )

    small_multi_jobs: list[tuple[tuple[int, int], list[DiscoveredImage], bool]] = []
    large_multi_keys: list[tuple[int, int]] = []
    for res_key in res_order:
        count_k = len(res_groups[res_key])
        if count_k <= 1:
            continue
        if count_k <= 4:
            items = sorted(
                res_groups[res_key],
                key=lambda entry: natural_sort_key(entry.relative_path),
            )
            est_bytes = res_key[0] * res_key[1] * 5
            retain_canvas = retained_scan_bytes + est_bytes <= scan_ram_cap
            if retain_canvas:
                retained_scan_bytes += est_bytes
            small_multi_jobs.append((res_key, items, retain_canvas))
        else:
            large_multi_keys.append(res_key)

    if small_multi_jobs:
        sm_workers = _resolve_io_workers(config.max_workers, len(small_multi_jobs))

        def _scan_small_multi_job(
            job: tuple[tuple[int, int], list[DiscoveredImage], bool],
        ) -> tuple[tuple[int, int], _ScannedResBucket]:
            rk, items, retain = job
            return rk, _scan_resolution_bucket(
                items, max_workers=1, retain_canvas=retain
            )

        for res_key, bucket in _iter_parallel_bounded(
            small_multi_jobs, _scan_small_multi_job, sm_workers
        ):
            if monitor is not None:
                monitor.check_cancelled()
            scanned_imgs += len(bucket.records)
            _emit_scan(
                scanned_imgs, f"Scanning images ({scanned_imgs}/{total_imgs})..."
            )
            if config.dedupe_exact and len(bucket.records) > 1:
                _curate_exact_duplicates_in_bucket(bucket, curated)
            if config.dedupe_lossy_reencodes and len(bucket.records) > 1:
                _curate_lossy_reencodes_in_bucket(
                    bucket, curated, max_cache_bytes=dedupe_cache_bytes
                )
            scanned_buckets[res_key] = bucket

    def _on_bucket_scan_batch(delta: int) -> None:
        nonlocal scanned_imgs
        scanned_imgs += delta
        _emit_scan(scanned_imgs, f"Scanning images ({scanned_imgs}/{total_imgs})...")

    scan_batch_cb = _on_bucket_scan_batch if monitor is not None else None

    for res_key in large_multi_keys:
        if monitor is not None:
            monitor.check_cancelled()
        items = sorted(
            res_groups[res_key], key=lambda entry: natural_sort_key(entry.relative_path)
        )
        est_bytes = res_key[0] * res_key[1] * 5
        retain_canvas = retained_scan_bytes + est_bytes <= scan_ram_cap
        bucket = _scan_resolution_bucket(
            items,
            config.max_workers,
            retain_canvas=retain_canvas,
            on_batch=scan_batch_cb,
        )
        if scan_batch_cb is None:
            scanned_imgs += len(items)
        if retain_canvas:
            retained_scan_bytes += est_bytes
        if config.dedupe_exact and len(bucket.records) > 1:
            _curate_exact_duplicates_in_bucket(bucket, curated)
        if config.dedupe_lossy_reencodes and len(bucket.records) > 1:
            if len(bucket.records) >= 32:
                _emit_scan(
                    scanned_imgs,
                    f"Checking duplicates ({res_key[0]}x{res_key[1]}, {len(bucket.records)} images)...",
                )
            _curate_lossy_reencodes_in_bucket(
                bucket, curated, max_cache_bytes=dedupe_cache_bytes
            )
        scanned_buckets[res_key] = bucket

    if config.dedupe_lower_res and len(res_order) > 1:
        def _on_lower_res_bucket(done_b: int, total_b: int) -> None:
            if monitor is None:
                return
            frac = min(1.0, done_b / max(1, total_b))
            monitor.emit(
                PackProgress(
                    overall_done=200 + int(frac * 10),
                    overall_total=1000,
                    step_done=done_b,
                    step_total=total_b,
                    phase="Scanning & Curating",
                    message=f"Checking lower-resolution duplicates ({done_b}/{total_b})...",
                )
            )

        _curate_lower_res_buckets(
            scanned_buckets,
            curated,
            on_progress=_on_lower_res_bucket if monitor is not None else None,
            max_cache_bytes=dedupe_cache_bytes,
        )

    curated.sort(key=lambda rec: natural_sort_key(rec.skipped_path))

    # Regroup surviving records by (folder_key, width, height) honoring split_subfolders
    folder_buckets: dict[tuple[str, int, int], list[_CuratedScanRecord]] = defaultdict(list)
    folder_order: list[tuple[str, int, int]] = []
    for res_key in res_order:
        bucket = scanned_buckets[res_key]
        for rec in bucket.records:
            folder_key = (
                _top_level_subfolder(rec.entry.relative_path)
                if config.split_subfolders
                else ""
            )
            fkey = (folder_key, bucket.width, bucket.height)
            if fkey not in folder_buckets:
                folder_order.append(fkey)
            folder_buckets[fkey].append(rec)

    pending: list[
        tuple[
            str,
            list[_CuratedScanRecord],
            _ScannedResBucket,
            bool,
        ]
    ] = []
    total_cluster_imgs = max(1, sum(len(folder_buckets[fk]) for fk in folder_order))
    clustered_imgs = 0

    def _emit_cluster(done_imgs: int, msg: str) -> None:
        if monitor is None:
            return
        frac = min(1.0, done_imgs / total_cluster_imgs)
        monitor.emit(
            PackProgress(
                overall_done=210 + int(frac * 75),
                overall_total=1000,
                step_done=done_imgs,
                step_total=total_cluster_imgs,
                phase="Partitioning Scenes",
                message=msg,
            )
        )

    _emit_cluster(0, f"Clustering images (0/{total_cluster_imgs})...")
    for fkey in folder_order:
        folder_key, width, height = fkey
        recs = sorted(
            folder_buckets[fkey],
            key=lambda r: natural_sort_key(r.entry.relative_path),
        )
        orig_bucket = scanned_buckets[(width, height)]
        bucket_size = len(recs)
        if config.auto_split_scenes and bucket_size > 1:
            base_imgs = clustered_imgs

            def _on_cluster_frac(
                frac: float,
                start_imgs: int = base_imgs,
                size: int = bucket_size,
            ) -> None:
                done_now = min(total_cluster_imgs, start_imgs + int(frac * size))
                _emit_cluster(
                    done_now,
                    f"Clustering images ({done_now}/{total_cluster_imgs})...",
                )

            idx_groups = _cluster_fingerprints(
                [r.fingerprint for r in recs],
                config,
                on_progress=_on_cluster_frac if monitor is not None else None,
            )
            for grp in idx_groups:
                sub_recs = [recs[i] for i in grp]
                can_reuse = (
                    len(idx_groups) == 1
                    and not config.split_subfolders
                    and not orig_bucket.had_non_exact_drop
                    and sub_recs[0].entry.abs_path == orig_bucket.ref_path
                )
                pending.append((folder_key, sub_recs, orig_bucket, can_reuse))
        else:
            can_reuse = (
                not config.split_subfolders
                and not orig_bucket.had_non_exact_drop
                and recs[0].entry.abs_path == orig_bucket.ref_path
            )
            pending.append((folder_key, recs, orig_bucket, can_reuse))
        clustered_imgs += bucket_size
        _emit_cluster(
            clustered_imgs,
            f"Clustering images ({clustered_imgs}/{total_cluster_imgs})...",
        )

    _emit_cluster(total_cluster_imgs, f"Partitioned into {len(pending)} scene(s)")

    labels = _assign_scene_labels(
        [(folder_key, [r.entry for r in recs]) for folder_key, recs, _, _ in pending]
    )

    prep_flags: list[bool] = []
    sim_bytes = 0
    for _, recs, orig_bucket, can_reuse in pending:
        est_bytes = orig_bucket.width * orig_bucket.height * 5
        if (
            can_reuse
            and orig_bucket.ref_pixels is not None
            and orig_bucket.ever_changed is not None
        ):
            sim_bytes += est_bytes
            prep_flags.append(False)
        elif len(recs) == 1:
            prep_flags.append(False)
        elif sim_bytes + est_bytes <= scan_ram_cap:
            sim_bytes += est_bytes
            prep_flags.append(True)
        else:
            prep_flags.append(False)
    prep_total = sum(prep_flags)
    prep_done = 0

    def _emit_prepare(done_p: int, msg: str) -> None:
        if monitor is None or prep_total <= 0:
            return
        frac = min(1.0, done_p / prep_total)
        monitor.emit(
            PackProgress(
                overall_done=285 + int(frac * 35),
                overall_total=1000,
                step_done=done_p,
                step_total=prep_total,
                phase="Preparing Scenes",
                message=msg,
            )
        )

    results: list[tuple[SceneInput, SceneScanResult | None]] = []
    result_scan_bytes = 0
    for idx, ((_, recs, orig_bucket, can_reuse), label) in enumerate(
        zip(pending, labels)
    ):
        entries = [r.entry for r in recs]
        scene_in = SceneInput(
            scene_index=idx,
            label=label,
            width=orig_bucket.width,
            height=orig_bucket.height,
            images=tuple(entries),
        )
        est_bytes = orig_bucket.width * orig_bucket.height * 5
        if (
            can_reuse
            and orig_bucket.ref_pixels is not None
            and orig_bucket.ever_changed is not None
        ):
            all_opaque = all(r.is_opaque for r in recs)
            storage_ch = 3 if all_opaque else 4
            ref_canvas = (
                np.ascontiguousarray(orig_bucket.ref_pixels[:, :, :3])
                if storage_ch == 3
                else _ensure_rgba(orig_bucket.ref_pixels)
            )
            reindexed = tuple(
                _reindex_scanned_info(v_idx, r.info) for v_idx, r in enumerate(recs)
            )
            scan_res: SceneScanResult | None = SceneScanResult(
                scene_input=scene_in,
                storage_channels=storage_ch,
                ever_changed=orig_bucket.ever_changed,
                reference_canvas=ref_canvas,
                variants=reindexed,
            )
            orig_bucket.ref_pixels = None
            orig_bucket.ever_changed = None
            result_scan_bytes += est_bytes
        elif len(recs) == 1:
            scan_res = None
        elif result_scan_bytes + est_bytes <= scan_ram_cap:
            _emit_prepare(
                prep_done,
                f"Preparing scene {prep_done + 1}/{prep_total} ({label})...",
            )
            info_lookup = {r.entry.abs_path: (r.info, r.is_opaque) for r in recs}
            scan_res = _scan_scene_with_pre_infos(
                scene_in, info_lookup, config.max_workers
            )
            result_scan_bytes += est_bytes
            prep_done += 1
            _emit_prepare(
                prep_done,
                f"Prepared {prep_done}/{prep_total} scene(s)",
            )
        else:
            scan_res = None
        results.append((scene_in, scan_res))

    if monitor is not None and prep_total == 0:
        monitor.emit(
            PackProgress(
                overall_done=320,
                overall_total=1000,
                step_done=total_cluster_imgs,
                step_total=total_cluster_imgs,
                phase="Partitioning Scenes",
                message=f"Partitioned into {len(pending)} scene(s)",
            )
        )

    return results, tuple(curated)


def partition_and_scan_scenes(
    discovered: list[DiscoveredImage],
    config: PackConfig,
    monitor: ProgressMonitor | None = None,
) -> list[tuple[SceneInput, SceneScanResult | None]]:
    """Partition images into scenes while reusing Pass 1 decodes when auto-splitting.

    Avoids decoding all N full-resolution images twice when auto_split_scenes is
    enabled by computing fingerprints, SHA-256 digests, metadata, and the initial
    active-pixel mask in a single streaming pass.

    Args:
        discovered: Naturally sorted list of DiscoveredImage entries.
        config: PackConfig controlling scene splitting and worker concurrency.
        monitor: Optional ProgressMonitor for dual-bar progress and cancellation.

    Returns:
        List of (SceneInput, optional precomputed SceneScanResult) pairs.
    """
    buckets, bucket_order = _group_resolution_buckets(discovered, config)

    pending: list[
        tuple[
            str,
            list[DiscoveredImage],
            tuple[int, np.ndarray, np.ndarray, tuple[ScannedVariantInfo, ...]] | None,
            dict[Path, tuple[ScannedVariantInfo, bool]] | None,
        ]
    ] = []
    total_imgs = max(1, len(discovered))
    done_imgs = 0

    def _emit_part(
        work_units: float, step_done: int, step_total: int, phase: str, msg: str
    ) -> None:
        if monitor is None:
            return
        frac = min(1.0, work_units / total_imgs)
        monitor.emit(
            PackProgress(
                overall_done=30 + int(frac * 255),
                overall_total=1000,
                step_done=step_done,
                step_total=step_total,
                phase=phase,
                message=msg,
            )
        )

    _emit_part(
        0.0,
        0,
        total_imgs,
        "Partitioning Scenes",
        f"Scanning images (0/{total_imgs})...",
    )

    for key in bucket_order:
        if monitor is not None:
            monitor.check_cancelled()
        folder_key, _, _ = key
        items = buckets[key]
        items.sort(key=lambda entry: natural_sort_key(entry.relative_path))
        bucket_size = len(items)
        if not config.auto_split_scenes or bucket_size <= 1:
            pending.append((folder_key, items, None, None))
            done_imgs += bucket_size
            _emit_part(
                float(done_imgs),
                done_imgs,
                total_imgs,
                "Partitioning Scenes",
                f"Scanning images ({done_imgs}/{total_imgs})...",
            )
            continue

        bucket_start = done_imgs
        bucket_scanned = 0

        def _on_scan_batch(
            delta: int,
            start_imgs: int = bucket_start,
            size: int = bucket_size,
        ) -> None:
            nonlocal bucket_scanned
            bucket_scanned += delta
            now = min(total_imgs, start_imgs + bucket_scanned)
            _emit_part(
                start_imgs + 0.7 * min(size, bucket_scanned),
                now,
                total_imgs,
                "Partitioning Scenes",
                f"Scanning images ({now}/{total_imgs})...",
            )

        def _on_cluster_frac(
            frac: float,
            start_imgs: int = bucket_start,
            size: int = bucket_size,
        ) -> None:
            now = min(total_imgs, start_imgs + int(frac * size))
            _emit_part(
                start_imgs + size * (0.7 + 0.3 * frac),
                now,
                total_imgs,
                "Partitioning Scenes",
                f"Clustering images ({now}/{total_imgs})...",
            )

        clustered = _cluster_and_scan_bucket(
            items,
            config,
            on_scan_batch=_on_scan_batch if monitor is not None else None,
            on_cluster_frac=_on_cluster_frac if monitor is not None else None,
        )
        for sub_items, full_scan_tuple, info_lookup in clustered:
            pending.append((folder_key, sub_items, full_scan_tuple, info_lookup))
        done_imgs += bucket_size
        _emit_part(
            float(done_imgs),
            done_imgs,
            total_imgs,
            "Partitioning Scenes",
            f"Clustering images ({done_imgs}/{total_imgs})...",
        )

    _emit_part(
        float(total_imgs),
        total_imgs,
        total_imgs,
        "Partitioning Scenes",
        f"Partitioned into {len(pending)} scene(s)",
    )

    labels = _assign_scene_labels(
        [(folder_key, items) for folder_key, items, _, _ in pending]
    )
    prep_total = sum(
        1
        for _, _, full_scan_tuple, info_lookup in pending
        if full_scan_tuple is None and info_lookup is not None
    )
    prep_done = 0

    def _emit_prepare(done_p: int, msg: str) -> None:
        if monitor is None or prep_total <= 0:
            return
        frac = min(1.0, done_p / prep_total)
        monitor.emit(
            PackProgress(
                overall_done=285 + int(frac * 35),
                overall_total=1000,
                step_done=done_p,
                step_total=prep_total,
                phase="Preparing Scenes",
                message=msg,
            )
        )

    results: list[tuple[SceneInput, SceneScanResult | None]] = []
    for idx, ((_, items, full_scan_tuple, info_lookup), label) in enumerate(
        zip(pending, labels)
    ):
        scene_in = SceneInput(
            scene_index=idx,
            label=label,
            width=items[0].width,
            height=items[0].height,
            images=tuple(items),
        )
        if full_scan_tuple is not None:
            storage_ch, ever_changed, ref_canvas, variants = full_scan_tuple
            scan_res: SceneScanResult | None = SceneScanResult(
                scene_input=scene_in,
                storage_channels=storage_ch,
                ever_changed=ever_changed,
                reference_canvas=ref_canvas,
                variants=variants,
            )
        elif info_lookup is not None:
            _emit_prepare(
                prep_done,
                f"Preparing scene {prep_done + 1}/{prep_total} ({label})...",
            )
            scan_res = _scan_scene_with_pre_infos(
                scene_in, info_lookup, config.max_workers
            )
            prep_done += 1
            _emit_prepare(prep_done, f"Prepared {prep_done}/{prep_total} scene(s)")
        else:
            scan_res = None
        results.append((scene_in, scan_res))

    if monitor is not None and prep_total == 0:
        monitor.emit(
            PackProgress(
                overall_done=320,
                overall_total=1000,
                step_done=total_imgs,
                step_total=total_imgs,
                phase="Partitioning Scenes",
                message=f"Partitioned into {len(pending)} scene(s)",
            )
        )
    return results


def _downsample_rgb_frame(pixels: np.ndarray, max_edge: int) -> np.ndarray:
    """Return a contiguous RGB frame resized to fit within max_edge pixels."""
    rgb = pixels[:, :, :3] if pixels.shape[2] == 4 else pixels
    height, width = rgb.shape[:2]
    longest = max(height, width)
    if longest <= max_edge:
        return np.ascontiguousarray(rgb)
    scale = max_edge / float(longest)
    ds_w = max(1, int(round(width * scale)))
    ds_h = max(1, int(round(height * scale)))
    return np.ascontiguousarray(
        cv2.resize(rgb, (ds_w, ds_h), interpolation=cv2.INTER_AREA)
    )


def scan_scene(
    scene_input: SceneInput,
    max_workers: int | None = None,
    on_progress: Callable[[float], None] | None = None,
    capture_downsampled_max_edge: int | None = None,
) -> SceneScanResult:
    """Run Pass 1 parallel streaming scan to build the 1-bit active mask and metadata.

    Peak memory is bounded by the worker concurrency rather than total variant count N.

    Args:
        scene_input: SceneInput holding images of identical dimensions.
        max_workers: Optional worker thread count for parallel decoding.
        on_progress: Optional callback receiving completion fraction in [0.0, 1.0].
        capture_downsampled_max_edge: Optional max edge in pixels for capturing compact
            RGB preview frames during scan (avoids re-decoding for fast-path control
            inference on large JPEG scenes).

    Returns:
        SceneScanResult containing storage_channels, ever_changed mask, reference canvas,
        and per-variant metadata.
    """
    entries = list(scene_input.images)
    first = load_image(entries[0])
    height, width = scene_input.height, scene_input.width

    ref_pixels = first.pixels
    ever_changed = np.zeros((height, width), dtype=bool)
    all_opaque = _is_opaque(ref_pixels)

    variants_info: list[ScannedVariantInfo | None] = [None] * len(entries)
    variants_info[0] = _to_scanned_info(0, first)
    ds_frames: list[np.ndarray | None] | None = (
        [None] * len(entries) if capture_downsampled_max_edge is not None else None
    )
    if ds_frames is not None and capture_downsampled_max_edge is not None:
        ds_frames[0] = _downsample_rgb_frame(ref_pixels, capture_downsampled_max_edge)
    if on_progress is not None:
        on_progress(1.0 / max(1, len(entries)))

    if len(entries) > 1:
        workers = _resolve_io_workers(max_workers, len(entries) - 1)

        def _scan_one(
            idx: int,
        ) -> tuple[int, ScannedVariantInfo, np.ndarray, bool, np.ndarray | None]:
            loaded = load_image(entries[idx])
            diff = _pixels_differ_mask(loaded.pixels, ref_pixels)
            opaque = _is_opaque(loaded.pixels)
            ds_frame = (
                _downsample_rgb_frame(loaded.pixels, capture_downsampled_max_edge)
                if capture_downsampled_max_edge is not None
                else None
            )
            return idx, _to_scanned_info(idx, loaded), diff, opaque, ds_frame

        done_count = 1
        for idx, info, diff, opaque, ds_frame in _iter_parallel_bounded(
            range(1, len(entries)), _scan_one, workers
        ):
            if not opaque:
                all_opaque = False
            ever_changed |= diff
            variants_info[idx] = info
            if ds_frames is not None:
                ds_frames[idx] = ds_frame
            done_count += 1
            if on_progress is not None:
                on_progress(done_count / len(entries))

    storage_channels = 3 if all_opaque else 4
    ref_canvas = (
        np.ascontiguousarray(ref_pixels[:, :, :3])
        if storage_channels == 3
        else _ensure_rgba(ref_pixels)
    )
    final_variants = tuple(v for v in variants_info if v is not None)
    final_ds = (
        tuple(frame for frame in ds_frames if frame is not None)
        if ds_frames is not None and all(frame is not None for frame in ds_frames)
        else None
    )

    return SceneScanResult(
        scene_input=scene_input,
        storage_channels=storage_channels,
        ever_changed=ever_changed,
        reference_canvas=ref_canvas,
        variants=final_variants,
        downsampled_frames=final_ds,
    )


def build_active_matrix(
    scan: SceneScanResult,
    ram_budget_bytes: int,
    max_workers: int | None = None,
    temp_dir: str | Path | None = None,
    on_progress: Callable[[float], None] | None = None,
) -> ActiveMatrix:
    """Run Pass 2 extracting only ever_changed pixels into a compact (N, M) uint32 matrix.

    Automatically spills over to a temporary numpy.memmap when N * M * 4 exceeds
    ram_budget_bytes. Cleans up the temporary memmap directory deterministically
    if an error occurs during allocation or extraction.

    Args:
        scan: SceneScanResult from Pass 1.
        ram_budget_bytes: Maximum in-memory bytes for the sparse matrix.
        max_workers: Optional thread pool size for parallel image reading.
        temp_dir: Optional directory for memmap spillover (falls back to the
            PACKNG_TEMP_DIR environment variable, then system temp).
        on_progress: Optional callback receiving completion fraction in [0.0, 1.0].

    Returns:
        ActiveMatrix holding packed uint32 pixel values for all active coordinates.
    """
    ys, xs = np.nonzero(scan.ever_changed)
    num_variants = len(scan.variants)
    num_active = len(ys)

    if num_active == 0:
        return ActiveMatrix(
            data=np.empty((num_variants, 0), dtype=np.uint32),
            ever_changed_ys=ys.astype(np.int32),
            ever_changed_xs=xs.astype(np.int32),
            used_memmap=False,
        )

    needed_bytes = num_variants * num_active * 4
    temp_dir_obj: tempfile.TemporaryDirectory[str] | None = None
    used_memmap = needed_bytes > ram_budget_bytes
    matrix: np.ndarray | None = None

    try:
        if used_memmap:
            resolved_root = (
                str(temp_dir)
                if temp_dir is not None
                else os.environ.get("PACKNG_TEMP_DIR")
            )
            if resolved_root:
                Path(resolved_root).mkdir(parents=True, exist_ok=True)
            temp_dir_obj = tempfile.TemporaryDirectory(
                prefix="packng_mm_", dir=resolved_root or None
            )
            mm_path = Path(temp_dir_obj.name) / "active.dat"
            matrix = np.memmap(
                mm_path, dtype=np.uint32, mode="w+", shape=(num_variants, num_active)
            )
            logger.info(
                "Using memmap spillover at %s for sparse matrix (%d x %d = %.1f MB)",
                temp_dir_obj.name,
                num_variants,
                num_active,
                needed_bytes / (1024 * 1024),
            )
        else:
            matrix = np.empty((num_variants, num_active), dtype=np.uint32)

        channels = scan.storage_channels
        entries = scan.scene_input.images
        variants = scan.variants

        def _extract_row(idx: int) -> tuple[int, np.ndarray]:
            pixels, is_bgr = _load_pixels_for_active_matrix(entries[idx], variants[idx])
            if is_bgr:
                return idx, _pack_bgr_pixels_at_coords(pixels, ys, xs, channels)
            return idx, _pack_pixels_at_coords(pixels, ys, xs, channels)

        workers = _resolve_io_workers(max_workers, num_variants)
        done_rows = 0
        for row_idx, packed_row in _iter_parallel_bounded(
            range(num_variants), _extract_row, workers
        ):
            matrix[row_idx] = packed_row
            done_rows += 1
            if on_progress is not None:
                on_progress(done_rows / max(1, num_variants))
    except BaseException:
        if isinstance(matrix, np.memmap):
            mm_handle = getattr(matrix, "_mmap", None)
            if mm_handle is not None:
                mm_handle.close()
        if temp_dir_obj is not None:
            temp_dir_obj.cleanup()
        raise

    return ActiveMatrix(
        data=matrix,
        ever_changed_ys=ys.astype(np.int32),
        ever_changed_xs=xs.astype(np.int32),
        used_memmap=used_memmap,
        _temp_dir=temp_dir_obj,
    )


def extract_base_and_supports(
    active: ActiveMatrix,
    chunk_size: int = _CHUNK_PIXELS,
    max_workers: int | None = None,
    run_store_budget_bytes: int = 0,
    on_progress: Callable[[float], None] | None = None,
) -> SupportDecomposition:
    """Compute exact global medoid, tie-broken modal base, and support bitmasks.

    Runs a single parallel, cache-local (K, N) axis=1 sorting pass over the active
    pixel matrix, resolving tied modal columns after the exact global medoid is known.
    When run_store_budget_bytes > 0 and all non-base runs fit within budget, retains
    a compact run store so downstream Z-order and patch assembly avoid re-sorting.

    Args:
        active: ActiveMatrix of shape (N, M) uint32.
        chunk_size: Number of pixel columns processed per vectorized chunk.
        max_workers: Optional worker thread count for parallel chunk sorting.
        run_store_budget_bytes: Optional RAM budget for retaining compact non-base runs.
        on_progress: Optional callback receiving completion fraction in [0.0, 1.0].

    Returns:
        SupportDecomposition with medoid_index, base_active, exact mask_counts,
        and optional compact run_store.
    """
    num_variants, num_active = active.data.shape
    if num_active == 0:
        if on_progress is not None:
            on_progress(1.0)
        return SupportDecomposition(
            medoid_index=0,
            base_active=np.empty(0, dtype=np.uint32),
            mask_counts={},
            total_nonbase_states=0,
            run_store=None,
        )

    num_words = (num_variants + 63) // 64
    word_luts = _build_bit_word_luts(num_variants, num_words)
    ranges = [
        (start, min(num_active, start + chunk_size))
        for start in range(0, num_active, chunk_size)
    ]
    workers = _resolve_workers(max_workers, len(ranges))
    keep_store = run_store_budget_bytes > 0

    agree = np.zeros(num_variants, dtype=np.int64)
    base_active = np.empty(num_active, dtype=np.uint32)
    mask_to_id: dict[int, int] = {}
    id_to_mask: list[int] = []
    mask_counts: dict[int, int] = defaultdict(int)
    total_nonbase = 0

    tied_cols_parts: list[np.ndarray] = []
    tied_vals_parts: list[np.ndarray] = []
    tied_gids_parts: list[np.ndarray] = []

    store_cols_parts: list[np.ndarray] = []
    store_vals_parts: list[np.ndarray] = []
    store_gids_parts: list[np.ndarray] = []
    stored_bytes = 0

    def _merge_chunk(res: _SinglePassChunkResult) -> None:
        nonlocal total_nonbase, keep_store, stored_bytes
        agree[:] += res.agree
        base_active[res.start : res.end] = res.base_vals

        remap = np.empty(len(res.unique_masks), dtype=np.uint32)
        for local_id, m_int in enumerate(res.unique_masks):
            gid = mask_to_id.get(m_int)
            if gid is None:
                gid = len(id_to_mask)
                mask_to_id[m_int] = gid
                id_to_mask.append(m_int)
            remap[local_id] = gid

        for m_int, cnt in zip(res.unique_masks, res.nb_uid_counts.tolist()):
            if cnt > 0:
                mask_counts[m_int] += int(cnt)
                total_nonbase += int(cnt)

        if res.tied_cols.size > 0:
            tied_cols_parts.append(res.tied_cols)
            tied_vals_parts.append(res.tied_vals)
            tied_gids_parts.append(remap[res.tied_uids])

        if keep_store and res.nb_cols is not None and res.nb_vals is not None and res.nb_uids is not None:
            nb_gids = remap[res.nb_uids]
            chunk_bytes = int(res.nb_cols.nbytes + res.nb_vals.nbytes + nb_gids.nbytes)
            if stored_bytes + chunk_bytes <= run_store_budget_bytes:
                store_cols_parts.append(res.nb_cols)
                store_vals_parts.append(res.nb_vals)
                store_gids_parts.append(nb_gids)
                stored_bytes += chunk_bytes
            else:
                keep_store = False
                store_cols_parts.clear()
                store_vals_parts.clear()
                store_gids_parts.clear()

    total_ranges = max(1, len(ranges))
    if workers <= 1 or len(ranges) == 1:
        for r_idx, (start, end) in enumerate(ranges, start=1):
            sub_t = np.ascontiguousarray(active.data[:, start:end].T, dtype=np.uint32)
            _merge_chunk(
                _extract_single_pass_chunk(sub_t, start, word_luts, keep_store)
            )
            if on_progress is not None:
                on_progress(0.95 * (r_idx / total_ranges))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for batch_start in range(0, len(ranges), workers):
                batch = ranges[batch_start : batch_start + workers]
                if active.used_memmap:
                    slab_s = batch[0][0]
                    slab_e = batch[-1][1]
                    slab = np.asarray(active.data[:, slab_s:slab_e], dtype=np.uint32)
                    futures = [
                        pool.submit(
                            _extract_single_pass_chunk,
                            np.ascontiguousarray(slab[:, s - slab_s : e - slab_s].T),
                            s,
                            word_luts,
                            keep_store,
                        )
                        for s, e in batch
                    ]
                    del slab
                else:
                    futures = [
                        pool.submit(
                            _extract_single_pass_chunk,
                            np.ascontiguousarray(active.data[:, s:e].T, dtype=np.uint32),
                            s,
                            word_luts,
                            keep_store,
                        )
                        for s, e in batch
                    ]
                for fut in futures:
                    _merge_chunk(fut.result())
                if on_progress is not None:
                    done_ranges = min(total_ranges, batch_start + len(batch))
                    on_progress(0.95 * (done_ranges / total_ranges))

    medoid_idx = int(np.argmax(agree))

    if tied_cols_parts:
        t_cols = np.concatenate(tied_cols_parts)
        t_vals = np.concatenate(tied_vals_parts)
        t_gids = np.concatenate(tied_gids_parts)

        has_med = np.array([(m >> medoid_idx) & 1 for m in id_to_mask], dtype=np.int8)
        t_scores = has_med[t_gids]

        t_change = np.empty(t_cols.size, dtype=bool)
        t_change[0] = True
        t_change[1:] = t_cols[1:] != t_cols[:-1]
        t_starts = np.flatnonzero(t_change)
        t_group_ids = np.cumsum(t_change, dtype=np.int32) - 1
        t_col_best = np.maximum.reduceat(t_scores, t_starts)

        is_best = t_scores == t_col_best[t_group_ids]
        best_pos = np.flatnonzero(is_best)
        best_grp = t_group_ids[best_pos]
        first_best = np.empty(best_pos.size, dtype=bool)
        first_best[0] = True
        first_best[1:] = best_grp[1:] != best_grp[:-1]
        win_indices = best_pos[first_best]

        base_active[t_cols[win_indices]] = t_vals[win_indices]

        is_win = np.zeros(t_cols.size, dtype=bool)
        is_win[win_indices] = True
        lose = ~is_win
        lose_gids = t_gids[lose]
        total_nonbase += int(lose_gids.size)
        if lose_gids.size > 0:
            uniq_lg, cnt_lg = np.unique(lose_gids, return_counts=True)
            for gid, cnt in zip(uniq_lg.tolist(), cnt_lg.tolist()):
                mask_counts[id_to_mask[gid]] += int(cnt)
            if keep_store:
                lose_cols = t_cols[lose]
                lose_vals = t_vals[lose]
                add_bytes = int(lose_cols.nbytes + lose_vals.nbytes + lose_gids.nbytes)
                if stored_bytes + add_bytes <= run_store_budget_bytes:
                    store_cols_parts.append(lose_cols)
                    store_vals_parts.append(lose_vals)
                    store_gids_parts.append(lose_gids)
                else:
                    keep_store = False
                    store_cols_parts.clear()
                    store_vals_parts.clear()
                    store_gids_parts.clear()

    run_store: _CompactRunStore | None = None
    if keep_store:
        if store_cols_parts:
            run_store = _CompactRunStore(
                cols=np.concatenate(store_cols_parts),
                vals=np.concatenate(store_vals_parts),
                mask_ids=np.concatenate(store_gids_parts),
                id_to_mask=id_to_mask,
            )
        else:
            run_store = _CompactRunStore(
                cols=np.empty(0, dtype=np.int32),
                vals=np.empty(0, dtype=np.uint32),
                mask_ids=np.empty(0, dtype=np.uint32),
                id_to_mask=id_to_mask,
            )

    if on_progress is not None:
        on_progress(1.0)
    return SupportDecomposition(
        medoid_index=medoid_idx,
        base_active=base_active,
        mask_counts=dict(mask_counts),
        total_nonbase_states=total_nonbase,
        run_store=run_store,
    )


def _make_sub_progress(
    on_progress: Callable[[float], None] | None, lo: float, hi: float
) -> Callable[[float], None] | None:
    if on_progress is None:
        return None
    span = hi - lo

    def _cb(frac: float) -> None:
        clamped = 0.0 if frac < 0.0 else (1.0 if frac > 1.0 else frac)
        on_progress(lo + span * clamped)

    return _cb


def _should_fastpath_jxl_jpeg(scan: SceneScanResult, config: PackConfig) -> bool:
    """Return True when an all-JPEG multi-variant scene is guaranteed to use jxl-jpeg."""
    if not config.jpeg_transcode or len(scan.variants) <= 1:
        return False
    if not all(v.source_format.upper() == "JPEG" for v in scan.variants):
        return False

    source_jpg_bytes = sum(v.file_size for v in scan.variants)
    if source_jpg_bytes <= 0:
        return False

    height, width = scan.reference_canvas.shape[:2]
    canvas_area = height * width
    if canvas_area * scan.storage_channels < source_jpg_bytes:
        return False

    from packng.codecs import ZstfEncodeOptions, encode_zstf

    stride = max(1, height // 256)
    probe = np.ascontiguousarray(scan.reference_canvas[::stride, :, :])
    probe_bytes = len(
        encode_zstf(probe, None, ZstfEncodeOptions(level=1, workers=1))
    )
    est_base_bytes = probe_bytes * (height / float(probe.shape[0]))

    scale = 1.2 if config.codec == "jxl-lossless" else 1.0
    if est_base_bytes >= source_jpg_bytes * (_JXL_FASTPATH_BASE_L1_RATIO * scale):
        return True

    ec_frac = int(np.count_nonzero(scan.ever_changed)) / float(max(1, canvas_area))
    return ec_frac >= _JXL_FASTPATH_EC_MIN_FRAC and (
        est_base_bytes * (1.0 + ec_frac)
        >= source_jpg_bytes * (_JXL_FASTPATH_EC_L1_RATIO * scale)
    )


def _extract_downsampled_masks_and_bboxes(
    frames: tuple[np.ndarray, ...],
    full_dims: tuple[int, int],
    quantize_shift: int,
    max_workers: int | None,
) -> tuple[dict[int, int], dict[int, BBox]]:
    """Run compact support extraction on downsampled frames and scale stats to full canvas."""
    full_w, full_h = full_dims
    ds_h, ds_w = frames[0].shape[:2]
    num_variants = len(frames)

    if quantize_shift > 0:
        half = np.uint16(1 << (quantize_shift - 1))
        work_frames = [
            ((f.astype(np.uint16) + half) >> quantize_shift).astype(np.uint8)
            for f in frames
        ]
    else:
        work_frames = list(frames)

    ref = work_frames[0]
    ds_ec = np.zeros((ds_h, ds_w), dtype=bool)
    for frame in work_frames[1:]:
        ds_ec |= np.any(frame != ref, axis=2)

    ys, xs = np.nonzero(ds_ec)
    if ys.size == 0:
        return {}, {}

    data = np.empty((num_variants, ys.size), dtype=np.uint32)
    for idx, frame in enumerate(work_frames):
        sub = frame[ys, xs]
        data[idx] = (
            sub[:, 0].astype(np.uint32)
            | (sub[:, 1].astype(np.uint32) << 8)
            | (sub[:, 2].astype(np.uint32) << 16)
        )

    active = ActiveMatrix(
        data=data,
        ever_changed_ys=ys.astype(np.int32),
        ever_changed_xs=xs.astype(np.int32),
        used_memmap=False,
    )
    decomp = extract_base_and_supports(
        active,
        max_workers=max_workers,
        run_store_budget_bytes=256 * 1024 * 1024,
    )
    if not decomp.mask_counts or decomp.run_store is None:
        return {}, {}

    run_store = decomp.run_store
    num_masks = len(run_store.id_to_mask)
    min_x = np.full(num_masks, ds_w, dtype=np.int32)
    min_y = np.full(num_masks, ds_h, dtype=np.int32)
    max_x = np.full(num_masks, -1, dtype=np.int32)
    max_y = np.full(num_masks, -1, dtype=np.int32)

    if run_store.cols.size > 0:
        col_xs = active.ever_changed_xs[run_store.cols]
        col_ys = active.ever_changed_ys[run_store.cols]
        mids = run_store.mask_ids
        np.minimum.at(min_x, mids, col_xs)
        np.minimum.at(min_y, mids, col_ys)
        np.maximum.at(max_x, mids, col_xs)
        np.maximum.at(max_y, mids, col_ys)

    scale_x = full_w / float(ds_w)
    scale_y = full_h / float(ds_h)
    area_scale = (full_w * full_h) / float(ds_w * ds_h)

    scaled_counts: dict[int, int] = {}
    scaled_bboxes: dict[int, BBox] = {}
    for mid, mask_int in enumerate(run_store.id_to_mask):
        raw_cnt = decomp.mask_counts.get(mask_int, 0)
        if raw_cnt <= 0 or max_x[mid] < min_x[mid]:
            continue
        scaled_counts[mask_int] = max(1, int(round(raw_cnt * area_scale)))
        x0 = max(0, min(full_w - 1, int(min_x[mid] * scale_x)))
        y0 = max(0, min(full_h - 1, int(min_y[mid] * scale_y)))
        x1 = max(x0 + 1, min(full_w, int(np.ceil((max_x[mid] + 1) * scale_x))))
        y1 = max(y0 + 1, min(full_h, int(np.ceil((max_y[mid] + 1) * scale_y))))
        scaled_bboxes[mask_int] = BBox(x=x0, y=y0, width=x1 - x0, height=y1 - y0)

    return scaled_counts, scaled_bboxes


def _load_downsampled_rgb_jpeg(path: Path, max_edge: int) -> np.ndarray:
    """Decode a JPEG directly at reduced DCT scale via Pillow draft() and resize."""
    with Image.open(path) as im:
        width, height = im.size
        longest = max(width, height)
        if longest > max_edge:
            scale = max_edge / float(longest)
            ds_w = max(1, int(round(width * scale)))
            ds_h = max(1, int(round(height * scale)))
            im.draft("RGB", (ds_w, ds_h))
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    return _downsample_rgb_frame(rgb, max_edge)


def _infer_controls_downsampled(
    scan: SceneScanResult,
    config: PackConfig,
) -> list[ControlGroup]:
    """Infer UI controls on <= 1024 px frames to avoid full-res patch extraction."""
    frames = scan.downsampled_frames
    if frames is None or len(frames) != len(scan.variants):
        entries = scan.scene_input.images
        workers = _resolve_io_workers(config.max_workers, len(entries))

        def _load_ds(idx: int) -> tuple[int, np.ndarray]:
            return idx, _load_downsampled_rgb_jpeg(
                entries[idx].abs_path, _JXL_FASTPATH_MAX_EDGE
            )

        loaded_ds: list[np.ndarray | None] = [None] * len(entries)
        for idx, frame in _iter_parallel_bounded(range(len(entries)), _load_ds, workers):
            loaded_ds[idx] = frame
        frames = tuple(frame for frame in loaded_ds if frame is not None)

    full_w, full_h = scan.scene_input.width, scan.scene_input.height
    mask_counts, mask_bboxes = _extract_downsampled_masks_and_bboxes(
        frames,
        (full_w, full_h),
        quantize_shift=4,
        max_workers=config.max_workers,
    )
    if not mask_counts:
        mask_counts, mask_bboxes = _extract_downsampled_masks_and_bboxes(
            frames,
            (full_w, full_h),
            quantize_shift=0,
            max_workers=config.max_workers,
        )

    return infer_scene_controls(
        num_variants=len(scan.variants),
        mask_counts=mask_counts,
        mask_bboxes=mask_bboxes,
        relative_paths=[v.relative_path for v in scan.variants],
        canvas_area=full_w * full_h,
    )


def factorize_scene(
    scene_input: SceneInput,
    scene_id: str,
    config: PackConfig,
    pre_scan: SceneScanResult | None = None,
    on_progress: Callable[[float], None] | None = None,
) -> FactorizedScene:
    """Run full streaming scan, factorization, Z-order occlusion merging, and UI inference.

    Args:
        scene_input: SceneInput containing same-resolution images.
        scene_id: Canonical scene identifier (e.g. 'S000').
        config: PackConfig controlling thresholds, RAM budget, and workers.
        pre_scan: Optional precomputed SceneScanResult from partition_and_scan_scenes.
        on_progress: Optional callback receiving completion fraction in [0.0, 1.0].

    Returns:
        FactorizedScene ready for layer encoding and manifest assembly.
    """
    if on_progress is not None:
        on_progress(0.0)
    if pre_scan is not None:
        scan = pre_scan
        mat_lo, mat_hi = 0.0, 0.35
        sup_lo, sup_hi = 0.35, 0.80
        patch_lo, patch_hi = 0.80, 0.96
    else:
        capture_ds_edge = (
            _JXL_FASTPATH_MAX_EDGE
            if (
                config.jpeg_transcode
                and 1 < len(scene_input.images) <= _JXL_FASTPATH_MAX_CAPTURE_VARIANTS
                and all(
                    im.abs_path.suffix.lower() in _JPEG_EXTENSIONS
                    for im in scene_input.images
                )
            )
            else None
        )
        scan = scan_scene(
            scene_input,
            max_workers=config.max_workers,
            on_progress=_make_sub_progress(on_progress, 0.0, 0.25),
            capture_downsampled_max_edge=capture_ds_edge,
        )
        mat_lo, mat_hi = 0.25, 0.50
        sup_lo, sup_hi = 0.50, 0.82
        patch_lo, patch_hi = 0.82, 0.96

    width, height = scene_input.width, scene_input.height
    channels = scan.storage_channels
    canvas_spec = CanvasSpec(width=width, height=height, storage_channels=channels)
    num_variants = len(scan.variants)
    all_var_tuple = tuple(range(num_variants))

    if num_variants == 1 or not bool(np.any(scan.ever_changed)):
        base_patch = RawLayerPatch(
            layer_id=f"{scene_id}_base",
            role="base",
            z_order=-1,
            bbox=BBox(0, 0, width, height),
            pixels=scan.reference_canvas,
            mask=None,
            pixel_count=width * height,
            support_variants=all_var_tuple,
        )
        if on_progress is not None:
            on_progress(1.0)
        return FactorizedScene(
            scene_id=scene_id,
            label=scene_input.label,
            canvas=canvas_spec,
            base_patch=base_patch,
            delta_patches=(),
            variants=scan.variants,
            variant_layer_ids=tuple(() for _ in range(num_variants)),
            controls=(),
        )

    if _should_fastpath_jxl_jpeg(scan, config):
        controls = _infer_controls_downsampled(scan, config)
        base_patch = RawLayerPatch(
            layer_id=f"{scene_id}_base",
            role="base",
            z_order=-1,
            bbox=BBox(0, 0, width, height),
            pixels=scan.reference_canvas,
            mask=None,
            pixel_count=width * height,
            support_variants=all_var_tuple,
        )
        if on_progress is not None:
            on_progress(1.0)
        return FactorizedScene(
            scene_id=scene_id,
            label=scene_input.label,
            canvas=canvas_spec,
            base_patch=base_patch,
            delta_patches=(),
            variants=scan.variants,
            variant_layer_ids=tuple(() for _ in range(num_variants)),
            controls=tuple(controls),
            prefer_jxl_jpeg=True,
        )

    active = build_active_matrix(
        scan,
        ram_budget_bytes=config.ram_budget_bytes,
        max_workers=config.max_workers,
        temp_dir=config.temp_dir,
        on_progress=_make_sub_progress(on_progress, mat_lo, mat_hi),
    )
    try:
        decomp = extract_base_and_supports(
            active,
            max_workers=config.max_workers,
            run_store_budget_bytes=config.ram_budget_bytes,
            on_progress=_make_sub_progress(on_progress, sup_lo, sup_hi),
        )
        base_canvas = scan.reference_canvas.copy()
        _unpack_pixels_into_canvas(
            base_canvas,
            active.ever_changed_ys,
            active.ever_changed_xs,
            decomp.base_active,
            channels,
        )

        delta_patches, variant_layers, mask_bboxes = _build_delta_patches_impl(
            _DeltaBuildContext(
                scene_id=scene_id,
                active=active,
                decomp=decomp,
                canvas_spec=canvas_spec,
                config=config,
            ),
            on_progress=_make_sub_progress(on_progress, patch_lo, patch_hi),
        )
    finally:
        active.close()

    base_patch = RawLayerPatch(
        layer_id=f"{scene_id}_base",
        role="base",
        z_order=-1,
        bbox=BBox(0, 0, width, height),
        pixels=base_canvas,
        mask=None,
        pixel_count=width * height,
        support_variants=all_var_tuple,
    )

    control_mask_counts = dict(decomp.mask_counts)
    patch_resid_px: dict[int, int] = defaultdict(int)
    for patch in delta_patches:
        if patch.role in ("residual", "fixup") and len(patch.support_variants) == 1:
            patch_resid_px[patch.support_variants[0]] += patch.pixel_count
    for var_idx, px_cnt in patch_resid_px.items():
        bit = 1 << var_idx
        if px_cnt > control_mask_counts.get(bit, 0):
            control_mask_counts[bit] = px_cnt

    controls = infer_scene_controls(
        num_variants=num_variants,
        mask_counts=control_mask_counts,
        mask_bboxes=mask_bboxes,
        relative_paths=[v.relative_path for v in scan.variants],
        canvas_area=width * height,
    )
    if on_progress is not None:
        on_progress(1.0)

    return FactorizedScene(
        scene_id=scene_id,
        label=scene_input.label,
        canvas=canvas_spec,
        base_patch=base_patch,
        delta_patches=tuple(delta_patches),
        variants=scan.variants,
        variant_layer_ids=tuple(tuple(ids) for ids in variant_layers),
        controls=tuple(controls),
    )


def infer_scene_controls(
    num_variants: int,
    mask_counts: dict[int, int],
    mask_bboxes: dict[int, BBox],
    relative_paths: list[str],
    canvas_area: int | None = None,
) -> list[ControlGroup]:
    """Infer mutually exclusive radio groups and toggles from pixel support bitmasks.

    Purely driven by pixel co-occurrence; uses relative_paths for optional cosmetic
    auto-labeling and chronological ordering of detected massive-residual story pages.

    Args:
        num_variants: Total number of variants in the scene.
        mask_counts: Mapping from support bitmask int to pixel count.
        mask_bboxes: Bounding box per major support bitmask for preview swatches.
        relative_paths: Original relative paths for optional cosmetic auto-labeling.
        canvas_area: Optional full canvas pixel area (width * height) used to scale
            massive-residual story detection thresholds.

    Returns:
        Ordered list of inferred ControlGroup objects.
    """
    if num_variants < 2:
        return []

    all_mask = (1 << num_variants) - 1
    story_vars = _detect_story_residual_variants(
        num_variants, mask_counts, mask_bboxes, canvas_area
    )
    story_group: ControlGroup | None = None
    variant_sigs: list[tuple[int, ...]] = [() for _ in range(num_variants)]
    distinct_sigs = 1
    anchor_bit = 1
    base_counts: dict[int, int] = mask_counts
    base_bboxes: dict[int, BBox] = mask_bboxes

    if story_vars:
        story_mask = 0
        for v_idx in story_vars:
            story_mask |= 1 << v_idx
        clean_mask = all_mask & ~story_mask
        if clean_mask != 0:
            anchor_bit = clean_mask & -clean_mask
        story_group, story_opt_masks = _build_story_control_group(
            story_vars, clean_mask, mask_bboxes, relative_paths
        )
        variant_sigs, distinct_sigs = _extend_variant_signatures(
            variant_sigs, story_opt_masks
        )
        if distinct_sigs >= num_variants:
            return [story_group]
        base_counts, base_bboxes = _filter_residual_overlap_masks(
            num_variants, story_mask, mask_counts, mask_bboxes
        )

    work_counts: dict[int, int] = base_counts
    work_bboxes: dict[int, BBox] = base_bboxes
    split_toggles: list[int] = []
    atomic: list[int] = []

    dom_info = _detect_dominant_binary_split(num_variants, base_counts, base_bboxes)
    if dom_info is not None:
        dom_mask, total_shared = dom_info
        sub_shared = total_shared - base_counts.get(dom_mask, 0)
        sub_min_px = max(16, int(sub_shared * 0.001))
        sub_raw = sorted(
            (
                mask
                for mask in base_bboxes
                if mask != dom_mask
                and 2 <= mask.bit_count() < num_variants
                and base_counts.get(mask, 0) >= sub_min_px
            ),
            key=lambda m: base_counts.get(m, 0),
            reverse=True,
        )
        if sub_raw:
            sub_atomic = _filter_composite_masks(sub_raw, base_counts) or sub_raw
            unified = _unify_global_split_twins(
                dom_mask,
                all_mask,
                sub_atomic,
                _ControlContext(base_counts, base_bboxes, relative_paths),
            )
            if unified is not None:
                atomic, work_counts, work_bboxes = unified
                split_toggles = [dom_mask]

    if not split_toggles:
        shared_total = sum(
            base_counts.get(mask, 0)
            for mask in base_bboxes
            if 2 <= mask.bit_count() < num_variants
        )
        min_trait_px = max(16, int(shared_total * 0.001))

        raw_candidates = [
            mask
            for mask in base_bboxes
            if 2 <= mask.bit_count() < num_variants
            and base_counts.get(mask, 0) >= min_trait_px
        ]
        if not raw_candidates:
            if story_group is not None:
                return [story_group]
            return _build_small_scene_radio_fallback(
                num_variants, mask_bboxes, relative_paths
            )

        raw_candidates.sort(key=lambda m: base_counts.get(m, 0), reverse=True)

        atomic = _filter_composite_masks(raw_candidates, base_counts)
        if not atomic:
            atomic = raw_candidates

    # Polynomial O(K^2) greedy clique discovery: spatially coherent cliques first,
    # then general disjoint fallback cliques, ordered by pixel savings so broad
    # primary traits are not crowded out by smaller high-density interaction seams.
    atomic_sorted = sorted(
        atomic,
        key=lambda m: (
            (m.bit_count() - 1) * work_counts.get(m, 0),
            work_counts.get(m, 0),
        ),
        reverse=True,
    )
    candidate_cliques: list[list[int]] = []
    seen_cliques: set[frozenset[int]] = set()
    for require_spatial in (True, False):
        for seed in atomic_sorted:
            clq = [seed]
            used_bits = seed
            seed_box = work_bboxes.get(seed)
            for other in atomic_sorted:
                if (used_bits & other) != 0:
                    continue
                if require_spatial:
                    other_box = work_bboxes.get(other)
                    if (
                        seed_box is None
                        or other_box is None
                        or not _bboxes_spatially_related(seed_box, other_box)
                    ):
                        continue
                clq.append(other)
                used_bits |= other
            key_set = frozenset(clq)
            if key_set not in seen_cliques:
                seen_cliques.add(key_set)
                candidate_cliques.append(clq)

    used_masks: set[int] = set()
    used_partitions: set[tuple[int, ...]] = set()
    groups: list[ControlGroup] = []
    group_remainders: dict[str, int] = {}

    def _option_sort_key(mask: int) -> tuple[int, int]:
        return (0 if (mask & anchor_bit) else 1, _lowest_bit(mask))

    for mask in split_toggles:
        complement = all_mask & ~mask
        option_masks = (
            [mask, complement] if (mask & anchor_bit) else [complement, mask]
        )
        partition_key = tuple(sorted(option_masks))
        new_sigs, new_distinct = _extend_variant_signatures(
            variant_sigs, option_masks
        )
        if new_distinct <= distinct_sigs:
            continue
        used_partitions.add(partition_key)
        used_masks.add(mask)
        variant_sigs = new_sigs
        distinct_sigs = new_distinct
        options = _build_group_options(
            option_masks=option_masks,
            has_default=True,
            mask_bboxes=work_bboxes,
            fallback_bbox=work_bboxes.get(mask),
            relative_paths=relative_paths,
        )
        group_idx = len(groups)
        groups.append(
            ControlGroup(
                group_id=f"G{group_idx:02d}",
                label=f"Toggle {group_idx + 1}",
                kind="toggle",
                options=tuple(options),
            )
        )

    # Dynamically rank remaining available cliques each round so partially consumed
    # cliques cannot retain pre-consumption weight from already-used primary masks.
    live_cliques = candidate_cliques
    while distinct_sigs < num_variants and live_cliques:
        best_choice: (
            tuple[
                list[int],
                int,
                list[int],
                tuple[int, ...],
                list[tuple[int, ...]],
                int,
            ]
            | None
        ) = None
        best_key: tuple[bool, int, int, int, int] | None = None
        next_live: list[list[int]] = []
        for clq in live_cliques:
            avail = [m for m in clq if m not in used_masks]
            if len(avail) < 2:
                continue
            next_live.append(avail)
            cand_key = (
                _is_spatially_coherent_clique(avail, work_bboxes),
                sum((m.bit_count() - 1) * work_counts.get(m, 0) for m in avail),
                sum(work_counts.get(m, 0) for m in avail),
                sum(m.bit_count() for m in avail),
                len(avail),
            )
            if best_key is not None and cand_key <= best_key:
                continue
            union_mask = 0
            for m in avail:
                union_mask |= m
            remainder = all_mask & ~union_mask
            all_option_masks = ([remainder] if remainder != 0 else []) + avail
            option_masks = sorted(all_option_masks, key=_option_sort_key)
            partition_key = tuple(sorted(option_masks))
            if partition_key in used_partitions:
                continue
            new_sigs, new_distinct = _extend_variant_signatures(
                variant_sigs, option_masks
            )
            if new_distinct <= distinct_sigs:
                continue
            best_key = cand_key
            best_choice = (
                avail,
                remainder,
                option_masks,
                partition_key,
                new_sigs,
                new_distinct,
            )

        live_cliques = next_live
        if best_choice is None:
            break
        avail, remainder, option_masks, partition_key, new_sigs, new_distinct = best_choice
        used_partitions.add(partition_key)
        used_masks.update(avail)
        variant_sigs = new_sigs
        distinct_sigs = new_distinct

        sibling_bbox = _union_bboxes([work_bboxes[m] for m in avail if m in work_bboxes])
        options = _build_group_options(
            option_masks=option_masks,
            has_default=True,
            mask_bboxes=work_bboxes,
            fallback_bbox=sibling_bbox,
            relative_paths=relative_paths,
        )
        group_idx = len(groups)
        gid = f"G{group_idx:02d}"
        if remainder != 0:
            group_remainders[gid] = remainder
        groups.append(
            ControlGroup(
                group_id=gid,
                label=f"Group {group_idx + 1}",
                kind="radio",
                options=tuple(options),
            )
        )

    for mask in atomic_sorted:
        if distinct_sigs >= num_variants:
            break
        if mask in used_masks:
            continue
        pop = mask.bit_count()
        if pop < 2 or pop >= num_variants:
            continue
        complement = all_mask & ~mask
        option_masks = (
            [mask, complement] if (mask & anchor_bit) else [complement, mask]
        )
        partition_key = tuple(sorted(option_masks))
        if partition_key in used_partitions:
            continue

        new_sigs, new_distinct = _extend_variant_signatures(
            variant_sigs, option_masks
        )
        if new_distinct <= distinct_sigs:
            continue

        used_partitions.add(partition_key)
        used_masks.add(mask)
        variant_sigs = new_sigs
        distinct_sigs = new_distinct

        bbox = work_bboxes.get(mask)
        options = _build_group_options(
            option_masks=option_masks,
            has_default=True,
            mask_bboxes=work_bboxes,
            fallback_bbox=bbox,
            relative_paths=relative_paths,
        )
        group_idx = len(groups)
        groups.append(
            ControlGroup(
                group_id=f"G{group_idx:02d}",
                label=f"Toggle {group_idx + 1}",
                kind="toggle",
                options=tuple(options),
            )
        )

    if not groups:
        if story_group is not None:
            return [story_group]
        return _build_small_scene_radio_fallback(
            num_variants, mask_bboxes, relative_paths
        )

    if story_group is None and 2 <= num_variants <= 4 and distinct_sigs < num_variants:
        return _build_small_scene_radio_fallback(
            num_variants, mask_bboxes, relative_paths
        )

    # Place mathematically dependent overlap-correction groups cleanly at the end
    story_prefix = [
        ControlGroup(
            group_id="STORY_ROOT",
            label=story_group.label,
            kind=story_group.kind,
            options=story_group.options,
        )
    ] if story_group is not None else []
    dep_ids = find_dependent_group_ids(num_variants, story_prefix + groups)
    essential_out = [grp for grp in groups if grp.group_id not in dep_ids]
    dependent_out = [grp for grp in groups if grp.group_id in dep_ids]

    # Absorb subordinate groups whose only non-redundant role is splitting an oversized
    # base-baked remainder option of a higher-weight spatially related radio group.
    ctrl_ctx = _ControlContext(
        mask_counts=work_counts,
        mask_bboxes=work_bboxes,
        relative_paths=relative_paths,
        anchor_bit=anchor_bit,
        fixed_groups=tuple(story_prefix),
    )
    essential_out = _absorb_remainder_refining_groups(
        num_variants,
        essential_out,
        group_remainders,
        ctrl_ctx,
    )
    essential_out = _absorb_nested_refining_groups(
        num_variants,
        essential_out,
        group_remainders,
        ctrl_ctx,
    )

    # Collapse small orthogonal-axis seam splits off base-baked remainder options,
    # then merge option pairs backed by a shared physical witness layer.
    essential_out = _collapse_base_seam_options(
        num_variants,
        essential_out,
        group_remainders,
        ctrl_ctx,
    )
    essential_out = _merge_witnessed_option_splits(
        num_variants,
        essential_out,
        ctrl_ctx,
    )

    post_dep_ids = find_dependent_group_ids(num_variants, story_prefix + essential_out)
    if post_dep_ids:
        dependent_out = [
            grp for grp in essential_out if grp.group_id in post_dep_ids
        ] + dependent_out
        essential_out = [
            grp for grp in essential_out if grp.group_id not in post_dep_ids
        ]

    essential_out = [g for g in essential_out if g.kind != "toggle"] + [
        g for g in essential_out if g.kind == "toggle"
    ]

    reordered: list[ControlGroup] = []
    if story_group is not None:
        reordered.append(
            ControlGroup(
                group_id="G00",
                label=STORY_GROUP_LABEL,
                kind="radio",
                options=story_group.options,
            )
        )
    for idx, grp in enumerate(essential_out):
        lbl = f"Group {idx + 1}" if grp.kind == "radio" else f"Toggle {idx + 1}"
        reordered.append(
            ControlGroup(
                group_id=f"G{len(reordered):02d}",
                label=lbl,
                kind=grp.kind,
                options=grp.options,
            )
        )
    for dep_idx, grp in enumerate(dependent_out):
        gid = f"G{len(reordered):02d}"
        lbl = (
            "Overlap Correction"
            if len(dependent_out) == 1
            else f"Overlap Correction {dep_idx + 1}"
        )
        reordered.append(
            ControlGroup(
                group_id=gid,
                label=lbl,
                kind=grp.kind,
                options=grp.options,
            )
        )
    return reordered


def _extend_variant_signatures(
    current_sigs: list[tuple[int, ...]], option_masks: list[int]
) -> tuple[list[tuple[int, ...]], int]:
    """Append option index per variant and return updated signatures and distinct count."""
    opt_for_var = [-1] * len(current_sigs)
    for opt_idx, mask in enumerate(option_masks):
        rem = mask
        while rem:
            lsb = rem & -rem
            opt_for_var[lsb.bit_length() - 1] = opt_idx
            rem ^= lsb
    new_sigs = [
        sig + (opt_for_var[v_idx],) for v_idx, sig in enumerate(current_sigs)
    ]
    return new_sigs, len(set(new_sigs))


@dataclass(slots=True)
class _ChunkRuns:
    base_vals: np.ndarray
    nonbase_cols: np.ndarray
    nonbase_vals: np.ndarray
    nonbase_masks: np.ndarray


@dataclass(slots=True)
class _SinglePassChunkResult:
    start: int
    end: int
    agree: np.ndarray
    base_vals: np.ndarray
    unique_masks: list[int]
    nb_uid_counts: np.ndarray
    tied_cols: np.ndarray
    tied_vals: np.ndarray
    tied_uids: np.ndarray
    nb_cols: np.ndarray | None
    nb_vals: np.ndarray | None
    nb_uids: np.ndarray | None


def _build_bit_word_luts(num_variants: int, num_words: int) -> list[np.ndarray]:
    luts: list[np.ndarray] = []
    for word_idx in range(num_words):
        lut = np.zeros(num_variants, dtype=np.uint64)
        lo = word_idx * 64
        hi = min(num_variants, lo + 64)
        for v_idx in range(lo, hi):
            lut[v_idx] = np.uint64(1) << np.uint64(v_idx - lo)
        luts.append(lut)
    return luts


def _extract_single_pass_chunk(
    sub_t: np.ndarray,
    start: int,
    word_luts: list[np.ndarray],
    keep_runs: bool,
) -> _SinglePassChunkResult:
    width_k, num_variants = sub_t.shape
    num_words = len(word_luts)

    order = np.argsort(sub_t, axis=1)
    svals = np.take_along_axis(sub_t, order, axis=1)

    is_new = np.empty((width_k, num_variants), dtype=bool)
    is_new[:, 0] = True
    is_new[:, 1:] = svals[:, 1:] != svals[:, :-1]

    run_starts = np.flatnonzero(is_new.ravel())
    run_lens = np.diff(np.append(run_starts, width_k * num_variants))
    run_cols = (run_starts // num_variants).astype(np.int32)
    run_vals = svals.ravel()[run_starts]
    order_flat = order.ravel()

    if num_words == 1:
        run_masks: np.ndarray = np.add.reduceat(word_luts[0][order_flat], run_starts)
    else:
        run_masks = np.empty((run_starts.size, num_words), dtype=np.uint64)
        for w_idx, lut_w in enumerate(word_luts):
            run_masks[:, w_idx] = np.add.reduceat(lut_w[order_flat], run_starts)

    unique_masks, run_uid = _unique_masks_to_ints(run_masks, num_words)
    run_uid_u32 = run_uid.astype(np.uint32, copy=False)

    uniq_weights = np.bincount(
        run_uid_u32, weights=run_lens, minlength=len(unique_masks)
    )
    agree_chunk = np.zeros(num_variants, dtype=np.int64)
    for m_int, weight_f in zip(unique_masks, uniq_weights.tolist()):
        weight_i = int(round(weight_f))
        if weight_i == 0:
            continue
        rem = m_int
        while rem:
            lsb = rem & -rem
            agree_chunk[lsb.bit_length() - 1] += weight_i
            rem ^= lsb

    col_change = np.empty(run_cols.size, dtype=bool)
    col_change[0] = True
    col_change[1:] = run_cols[1:] != run_cols[:-1]
    col_run_starts = np.flatnonzero(col_change)
    col_max_len = np.maximum.reduceat(run_lens, col_run_starts)
    is_max = run_lens == col_max_len[run_cols]
    max_cnt = np.add.reduceat(is_max.astype(np.int32), col_run_starts)
    run_col_tied = max_cnt[run_cols] > 1

    base_vals = np.empty(width_k, dtype=np.uint32)
    untied_win = is_max & ~run_col_tied
    base_vals[run_cols[untied_win]] = run_vals[untied_win]

    tied_cand = is_max & run_col_tied
    if bool(np.any(tied_cand)):
        tied_cols = run_cols[tied_cand] + np.int32(start)
        tied_vals = run_vals[tied_cand]
        tied_uids = run_uid_u32[tied_cand]
    else:
        tied_cols = np.empty(0, dtype=np.int32)
        tied_vals = np.empty(0, dtype=np.uint32)
        tied_uids = np.empty(0, dtype=np.uint32)

    def_nonbase = ~is_max
    nb_uid_counts = np.bincount(
        run_uid_u32[def_nonbase], minlength=len(unique_masks)
    ).astype(np.int64)

    if keep_runs:
        nb_cols: np.ndarray | None = run_cols[def_nonbase] + np.int32(start)
        nb_vals: np.ndarray | None = run_vals[def_nonbase]
        nb_uids: np.ndarray | None = run_uid_u32[def_nonbase]
    else:
        nb_cols = None
        nb_vals = None
        nb_uids = None

    return _SinglePassChunkResult(
        start=start,
        end=start + width_k,
        agree=agree_chunk,
        base_vals=base_vals,
        unique_masks=unique_masks,
        nb_uid_counts=nb_uid_counts,
        tied_cols=tied_cols,
        tied_vals=tied_vals,
        tied_uids=tied_uids,
        nb_cols=nb_cols,
        nb_vals=nb_vals,
        nb_uids=nb_uids,
    )


def _extract_chunk_runs(
    sub: np.ndarray, medoid_idx: int, num_words: int
) -> _ChunkRuns:
    num_variants, width_k = sub.shape
    sub_t = np.ascontiguousarray(sub.T, dtype=np.uint32)
    order = np.argsort(sub_t, axis=1)
    svals = np.take_along_axis(sub_t, order, axis=1)

    is_new = np.empty((width_k, num_variants), dtype=bool)
    is_new[:, 0] = True
    is_new[:, 1:] = svals[:, 1:] != svals[:, :-1]

    run_starts = np.flatnonzero(is_new.ravel())
    run_lens = np.diff(np.append(run_starts, width_k * num_variants))
    run_cols = (run_starts // num_variants).astype(np.int32)
    run_vals = svals.ravel()[run_starts]
    order_flat = order.ravel()

    word_luts = _build_bit_word_luts(num_variants, num_words)
    if num_words == 1:
        run_masks: np.ndarray = np.add.reduceat(word_luts[0][order_flat], run_starts)
        med_in = ((run_masks & (np.uint64(1) << np.uint64(medoid_idx))) != 0).astype(
            np.int64
        )
    else:
        run_masks = np.empty((run_starts.size, num_words), dtype=np.uint64)
        for w_idx, lut_w in enumerate(word_luts):
            run_masks[:, w_idx] = np.add.reduceat(lut_w[order_flat], run_starts)
        med_word = medoid_idx // 64
        med_bit = np.uint64(1) << np.uint64(medoid_idx % 64)
        med_in = ((run_masks[:, med_word] & med_bit) != 0).astype(np.int64)

    scores = run_lens * 2 + med_in
    col_change = np.empty(run_cols.size, dtype=bool)
    col_change[0] = True
    col_change[1:] = run_cols[1:] != run_cols[:-1]
    col_run_starts = np.flatnonzero(col_change)
    col_max = np.maximum.reduceat(scores, col_run_starts)
    is_best = scores == col_max[run_cols]

    best_pos = np.flatnonzero(is_best)
    best_cols = run_cols[best_pos]
    first_best = np.empty(best_pos.size, dtype=bool)
    first_best[0] = True
    first_best[1:] = best_cols[1:] != best_cols[:-1]
    base_run_indices = best_pos[first_best]

    base_vals = np.empty(width_k, dtype=np.uint32)
    base_vals[run_cols[base_run_indices]] = run_vals[base_run_indices]

    is_base_run = np.zeros(run_starts.size, dtype=bool)
    is_base_run[base_run_indices] = True
    keep = ~is_base_run

    return _ChunkRuns(
        base_vals=base_vals,
        nonbase_cols=run_cols[keep],
        nonbase_vals=run_vals[keep],
        nonbase_masks=run_masks[keep],
    )


@dataclass(frozen=True, slots=True)
class _DeltaBuildContext:
    scene_id: str
    active: ActiveMatrix
    decomp: SupportDecomposition
    canvas_spec: CanvasSpec
    config: PackConfig


def _build_delta_patches(
    scene_id: str,
    active: ActiveMatrix,
    decomp: SupportDecomposition,
    canvas_spec: CanvasSpec,
    config: PackConfig,
) -> tuple[list[RawLayerPatch], list[list[str]], dict[int, BBox]]:
    return _build_delta_patches_impl(
        _DeltaBuildContext(
            scene_id=scene_id,
            active=active,
            decomp=decomp,
            canvas_spec=canvas_spec,
            config=config,
        )
    )


def _build_delta_patches_impl(
    ctx: _DeltaBuildContext,
    on_progress: Callable[[float], None] | None = None,
) -> tuple[list[RawLayerPatch], list[list[str]], dict[int, BBox]]:
    scene_id = ctx.scene_id
    active = ctx.active
    decomp = ctx.decomp
    canvas_spec = ctx.canvas_spec
    config = ctx.config
    num_variants, num_active = active.data.shape
    num_words = (num_variants + 63) // 64
    canvas_area = canvas_spec.width * canvas_spec.height
    if canvas_area >= 500_000:
        eff_min_savings = max(config.min_shared_savings, canvas_area // 1000)
    else:
        eff_min_savings = min(config.min_shared_savings, max(16, canvas_area // 2000))

    shared_ranked = [
        ((mask.bit_count() - 1) * cnt, mask)
        for mask, cnt in decomp.mask_counts.items()
        if mask.bit_count() >= 2 and (mask.bit_count() - 1) * cnt >= eff_min_savings
    ]
    shared_ranked.sort(reverse=True)
    major_masks = [mask for _, mask in shared_ranked]
    major_set = set(major_masks)

    z_dag, absorb_map, run_groups = _solve_z_order_occlusions(
        active=active,
        decomp=decomp,
        major_masks=major_masks,
        major_set=major_set,
        num_words=num_words,
    )
    if on_progress is not None:
        on_progress(0.25)

    layer_ys: dict[int, list[np.ndarray]] = defaultdict(list)
    layer_xs: dict[int, list[np.ndarray]] = defaultdict(list)
    layer_vals: dict[int, list[np.ndarray]] = defaultdict(list)
    resid_ys: list[list[np.ndarray]] = [[] for _ in range(num_variants)]
    resid_xs: list[list[np.ndarray]] = [[] for _ in range(num_variants)]
    resid_vals: list[list[np.ndarray]] = [[] for _ in range(num_variants)]

    if decomp.run_store is not None and run_groups is not None:
        _gather_patches_from_run_store(
            store=decomp.run_store,
            active=active,
            run_groups=run_groups,
            absorb_map=absorb_map,
            outputs=(layer_ys, layer_xs, layer_vals, resid_ys, resid_xs, resid_vals),
        )
        if on_progress is not None:
            on_progress(0.55)
    else:
        total_chunks = max(1, (num_active + _CHUNK_PIXELS - 1) // _CHUNK_PIXELS)
        for c_idx, start in enumerate(range(0, num_active, _CHUNK_PIXELS), start=1):
            end = min(num_active, start + _CHUNK_PIXELS)
            sub = np.asarray(active.data[:, start:end], dtype=np.uint32)
            chunk_runs = _extract_chunk_runs(sub, decomp.medoid_index, num_words)
            if len(chunk_runs.nonbase_cols) == 0:
                if on_progress is not None:
                    on_progress(0.25 + 0.30 * (c_idx / total_chunks))
                continue

            unique_ints, inv_idx = _unique_masks_to_ints(
                chunk_runs.nonbase_masks, num_words
            )
            global_idx = start + chunk_runs.nonbase_cols
            ys_chunk = active.ever_changed_ys[global_idx]
            xs_chunk = active.ever_changed_xs[global_idx]

            is_major_u = np.array([m in major_set for m in unique_ints], dtype=bool)
            run_is_major = is_major_u[inv_idx]
            for u_pos, m_int in enumerate(unique_ints):
                if not is_major_u[u_pos]:
                    continue
                sel = np.flatnonzero(inv_idx == u_pos)
                layer_ys[m_int].append(ys_chunk[sel])
                layer_xs[m_int].append(xs_chunk[sel])
                layer_vals[m_int].append(chunk_runs.nonbase_vals[sel])

            nm_positions = np.flatnonzero(~run_is_major)
            if len(nm_positions) == 0:
                if on_progress is not None:
                    on_progress(0.25 + 0.30 * (c_idx / total_chunks))
                continue

            col_majors: dict[int, list[int]] = defaultdict(list)
            col_singletons: dict[int, int] = defaultdict(int)
            if absorb_map:
                nm_cols_set = set(chunk_runs.nonbase_cols[nm_positions].tolist())
                maj_positions = np.flatnonzero(run_is_major)
                if len(maj_positions) > 0:
                    maj_cols = chunk_runs.nonbase_cols[maj_positions]
                    relevant = np.isin(maj_cols, list(nm_cols_set))
                    for pos in maj_positions[relevant].tolist():
                        col_local = int(chunk_runs.nonbase_cols[pos])
                        m_int = unique_ints[int(inv_idx[pos])]
                        col_majors[col_local].append(m_int)
                for pos in nm_positions.tolist():
                    col_local = int(chunk_runs.nonbase_cols[pos])
                    m_int = unique_ints[int(inv_idx[pos])]
                    if m_int.bit_count() == 1:
                        col_singletons[col_local] |= m_int

            col_maj_tuples: dict[int, tuple[int, ...]] = {
                col: tuple(sorted(mlist)) for col, mlist in col_majors.items()
            }

            major_buckets: dict[int, list[int]] = defaultdict(list)
            resid_buckets: dict[int, list[int]] = defaultdict(list)
            for run_pos in nm_positions.tolist():
                col_local = int(chunk_runs.nonbase_cols[run_pos])
                m_int = unique_ints[int(inv_idx[run_pos])]
                maj_tuple = col_maj_tuples.get(col_local, ())
                sing_others = col_singletons.get(col_local, 0) & ~m_int
                target_major = absorb_map.get((m_int, maj_tuple, sing_others))
                if target_major is not None:
                    major_buckets[target_major].append(run_pos)
                    continue
                rem = m_int
                while rem:
                    lsb = rem & -rem
                    var_idx = lsb.bit_length() - 1
                    resid_buckets[var_idx].append(run_pos)
                    rem ^= lsb

            for target_mask, positions in major_buckets.items():
                idx_arr = np.asarray(positions, dtype=np.int32)
                layer_ys[target_mask].append(ys_chunk[idx_arr])
                layer_xs[target_mask].append(xs_chunk[idx_arr])
                layer_vals[target_mask].append(chunk_runs.nonbase_vals[idx_arr])

            for var_idx, positions in resid_buckets.items():
                idx_arr = np.asarray(positions, dtype=np.int32)
                resid_ys[var_idx].append(ys_chunk[idx_arr])
                resid_xs[var_idx].append(xs_chunk[idx_arr])
                resid_vals[var_idx].append(chunk_runs.nonbase_vals[idx_arr])

            if on_progress is not None:
                on_progress(0.25 + 0.30 * (c_idx / total_chunks))

    topo_masks = _topological_mask_order(z_dag, major_masks, decomp.mask_counts)

    mask_bboxes: dict[int, BBox] = {}
    pending_layers: list[_PendingLogicalLayer] = []
    plan_total = max(1, len(topo_masks) + num_variants)
    plan_done = 0

    for mask in topo_masks:
        plan_done += 1
        if mask not in layer_ys:
            continue
        ys_all = np.concatenate(layer_ys.pop(mask))
        xs_all = np.concatenate(layer_xs.pop(mask))
        vals_all = np.concatenate(layer_vals.pop(mask))
        plan = _build_split_plan(ys_all, xs_all)
        mask_bboxes[mask] = plan.bbox
        pending_layers.append(
            _PendingLogicalLayer(
                role="shared",
                support=_mask_to_tuple(mask),
                ys=ys_all,
                xs=xs_all,
                vals=vals_all,
                plan=plan,
            )
        )
        if on_progress is not None:
            on_progress(0.55 + 0.25 * (plan_done / plan_total))

    for var_idx in range(num_variants):
        plan_done += 1
        if not resid_ys[var_idx]:
            continue
        ys_all = np.concatenate(resid_ys[var_idx])
        xs_all = np.concatenate(resid_xs[var_idx])
        vals_all = np.concatenate(resid_vals[var_idx])
        resid_ys[var_idx].clear()
        resid_xs[var_idx].clear()
        resid_vals[var_idx].clear()
        plan = _build_split_plan(ys_all, xs_all)
        mask_bboxes[1 << var_idx] = plan.bbox
        role: LayerRole = (
            "fixup" if len(ys_all) <= max(256, canvas_area // 500) else "residual"
        )
        pending_layers.append(
            _PendingLogicalLayer(
                role=role,
                support=(var_idx,),
                ys=ys_all,
                xs=xs_all,
                vals=vals_all,
                plan=plan,
            )
        )
        if on_progress is not None:
            on_progress(0.55 + 0.25 * (plan_done / plan_total))

    area_curves = [
        {k: snap[0] for k, snap in layer.plan.snapshots.items()}
        for layer in pending_layers
    ]
    chosen_ks = choose_scene_split_counts(area_curves)

    patches: list[RawLayerPatch] = []
    variant_layer_ids: list[list[str]] = [[] for _ in range(num_variants)]
    layer_counter = 1
    z_counter = 0
    total_pending = max(1, len(pending_layers))

    for p_idx, (pending, chosen_k) in enumerate(
        zip(pending_layers, chosen_ks), start=1
    ):
        sub_patches = _rasterize_from_split_plan(
            pending, chosen_k, canvas_spec.storage_channels
        )
        for bbox, pix, msk, px_cnt in sub_patches:
            lid = f"{scene_id}_L{layer_counter:04d}"
            layer_counter += 1
            patches.append(
                RawLayerPatch(
                    layer_id=lid,
                    role=pending.role,
                    z_order=z_counter,
                    bbox=bbox,
                    pixels=pix,
                    mask=msk,
                    pixel_count=px_cnt,
                    support_variants=pending.support,
                )
            )
            z_counter += 1
            for v_idx in pending.support:
                variant_layer_ids[v_idx].append(lid)
        if on_progress is not None:
            on_progress(0.80 + 0.20 * (p_idx / total_pending))

    if on_progress is not None:
        on_progress(1.0)
    return patches, variant_layer_ids, mask_bboxes


@dataclass(slots=True)
class _OcclusionRunGroups:
    is_major_id: np.ndarray
    is_abs_id: np.ndarray
    is_sing_id: np.ndarray
    sorted_rel: np.ndarray
    multi_starts: np.ndarray
    multi_ends: np.ndarray


def _build_bit_to_majors(
    major_masks: list[int], mask_counts: dict[int, int]
) -> dict[int, list[int]]:
    sorted_majors = sorted(
        major_masks,
        key=lambda m: (m.bit_count(), mask_counts.get(m, 0)),
        reverse=True,
    )
    bit_to_majors: dict[int, list[int]] = defaultdict(list)
    for mask in sorted_majors:
        rem = mask
        while rem:
            lsb = rem & -rem
            bit_to_majors[lsb].append(mask)
            rem ^= lsb
    return bit_to_majors


def _collect_occlusion_run_groups(
    store: _CompactRunStore,
    major_set: set[int],
    bit_to_majors: dict[int, list[int]],
    num_active: int,
    allow_singletons: bool,
) -> _OcclusionRunGroups:
    """Group only columns containing an absorbable non-major run in a single sort."""
    id_to_mask = store.id_to_mask
    is_major_id = np.array([m in major_set for m in id_to_mask], dtype=bool)
    is_sing_id = np.array([m.bit_count() == 1 for m in id_to_mask], dtype=bool)
    is_abs_id = np.array(
        [
            (not is_major_id[i])
            and (allow_singletons or not is_sing_id[i])
            and any((p & m) == m for p in bit_to_majors.get(m & -m, ()))
            for i, m in enumerate(id_to_mask)
        ],
        dtype=bool,
    )
    empty_i = np.empty(0, dtype=np.intp)
    if store.cols.size == 0:
        return _OcclusionRunGroups(
            is_major_id, is_abs_id, is_sing_id, empty_i, empty_i, empty_i
        )

    abs_pos = np.flatnonzero(is_abs_id[store.mask_ids])
    if abs_pos.size == 0:
        return _OcclusionRunGroups(
            is_major_id, is_abs_id, is_sing_id, empty_i, empty_i, empty_i
        )

    col_has_abs = np.zeros(num_active, dtype=bool)
    col_has_abs[store.cols[abs_pos]] = True
    keep_id = is_major_id | is_sing_id | is_abs_id
    rel_pos = np.flatnonzero(col_has_abs[store.cols] & keep_id[store.mask_ids])
    if rel_pos.size == 0:
        return _OcclusionRunGroups(
            is_major_id, is_abs_id, is_sing_id, empty_i, empty_i, empty_i
        )

    rel_cols = store.cols[rel_pos]
    col_order = np.argsort(rel_cols, kind="mergesort")
    sorted_rel = rel_pos[col_order]
    sorted_cols = rel_cols[col_order]

    c_change = np.empty(sorted_cols.size, dtype=bool)
    c_change[0] = True
    c_change[1:] = sorted_cols[1:] != sorted_cols[:-1]
    c_starts = np.flatnonzero(c_change)
    c_counts = np.diff(np.append(c_starts, sorted_cols.size))
    multi_mask = c_counts >= 2
    multi_starts = c_starts[multi_mask]
    multi_ends = multi_starts + c_counts[multi_mask]
    return _OcclusionRunGroups(
        is_major_id=is_major_id,
        is_abs_id=is_abs_id,
        is_sing_id=is_sing_id,
        sorted_rel=sorted_rel,
        multi_starts=multi_starts,
        multi_ends=multi_ends,
    )


def _solve_occlusion_dag(
    evidence: dict[tuple[int, tuple[int, ...], int], int],
    major_masks: list[int],
    bit_to_majors: dict[int, list[int]],
) -> tuple[nx.DiGraph, dict[tuple[int, tuple[int, ...], int], int]]:
    """Build cycle-free occlusion DAG using O(1) incremental transitive-closure bitmasks."""
    z_dag: nx.DiGraph = nx.DiGraph()
    for mask in major_masks:
        z_dag.add_node(mask)
    if not evidence or len(major_masks) < 2:
        return z_dag, {}

    min_multi_count = (
        _OCCLUSION_NOISE_MIN_COUNT
        if len(evidence) > _MAX_OCCLUSION_EVIDENCE_KEYS
        else 1
    )
    ranked_evidence = [
        kv
        for kv in evidence.items()
        if kv[1]
        >= (_MIN_SINGLETON_OCCLUSION_PX if kv[0][0].bit_count() == 1 else min_multi_count)
    ]
    if not ranked_evidence:
        return z_dag, {}

    ranked_evidence.sort(
        key=lambda kv: (len(kv[0][1]) > 0, kv[1], kv[0]),
        reverse=True,
    )
    if len(ranked_evidence) > _MAX_OCCLUSION_EVIDENCE_KEYS:
        ranked_evidence = ranked_evidence[:_MAX_OCCLUSION_EVIDENCE_KEYS]

    mask_to_idx = {mask: idx for idx, mask in enumerate(major_masks)}
    v_cnt = len(major_masks)
    ancestors = [1 << idx for idx in range(v_cnt)]
    descendants = [1 << idx for idx in range(v_cnt)]

    # Maintain strict disjointness: absorbed_singletons & relied_singletons == empty
    absorb_map: dict[tuple[int, tuple[int, ...], int], int] = {}
    absorbed_singletons: set[int] = set()
    relied_singletons: set[int] = set()

    for key, _ in ranked_evidence:
        sub_mask, maj_tuple, sing_others = key
        is_sub_sing = sub_mask.bit_count() == 1
        if is_sub_sing and sub_mask in relied_singletons:
            continue

        maj_union = 0
        for bm in maj_tuple:
            maj_union |= bm
        cover_union = maj_union | sing_others

        for parent in bit_to_majors.get(sub_mask & -sub_mask, ()):
            if parent == sub_mask or (parent & sub_mask) != sub_mask:
                continue
            missing = parent & ~sub_mask
            if (missing & cover_union) != missing:
                continue

            singleton_relied_mask = missing & ~maj_union
            relied_bits: list[int] = []
            rem = singleton_relied_mask
            conflict = False
            while rem:
                lsb = rem & -rem
                if lsb in absorbed_singletons:
                    conflict = True
                    break
                relied_bits.append(lsb)
                rem ^= lsb
            if conflict:
                continue

            p_idx = mask_to_idx[parent]
            p_bit = 1 << p_idx
            occ_idxs = [mask_to_idx[b] for b in maj_tuple if (b & missing) != 0]
            if any((descendants[t_idx] & p_bit) != 0 for t_idx in occ_idxs):
                continue

            for t_idx in occ_idxs:
                z_dag.add_edge(parent, major_masks[t_idx])
                if (descendants[p_idx] & (1 << t_idx)) == 0:
                    anc_p = ancestors[p_idx]
                    desc_t = descendants[t_idx]
                    rem_a = anc_p
                    while rem_a:
                        lsb_a = rem_a & -rem_a
                        descendants[lsb_a.bit_length() - 1] |= desc_t
                        rem_a ^= lsb_a
                    rem_d = desc_t
                    while rem_d:
                        lsb_d = rem_d & -rem_d
                        ancestors[lsb_d.bit_length() - 1] |= anc_p
                        rem_d ^= lsb_d

            absorb_map[key] = parent
            if is_sub_sing:
                absorbed_singletons.add(sub_mask)
            relied_singletons.update(relied_bits)
            break

    return z_dag, absorb_map


def _solve_z_order_occlusions(
    active: ActiveMatrix,
    decomp: SupportDecomposition,
    major_masks: list[int],
    major_set: set[int],
    num_words: int,
) -> tuple[
    nx.DiGraph,
    dict[tuple[int, tuple[int, ...], int], int],
    _OcclusionRunGroups | None,
]:
    """Discover cycle-free occlusion merges where S subset A and A\\S covered by B or residuals."""
    if len(major_masks) < 2:
        z_dag: nx.DiGraph = nx.DiGraph()
        for mask in major_masks:
            z_dag.add_node(mask)
        if decomp.run_store is None:
            return z_dag, {}, None
        id_to_mask = decomp.run_store.id_to_mask
        empty_i = np.empty(0, dtype=np.intp)
        empty_b = np.zeros(len(id_to_mask), dtype=bool)
        return (
            z_dag,
            {},
            _OcclusionRunGroups(
                is_major_id=np.array([m in major_set for m in id_to_mask], dtype=bool),
                is_abs_id=empty_b,
                is_sing_id=empty_b,
                sorted_rel=empty_i,
                multi_starts=empty_i,
                multi_ends=empty_i,
            ),
        )

    _, num_active = active.data.shape
    sing_runs_total = sum(
        cnt for mask, cnt in decomp.mask_counts.items() if mask.bit_count() == 1
    )
    allow_singletons = sing_runs_total <= int(_MAX_SING_OCCLUSION_RATIO * num_active)
    bit_to_majors = _build_bit_to_majors(major_masks, decomp.mask_counts)

    # Keyed by exact (sub_mask, maj_tuple, singletons_other_mask) so every DAG edge is exact
    evidence: dict[tuple[int, tuple[int, ...], int], int] = defaultdict(int)
    run_groups: _OcclusionRunGroups | None = None

    if decomp.run_store is not None:
        store = decomp.run_store
        run_groups = _collect_occlusion_run_groups(
            store=store,
            major_set=major_set,
            bit_to_majors=bit_to_majors,
            num_active=num_active,
            allow_singletons=allow_singletons,
        )
        if run_groups.multi_starts.size > 0:
            rel_gids = store.mask_ids[run_groups.sorted_rel].tolist()
            id_to_mask = store.id_to_mask
            is_major_list = run_groups.is_major_id.tolist()
            is_abs_list = run_groups.is_abs_id.tolist()
            is_sing_list = run_groups.is_sing_id.tolist()
            for s_idx, e_idx in zip(
                run_groups.multi_starts.tolist(), run_groups.multi_ends.tolist()
            ):
                maj_list: list[int] = []
                abs_gids: list[int] = []
                sing_union = 0
                for g in rel_gids[s_idx:e_idx]:
                    if is_major_list[g]:
                        maj_list.append(id_to_mask[g])
                    else:
                        if is_abs_list[g]:
                            abs_gids.append(g)
                        if is_sing_list[g]:
                            sing_union |= id_to_mask[g]
                maj_tuple = tuple(sorted(maj_list)) if maj_list else ()
                for g in abs_gids:
                    sm = id_to_mask[g]
                    sing_others = sing_union & ~sm
                    if maj_tuple or sing_others:
                        evidence[(sm, maj_tuple, sing_others)] += 1
    else:
        for start in range(0, num_active, _CHUNK_PIXELS):
            end = min(num_active, start + _CHUNK_PIXELS)
            sub = np.asarray(active.data[:, start:end], dtype=np.uint32)
            chunk_runs = _extract_chunk_runs(sub, decomp.medoid_index, num_words)
            if len(chunk_runs.nonbase_cols) == 0:
                continue

            unique_ints, inv_idx = _unique_masks_to_ints(
                chunk_runs.nonbase_masks, num_words
            )
            is_major_u = np.array([m in major_set for m in unique_ints], dtype=bool)
            is_abs_u = np.array(
                [
                    (not is_major_u[u])
                    and (allow_singletons or m.bit_count() > 1)
                    and any((p & m) == m for p in bit_to_majors.get(m & -m, ()))
                    for u, m in enumerate(unique_ints)
                ],
                dtype=bool,
            )
            abs_positions = np.flatnonzero(is_abs_u[inv_idx])
            if len(abs_positions) == 0:
                continue

            run_is_major = is_major_u[inv_idx]
            maj_positions = np.flatnonzero(run_is_major)
            abs_cols_uniq = np.unique(chunk_runs.nonbase_cols[abs_positions])
            col_majors: dict[int, list[int]] = defaultdict(list)
            if len(maj_positions) > 0:
                maj_rel = np.isin(chunk_runs.nonbase_cols[maj_positions], abs_cols_uniq)
                for pos in maj_positions[maj_rel].tolist():
                    col_majors[int(chunk_runs.nonbase_cols[pos])].append(
                        unique_ints[int(inv_idx[pos])]
                    )

            is_sing_u = np.array([m.bit_count() == 1 for m in unique_ints], dtype=bool)
            sing_positions = np.flatnonzero(is_sing_u[inv_idx])
            col_singletons: dict[int, int] = defaultdict(int)
            if len(sing_positions) > 0:
                sing_rel = np.isin(chunk_runs.nonbase_cols[sing_positions], abs_cols_uniq)
                for pos in sing_positions[sing_rel].tolist():
                    col_singletons[int(chunk_runs.nonbase_cols[pos])] |= unique_ints[
                        int(inv_idx[pos])
                    ]

            col_maj_tuples: dict[int, tuple[int, ...]] = {
                col: tuple(sorted(mlist)) for col, mlist in col_majors.items()
            }

            for pos in abs_positions.tolist():
                col_local = int(chunk_runs.nonbase_cols[pos])
                sm = unique_ints[int(inv_idx[pos])]
                maj_tuple = col_maj_tuples.get(col_local, ())
                sing_others = col_singletons.get(col_local, 0) & ~sm
                if maj_tuple or sing_others:
                    evidence[(sm, maj_tuple, sing_others)] += 1

    z_dag, absorb_map = _solve_occlusion_dag(evidence, major_masks, bit_to_majors)
    return z_dag, absorb_map, run_groups


def _gather_patches_from_run_store(
    store: _CompactRunStore,
    active: ActiveMatrix,
    run_groups: _OcclusionRunGroups,
    absorb_map: dict[tuple[int, tuple[int, ...], int], int],
    outputs: tuple[
        dict[int, list[np.ndarray]],
        dict[int, list[np.ndarray]],
        dict[int, list[np.ndarray]],
        list[list[np.ndarray]],
        list[list[np.ndarray]],
        list[list[np.ndarray]],
    ],
) -> None:
    if store.cols.size == 0:
        return

    layer_ys, layer_xs, layer_vals, resid_ys, resid_xs, resid_vals = outputs
    id_to_mask = store.id_to_mask
    is_major_id = run_groups.is_major_id
    run_is_major = is_major_id[store.mask_ids]
    ec_ys = active.ever_changed_ys
    ec_xs = active.ever_changed_xs

    # 1. Vectorized grouping of all major runs by mask_id in a single sort
    maj_pos = np.flatnonzero(run_is_major)
    if maj_pos.size > 0:
        maj_gids = store.mask_ids[maj_pos]
        ord_m = np.argsort(maj_gids)
        sorted_pos = maj_pos[ord_m]
        sorted_gids = maj_gids[ord_m]
        splits = np.flatnonzero(sorted_gids[1:] != sorted_gids[:-1]) + 1
        starts = np.concatenate(([0], splits))
        ends = np.concatenate((splits, [sorted_gids.size]))
        for s_idx, e_idx in zip(starts.tolist(), ends.tolist()):
            m_int = id_to_mask[int(sorted_gids[s_idx])]
            pos_slice = sorted_pos[s_idx:e_idx]
            cols = store.cols[pos_slice]
            layer_ys[m_int].append(ec_ys[cols])
            layer_xs[m_int].append(ec_xs[cols])
            layer_vals[m_int].append(store.vals[pos_slice])

    # 2. Apply occlusion absorptions reusing the single pre-sorted run_groups slice
    absorbed_run_mask = np.zeros(store.cols.size, dtype=bool)
    if absorb_map and run_groups.multi_starts.size > 0:
        rel_pos_list = run_groups.sorted_rel.tolist()
        rel_gids = store.mask_ids[run_groups.sorted_rel].tolist()
        is_major_list = is_major_id.tolist()
        is_abs_list = run_groups.is_abs_id.tolist()
        is_sing_list = run_groups.is_sing_id.tolist()

        major_buckets: dict[int, list[int]] = defaultdict(list)
        for s_idx, e_idx in zip(
            run_groups.multi_starts.tolist(), run_groups.multi_ends.tolist()
        ):
            maj_list: list[int] = []
            abs_entries: list[tuple[int, int]] = []
            sing_union = 0
            for k in range(s_idx, e_idx):
                g = rel_gids[k]
                if is_major_list[g]:
                    maj_list.append(id_to_mask[g])
                else:
                    if is_abs_list[g]:
                        abs_entries.append((rel_pos_list[k], g))
                    if is_sing_list[g]:
                        sing_union |= id_to_mask[g]
            maj_tuple = tuple(sorted(maj_list)) if maj_list else ()
            for run_pos, g in abs_entries:
                m_int = id_to_mask[g]
                sing_others = sing_union & ~m_int
                target_major = absorb_map.get((m_int, maj_tuple, sing_others))
                if target_major is not None:
                    major_buckets[target_major].append(run_pos)

        for target_mask, pos_list in major_buckets.items():
            pos_arr = np.asarray(pos_list, dtype=np.intp)
            absorbed_run_mask[pos_arr] = True
            cols = store.cols[pos_arr]
            layer_ys[target_mask].append(ec_ys[cols])
            layer_xs[target_mask].append(ec_xs[cols])
            layer_vals[target_mask].append(store.vals[pos_arr])

    # 3. Route all remaining unabsorbed non-major runs in ONE vectorized sort
    unabs_pos = np.flatnonzero((~run_is_major) & (~absorbed_run_mask))
    if unabs_pos.size == 0:
        return
    gids = store.mask_ids[unabs_pos]
    ord_g = np.argsort(gids)
    s_pos = unabs_pos[ord_g]
    s_gids = gids[ord_g]
    splits = np.flatnonzero(s_gids[1:] != s_gids[:-1]) + 1
    starts = np.concatenate(([0], splits))
    ends = np.concatenate((splits, [s_gids.size]))
    for s_idx, e_idx in zip(starts.tolist(), ends.tolist()):
        m_int = id_to_mask[int(s_gids[s_idx])]
        pos_slice = s_pos[s_idx:e_idx]
        cols = store.cols[pos_slice]
        ys_s = ec_ys[cols]
        xs_s = ec_xs[cols]
        vals_s = store.vals[pos_slice]
        rem = m_int
        while rem:
            lsb = rem & -rem
            var_idx = lsb.bit_length() - 1
            resid_ys[var_idx].append(ys_s)
            resid_xs[var_idx].append(xs_s)
            resid_vals[var_idx].append(vals_s)
            rem ^= lsb


def _topological_mask_order(
    z_dag: nx.DiGraph, major_masks: list[int], mask_counts: dict[int, int]
) -> list[int]:
    order_key = {
        m: (-m.bit_count(), -mask_counts.get(m, 0), m) for m in major_masks
    }
    return list(nx.lexicographical_topological_sort(z_dag, key=lambda m: order_key[m]))


@dataclass(frozen=True, slots=True)
class _MergedBoxCluster:
    y0: int
    x0: int
    y1: int
    x1: int
    area: int
    components: tuple[int, ...]


@dataclass(slots=True)
class _SplitPlan:
    bbox: BBox
    snapshots: dict[int, tuple[int, tuple[_MergedBoxCluster, ...]]]
    comp_indices: np.ndarray | None
    num_components: int


@dataclass(slots=True)
class _PendingLogicalLayer:
    role: LayerRole
    support: tuple[int, ...]
    ys: np.ndarray
    xs: np.ndarray
    vals: np.ndarray
    plan: _SplitPlan


def _build_split_plan(
    ys: np.ndarray,
    xs: np.ndarray,
    max_boxes: int = _MAX_GRID_SPLIT_BOXES,
) -> _SplitPlan:
    bbox = _tight_bbox(ys, xs)
    px_count = len(ys)
    snapshots: dict[int, tuple[int, tuple[_MergedBoxCluster, ...]]] = {
        1: (bbox.area, ())
    }
    if max_boxes <= 1 or not (bbox.area > 8 * px_count and bbox.area > 250_000):
        return _SplitPlan(
            bbox=bbox, snapshots=snapshots, comp_indices=None, num_components=0
        )

    cell = _GRID_CELL
    rel_y = ys - bbox.y
    rel_x = xs - bbox.x
    while True:
        grid_h = (bbox.height + cell - 1) // cell
        grid_w = (bbox.width + cell - 1) // cell
        grid = np.zeros((grid_h, grid_w), dtype=np.uint8)
        gy = rel_y // cell
        gx = rel_x // cell
        grid[gy, gx] = 1
        num_labels, labels = cv2.connectedComponents(grid, connectivity=8)
        n_comp = num_labels - 1
        if n_comp <= _MAX_RAW_GRID_ISLANDS or cell >= 256:
            break
        cell *= 2

    if n_comp < 2:
        return _SplitPlan(
            bbox=bbox, snapshots=snapshots, comp_indices=None, num_components=0
        )

    c_idx = (labels[gy, gx] - 1).astype(np.int32, copy=False)
    int_max = np.iinfo(np.int32).max
    y0s = np.full(n_comp, int_max, dtype=np.int32)
    x0s = np.full(n_comp, int_max, dtype=np.int32)
    y1s = np.full(n_comp, -1, dtype=np.int32)
    x1s = np.full(n_comp, -1, dtype=np.int32)
    np.minimum.at(y0s, c_idx, ys)
    np.minimum.at(x0s, c_idx, xs)
    np.maximum.at(y1s, c_idx, ys)
    np.maximum.at(x1s, c_idx, xs)

    alive: dict[int, _MergedBoxCluster] = {}
    total_area = 0
    for i in range(n_comp):
        y1 = int(y1s[i])
        if y1 < 0:
            continue
        y0, x0, x1 = int(y0s[i]), int(x0s[i]), int(x1s[i])
        area = (y1 - y0 + 1) * (x1 - x0 + 1)
        alive[i] = _MergedBoxCluster(y0, x0, y1, x1, area, (i,))
        total_area += area

    if len(alive) < 2:
        return _SplitPlan(
            bbox=bbox, snapshots=snapshots, comp_indices=None, num_components=0
        )

    if len(alive) <= max_boxes:
        snapshots[len(alive)] = (total_area, tuple(alive.values()))

    heap: list[tuple[int, int, int]] = []
    live_ids = list(alive)
    for idx_a in range(len(live_ids)):
        id_a = live_ids[idx_a]
        ba = alive[id_a]
        for idx_b in range(idx_a + 1, len(live_ids)):
            id_b = live_ids[idx_b]
            bb = alive[id_b]
            uy0 = ba.y0 if ba.y0 < bb.y0 else bb.y0
            ux0 = ba.x0 if ba.x0 < bb.x0 else bb.x0
            uy1 = ba.y1 if ba.y1 > bb.y1 else bb.y1
            ux1 = ba.x1 if ba.x1 > bb.x1 else bb.x1
            cost = (uy1 - uy0 + 1) * (ux1 - ux0 + 1) - ba.area - bb.area
            heap.append((cost, id_a, id_b))
    heapq.heapify(heap)

    next_id = n_comp
    while len(alive) > 1 and heap:
        cost, id_a, id_b = heapq.heappop(heap)
        if id_a not in alive or id_b not in alive:
            continue
        ba = alive.pop(id_a)
        bb = alive.pop(id_b)
        uy0 = ba.y0 if ba.y0 < bb.y0 else bb.y0
        ux0 = ba.x0 if ba.x0 < bb.x0 else bb.x0
        uy1 = ba.y1 if ba.y1 > bb.y1 else bb.y1
        ux1 = ba.x1 if ba.x1 > bb.x1 else bb.x1
        merged_area = (uy1 - uy0 + 1) * (ux1 - ux0 + 1)
        merged = _MergedBoxCluster(
            uy0, ux0, uy1, ux1, merged_area, ba.components + bb.components
        )
        total_area += cost

        for other_id, bo in alive.items():
            cy0 = uy0 if uy0 < bo.y0 else bo.y0
            cx0 = ux0 if ux0 < bo.x0 else bo.x0
            cy1 = uy1 if uy1 > bo.y1 else bo.y1
            cx1 = ux1 if ux1 > bo.x1 else bo.x1
            new_cost = (cy1 - cy0 + 1) * (cx1 - cx0 + 1) - merged_area - bo.area
            heapq.heappush(heap, (new_cost, other_id, next_id))

        alive[next_id] = merged
        next_id += 1
        if 2 <= len(alive) <= max_boxes:
            snapshots[len(alive)] = (total_area, tuple(alive.values()))

    return _SplitPlan(
        bbox=bbox,
        snapshots=snapshots,
        comp_indices=c_idx,
        num_components=n_comp,
    )


def choose_scene_split_counts(
    area_curves: list[dict[int, int]],
    min_saving_px: int = _MIN_SPLIT_SAVING_PX,
    max_boxes: int = _MAX_GRID_SPLIT_BOXES,
) -> list[int]:
    """Select per-layer split counts via scene-adaptive fixed-point cost optimization.

    Minimizes `A(k) + lambda * (k - 1)` globally over `k = 1..max_boxes` per layer so
    multi-character valleys (e.g. 3 characters at k=2) are traversed cleanly, then
    raises `lambda = max(min_saving_px, A / L)` until convergence so low-payoff
    scenes never incur a net layer-vs-area deficit (`(A_1 / A) / (L / L_1) < 1.0`).

    Args:
        area_curves: Per-layer mapping of `{sub_box_count: total_bbox_area_px}`.
        min_saving_px: Minimum empty pixels saved per added sub-layer.
        max_boxes: Maximum sub-boxes permitted for any single logical layer.

    Returns:
        List of chosen box counts `k >= 1`, one per entry in `area_curves`.
    """
    if not area_curves:
        return []

    lam = float(min_saving_px)
    chosen = [1] * len(area_curves)
    for _ in range(8):
        next_chosen: list[int] = []
        tot_a = 0
        tot_l = 0
        for curve in area_curves:
            a1 = curve[1]
            max_split_area = int(a1 * _MAX_SPLIT_AREA_RATIO)
            best_k = 1
            best_j = float(a1)
            for k in sorted(curve):
                if k > max_boxes:
                    continue
                area = curve[k]
                if k > 1 and area > max_split_area:
                    continue
                cost_j = area + lam * (k - 1)
                if cost_j < best_j:
                    best_j = cost_j
                    best_k = k
            next_chosen.append(best_k)
            tot_a += curve[best_k]
            tot_l += best_k
        if next_chosen == chosen:
            break
        chosen = next_chosen
        new_lam = max(float(min_saving_px), tot_a / max(1, tot_l))
        if abs(new_lam - lam) < 1.0:
            break
        lam = new_lam

    base_l = len(area_curves)
    base_a = sum(curve[1] for curve in area_curves)
    fin_l = sum(chosen)
    fin_a = sum(curve[k] for curve, k in zip(area_curves, chosen))
    if (base_a / max(1, fin_a)) / (fin_l / max(1, base_l)) < 1.0:
        return [1] * base_l
    return chosen


def _rasterize_from_split_plan(
    layer: _PendingLogicalLayer,
    chosen_k: int,
    channels: int,
) -> list[tuple[BBox, np.ndarray, np.ndarray, int]]:
    plan = layer.plan
    if (
        chosen_k <= 1
        or plan.comp_indices is None
        or chosen_k not in plan.snapshots
        or not plan.snapshots[chosen_k][1]
    ):
        return [
            _rasterize_single_patch(plan.bbox, layer.ys, layer.xs, layer.vals, channels)
        ]

    clusters = plan.snapshots[chosen_k][1]
    comp_to_group = np.empty(plan.num_components, dtype=np.int32)
    for g_idx, cluster in enumerate(clusters):
        for orig_c in cluster.components:
            comp_to_group[orig_c] = g_idx

    pt_group = comp_to_group[plan.comp_indices]
    out: list[tuple[BBox, np.ndarray, np.ndarray, int]] = []
    for g_idx, cluster in enumerate(clusters):
        sel = pt_group == g_idx
        sub_bbox = BBox(
            x=cluster.x0,
            y=cluster.y0,
            width=cluster.x1 - cluster.x0 + 1,
            height=cluster.y1 - cluster.y0 + 1,
        )
        out.append(
            _rasterize_single_patch(
                sub_bbox, layer.ys[sel], layer.xs[sel], layer.vals[sel], channels
            )
        )
    return out


def _rasterize_single_patch(
    bbox: BBox,
    ys: np.ndarray,
    xs: np.ndarray,
    vals: np.ndarray,
    channels: int,
) -> tuple[BBox, np.ndarray, np.ndarray, int]:
    local_y = ys - bbox.y
    local_x = xs - bbox.x
    pixels = np.zeros((bbox.height, bbox.width, channels), dtype=np.uint8)
    mask = np.zeros((bbox.height, bbox.width), dtype=bool)
    mask[local_y, local_x] = True
    _unpack_pixels_into_canvas(pixels, local_y, local_x, vals, channels)
    return bbox, pixels, mask, int(mask.sum())


def _group_resolution_buckets(
    discovered: list[DiscoveredImage], config: PackConfig
) -> tuple[dict[tuple[str, int, int], list[DiscoveredImage]], list[tuple[str, int, int]]]:
    buckets: dict[tuple[str, int, int], list[DiscoveredImage]] = defaultdict(list)
    bucket_order: list[tuple[str, int, int]] = []
    for item in discovered:
        folder_key = (
            _top_level_subfolder(item.relative_path)
            if config.split_subfolders
            else ""
        )
        key = (folder_key, item.width, item.height)
        if key not in buckets:
            bucket_order.append(key)
        buckets[key].append(item)
    return buckets, bucket_order


def _cluster_and_scan_bucket(
    items: list[DiscoveredImage],
    config: PackConfig,
    on_scan_batch: Callable[[int], None] | None = None,
    on_cluster_frac: Callable[[float], None] | None = None,
) -> list[
    tuple[
        list[DiscoveredImage],
        tuple[int, np.ndarray, np.ndarray, tuple[ScannedVariantInfo, ...]] | None,
        dict[Path, tuple[ScannedVariantInfo, bool]] | None,
    ]
]:
    count = len(items)
    first = load_image(items[0])
    ref_pixels = first.pixels
    height, width = items[0].height, items[0].width
    ever_changed = np.zeros((height, width), dtype=bool)
    all_opaque = _is_opaque(ref_pixels)

    fps: list[_SceneFingerprint | None] = [None] * count
    infos: list[ScannedVariantInfo | None] = [None] * count
    opaques: list[bool] = [False] * count
    fps[0] = _compute_fingerprint_from_pixels(ref_pixels)
    infos[0] = _to_scanned_info(0, first)
    opaques[0] = all_opaque
    if on_scan_batch is not None:
        on_scan_batch(1)

    workers = _resolve_io_workers(config.max_workers, count - 1)

    def _load_fp_and_diff(
        idx: int,
    ) -> tuple[int, _SceneFingerprint, ScannedVariantInfo, np.ndarray, bool]:
        loaded = load_image(items[idx])
        fp = _compute_fingerprint_from_pixels(loaded.pixels)
        diff = _pixels_differ_mask(loaded.pixels, ref_pixels)
        opaque = _is_opaque(loaded.pixels)
        return idx, fp, _to_scanned_info(idx, loaded), diff, opaque

    for idx, fp, info, diff, opaque in _iter_parallel_bounded(
        range(1, count), _load_fp_and_diff, workers
    ):
        fps[idx] = fp
        infos[idx] = info
        opaques[idx] = opaque
        if not opaque:
            all_opaque = False
        ever_changed |= diff
        if on_scan_batch is not None:
            on_scan_batch(1)

    final_fps = [fp for fp in fps if fp is not None]
    final_infos = [info for info in infos if info is not None]
    index_groups = _cluster_fingerprints(
        final_fps, config, on_progress=on_cluster_frac
    )

    if len(index_groups) == 1:
        storage_channels = 3 if all_opaque else 4
        ref_canvas = (
            np.ascontiguousarray(ref_pixels[:, :, :3])
            if storage_channels == 3
            else _ensure_rgba(ref_pixels)
        )
        return [
            (
                items,
                (storage_channels, ever_changed, ref_canvas, tuple(final_infos)),
                None,
            )
        ]

    info_lookup = {
        items[i].abs_path: (final_infos[i], opaques[i]) for i in range(count)
    }
    return [([items[i] for i in group], None, info_lookup) for group in index_groups]


def _scan_scene_with_pre_infos(
    scene_input: SceneInput,
    info_lookup: dict[Path, tuple[ScannedVariantInfo, bool]],
    max_workers: int | None,
) -> SceneScanResult:
    entries = list(scene_input.images)
    reindexed: list[ScannedVariantInfo] = []
    all_opaque = True
    for idx, entry in enumerate(entries):
        old_info, is_op = info_lookup[entry.abs_path]
        if not is_op:
            all_opaque = False
        reindexed.append(
            ScannedVariantInfo(
                variant_id=idx,
                abs_path=old_info.abs_path,
                relative_path=old_info.relative_path,
                source_format=old_info.source_format,
                export_mode=old_info.export_mode,
                pixel_sha256=old_info.pixel_sha256,
                mtime_ns=old_info.mtime_ns,
                file_size=old_info.file_size,
                raw_metadata=old_info.raw_metadata,
                fast_png_bgr=old_info.fast_png_bgr,
            )
        )

    storage_channels = 3 if all_opaque else 4
    first_raw, first_bgr = _load_pixels_for_active_matrix(entries[0], reindexed[0])
    ref_pixels = _bgr_to_rgb_if_needed(first_raw, first_bgr)
    ever_changed = np.zeros((scene_input.height, scene_input.width), dtype=bool)

    if len(entries) > 1:
        workers = _resolve_io_workers(max_workers, len(entries) - 1)

        def _diff_one(idx: int) -> np.ndarray:
            raw_px, is_bgr = _load_pixels_for_active_matrix(entries[idx], reindexed[idx])
            px = _bgr_to_rgb_if_needed(raw_px, is_bgr)
            return _pixels_differ_mask(px, ref_pixels)

        for diff in _iter_parallel_bounded(range(1, len(entries)), _diff_one, workers):
            ever_changed |= diff

    ref_canvas = (
        np.ascontiguousarray(ref_pixels[:, :, :3])
        if storage_channels == 3
        else _ensure_rgba(ref_pixels)
    )
    return SceneScanResult(
        scene_input=scene_input,
        storage_channels=storage_channels,
        ever_changed=ever_changed,
        reference_canvas=ref_canvas,
        variants=tuple(reindexed),
    )


def _cluster_fingerprints(
    fps: list[_SceneFingerprint],
    config: PackConfig,
    on_progress: Callable[[float], None] | None = None,
) -> list[list[int]]:
    count = len(fps)
    edge_mat = np.stack([fp.edge_vec for fp in fps], axis=0)
    edge_sim = edge_mat @ edge_mat.T

    parent = list(range(count))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    ori_mat = np.stack([fp.grad_ori_vec for fp in fps], axis=0)
    ori_sim = ori_mat @ ori_mat.T

    high_edge_thr = max(config.scene_edge_threshold, _SCENE_HIGH_EDGE_THRESHOLD)
    high_ori_thr = (
        _SCENE_HIGH_ORI_THRESHOLD
        if config.scene_edge_threshold <= 0.45
        else min(0.99, _SCENE_HIGH_ORI_THRESHOLD + (config.scene_edge_threshold - 0.45))
    )
    direct_mask = np.triu((edge_sim >= high_edge_thr) & (ori_sim >= high_ori_thr), k=1)
    edge_rows, edge_cols = np.nonzero(direct_mask)
    for i_idx, j_idx in zip(edge_rows.tolist(), edge_cols.tolist()):
        _union(i_idx, j_idx)

    # Borderline edge_sim or gradient-orientation matches must pass a fast affine
    # overlay check so unrelated full-page narration/text frames never chain scenes.
    last_pct = -1

    def _report_frac(frac: float) -> None:
        nonlocal last_pct
        if on_progress is None:
            return
        pct = int(min(1.0, max(0.0, frac)) * 100)
        if pct > last_pct:
            last_pct = pct
            on_progress(min(1.0, max(0.0, frac)))

    has_unmerged = len({_find(idx) for idx in range(count)}) > 1
    exact_start = 0.0
    if has_unmerged and config.scene_edge_threshold < 1.0:
        cand_mask = np.triu(edge_sim >= config.scene_edge_threshold, k=1) & ~direct_mask
        ori_threshold = (
            _SCENE_GRAD_ORI_THRESHOLD
            if config.scene_edge_threshold <= 0.45
            else min(
                0.99, _SCENE_GRAD_ORI_THRESHOLD + (config.scene_edge_threshold - 0.45)
            )
        )
        cand_mask |= np.triu(ori_sim >= ori_threshold, k=1) & ~direct_mask
        cand_rows, cand_cols = np.nonzero(cand_mask)
        total_cands = len(cand_rows)
        if total_cands > 0:
            exact_start = 0.2
            stride = max(1, total_cands // 20)
            for c_pos, (i_idx, j_idx) in enumerate(
                zip(cand_rows.tolist(), cand_cols.tolist()), start=1
            ):
                if _find(i_idx) != _find(j_idx) and _pair_passes_affine_overlay(
                    fps[i_idx], fps[j_idx]
                ):
                    _union(i_idx, j_idx)
                if on_progress is not None and (
                    c_pos % stride == 0 or c_pos == total_cands
                ):
                    _report_frac(exact_start * (c_pos / total_cands))
        has_unmerged = len({_find(idx) for idx in range(count)}) > 1

    # Check whether any cross-component pairs still need exact pixel-diff verification
    if has_unmerged:
        grids = np.stack([fp.grid_rgb for fp in fps], axis=0)
        gh, gw = grids.shape[1], grids.shape[2]
        num_px = gh * gw
        flat_rgb = grids.reshape(count, num_px, 3)
        u32_mat = (
            flat_rgb[:, :, 0].astype(np.uint32)
            | (flat_rgb[:, :, 1].astype(np.uint32) << np.uint32(8))
            | (flat_rgb[:, :, 2].astype(np.uint32) << np.uint32(16))
        )
        white_mat = flat_rgb.min(axis=2) >= _SCENE_EXTREME_WHITE
        black_mat = flat_rgb.max(axis=2) <= _SCENE_EXTREME_BLACK
        tex_mat = np.stack([fp.textured_mask.ravel() for fp in fps], axis=0)

        # Coarse 32x32 exact-diff pre-screen cuts O(N^2 * 65K) bandwidth by ~64x
        # on 1000+ image buckets while keeping full-grid verification exact.
        use_coarse = num_px > 2048 and config.scene_diff_threshold < 0.96
        if use_coarse:
            sy = max(1, gh // 32)
            sx = max(1, gw // 32)
            c_idx = np.arange(num_px, dtype=np.intp).reshape(gh, gw)[::sy, ::sx].ravel()
            c_u32 = np.ascontiguousarray(u32_mat[:, c_idx])
            c_white = np.ascontiguousarray(white_mat[:, c_idx])
            c_black = np.ascontiguousarray(black_mat[:, c_idx])
            c_tex = np.ascontiguousarray(tex_mat[:, c_idx])
            c_num_px = int(c_idx.size)
            c_thr = min(0.99, config.scene_diff_threshold + 0.04)
            batch_size = 64
        else:
            c_u32 = u32_mat
            c_white = white_mat
            c_black = black_mat
            c_tex = tex_mat
            c_num_px = num_px
            c_thr = config.scene_diff_threshold
            batch_size = 16

        total_pairs = max(1, count * (count - 1) // 2)
        exact_span = 1.0 - exact_start

        for i in range(count):
            root_i = _find(i)
            cand_js = [j for j in range(i + 1, count) if _find(j) != root_i]
            if not cand_js:
                if on_progress is not None:
                    done_pairs = (i + 1) * (2 * count - i - 2) // 2
                    _report_frac(exact_start + exact_span * (done_pairs / total_pairs))
                continue
            tex_i = tex_mat[i]
            w_i = white_mat[i]
            b_i = black_mat[i]
            u32_i = u32_mat[i]
            c_tex_i = c_tex[i]
            c_w_i = c_white[i]
            c_b_i = c_black[i]
            c_u32_i = c_u32[i]

            for b_start in range(0, len(cand_js), batch_size):
                root_i = _find(i)
                batch_js = [
                    j for j in cand_js[b_start : b_start + batch_size] if _find(j) != root_i
                ]
                if not batch_js:
                    continue
                js_arr = np.asarray(batch_js, dtype=np.intp)
                if use_coarse:
                    c_active = c_tex_i | c_tex[js_arr]
                    c_act_cnts = np.count_nonzero(c_active, axis=1)
                    c_both_ext = (c_w_i & c_white[js_arr]) | (c_b_i & c_black[js_arr])
                    c_inf = c_active & ~c_both_ext
                    c_inf_cnts = np.count_nonzero(c_inf, axis=1)
                    c_diff_px = c_u32_i != c_u32[js_arr]
                    c_inf_diff = np.count_nonzero(c_diff_px & c_inf, axis=1)
                    keep_mask = np.where(
                        c_act_cnts > 0,
                        np.where(
                            c_inf_cnts > 0,
                            c_inf_diff <= c_thr * c_inf_cnts,
                            False,
                        ),
                        np.count_nonzero(c_diff_px, axis=1) <= c_thr * c_num_px,
                    )
                    if not np.any(keep_mask):
                        continue
                    batch_js = [
                        batch_js[k] for k in np.nonzero(keep_mask)[0].tolist()
                    ]
                    js_arr = np.asarray(batch_js, dtype=np.intp)

                active = tex_i | tex_mat[js_arr]
                act_cnts = np.count_nonzero(active, axis=1)
                both_ext = (w_i & white_mat[js_arr]) | (b_i & black_mat[js_arr])
                informative = active & ~both_ext
                inf_cnts = np.count_nonzero(informative, axis=1)
                diff_px = u32_i != u32_mat[js_arr]
                inf_diff_cnts = np.count_nonzero(diff_px & informative, axis=1)

                for b_idx, j in enumerate(batch_js):
                    if _find(i) == _find(j):
                        continue
                    if int(act_cnts[b_idx]) > 0:
                        inf_c = int(inf_cnts[b_idx])
                        diff = (
                            float(int(inf_diff_cnts[b_idx]) / inf_c)
                            if inf_c > 0
                            else 1.0
                        )
                    else:
                        diff = float(np.count_nonzero(diff_px[b_idx]) / num_px)
                    if diff <= config.scene_diff_threshold:
                        _union(i, j)

            if on_progress is not None:
                done_pairs = (i + 1) * (2 * count - i - 2) // 2
                _report_frac(exact_start + exact_span * (done_pairs / total_pairs))

    _report_frac(1.0)
    comps: dict[int, list[int]] = defaultdict(list)
    for idx in range(count):
        comps[_find(idx)].append(idx)
    return [comps[root] for root in sorted(comps)]


def _fit_trimmed_linear_1d(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Fit y = slope * x + intercept with 4 trimmed least-squares passes."""
    mask = np.ones(x.shape[0], dtype=bool)
    slope = 1.0
    intercept = 0.0
    for _ in range(4):
        xm = x[mask]
        ym = y[mask]
        if xm.shape[0] < 64:
            break
        var_x = float(np.var(xm))
        if var_x < 1e-3:
            break
        mx = float(xm.mean())
        my = float(ym.mean())
        slope = float(np.mean((xm - mx) * (ym - my)) / var_x)
        intercept = my - slope * mx
        err = np.abs(y - (slope * x + intercept))
        mask = err <= max(_SCENE_AFFINE_MAX_RESIDUAL, float(np.percentile(err, 60)))
    return slope, intercept


def _pair_passes_affine_overlay(
    fp_a: _SceneFingerprint, fp_b: _SceneFingerprint
) -> bool:
    """Return True if one fingerprint is a uniform RGB affine overlay of the other."""
    gh, gw = fp_a.grid_rgb.shape[:2]
    sy = max(1, gh // 64)
    sx = max(1, gw // 64)
    g1 = fp_a.grid_rgb[::sy, ::sx].reshape(-1, 3).astype(np.float32)
    g2 = fp_b.grid_rgb[::sy, ::sx].reshape(-1, 3).astype(np.float32)
    t1 = fp_a.textured_mask[::sy, ::sx].ravel()
    t2 = fp_b.textured_mask[::sy, ::sx].ravel()

    for src, dst, tex in ((g1, g2, t1), (g2, g1, t2)):
        both_ext = (
            (src.min(axis=1) >= _SCENE_EXTREME_WHITE)
            & (dst.min(axis=1) >= _SCENE_EXTREME_WHITE)
        ) | (
            (src.max(axis=1) <= _SCENE_EXTREME_BLACK)
            & (dst.max(axis=1) <= _SCENE_EXTREME_BLACK)
        )
        valid = tex & ~both_ext
        if int(np.count_nonzero(valid)) < 100:
            continue
        sv = src[valid]
        dv = dst[valid]
        if float(sv.std()) < 15.0:
            continue

        # Fast 1-channel luminance pre-screen rejects unrelated pairs in ~0.05 ms
        sv_luma = sv.mean(axis=1)
        dv_luma = dv.mean(axis=1)
        l_slope, l_int = _fit_trimmed_linear_1d(sv_luma, dv_luma)
        if l_slope < 0.05 or l_slope > 1.05:
            continue
        l_pred = np.clip(l_slope * sv_luma + l_int, 0.0, 255.0)
        l_inliers = np.abs(dv_luma - l_pred) <= (_SCENE_AFFINE_MAX_RESIDUAL + 2.0)
        if float(l_inliers.mean()) < (_SCENE_AFFINE_MIN_INLIERS - 0.05):
            continue

        pred = np.empty_like(dv)
        valid_slopes = True
        for ch in range(3):
            slope, intercept = _fit_trimmed_linear_1d(sv[:, ch], dv[:, ch])
            if slope < 0.05 or slope > 1.05:
                valid_slopes = False
                break
            pred[:, ch] = np.clip(slope * sv[:, ch] + intercept, 0.0, 255.0)
        if not valid_slopes:
            continue

        inliers = np.abs(dv - pred).max(axis=1) <= _SCENE_AFFINE_MAX_RESIDUAL
        if float(inliers.mean()) < _SCENE_AFFINE_MIN_INLIERS:
            continue

        min_corr = 1.0
        for ch in range(3):
            sc = sv[inliers, ch]
            dc = dv[inliers, ch]
            if float(sc.std()) <= 5.0 or float(dc.std()) <= 1.0:
                min_corr = 0.0
                break
            corr = float(np.corrcoef(sc, dc)[0, 1])
            if corr < min_corr:
                min_corr = corr
        if min_corr >= _SCENE_AFFINE_MIN_CORR:
            return True
    return False


def _compute_fingerprint_from_pixels(
    pixels: np.ndarray, thumb_256: np.ndarray | None = None
) -> _SceneFingerprint:
    rgb = pixels[:, :, :3] if pixels.shape[2] == 4 else pixels
    height, width, _ = rgb.shape
    step_y = max(1, height // 256)
    step_x = max(1, width // 256)
    grid_rgb = np.ascontiguousarray(rgb[::step_y, ::step_x])

    # Identify non-flat (textured) pixels so uniform white/black margins do not false-merge
    textured = np.zeros(grid_rgb.shape[:2], dtype=bool)
    if grid_rgb.shape[1] > 1:
        dx = np.max(
            np.abs(grid_rgb[:, 1:].astype(np.int16) - grid_rgb[:, :-1].astype(np.int16)),
            axis=2,
        )
        textured[:, 1:] |= dx > 2
        textured[:, :-1] |= dx > 2
    if grid_rgb.shape[0] > 1:
        dy = np.max(
            np.abs(grid_rgb[1:, :].astype(np.int16) - grid_rgb[:-1, :].astype(np.int16)),
            axis=2,
        )
        textured[1:, :] |= dy > 2
        textured[:-1, :] |= dy > 2

    if thumb_256 is not None:
        gray_256 = cv2.cvtColor(
            thumb_256[:, :, :3], cv2.COLOR_RGB2GRAY
        ).astype(np.float32)
    else:
        gray_src = (
            cv2.cvtColor(pixels, cv2.COLOR_RGBA2GRAY)
            if pixels.shape[2] == 4
            else cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        )
        gray_256 = cv2.resize(
            gray_src,
            (256, 256),
            interpolation=cv2.INTER_AREA,
        ).astype(np.float32)
    sobel_x = cv2.Sobel(gray_256, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray_256, cv2.CV_32F, 0, 1, ksize=3)
    edge = cv2.magnitude(sobel_x, sobel_y).ravel()
    edge = edge - float(edge.mean())
    norm = float(np.linalg.norm(edge))
    if norm > 1e-6:
        edge = edge / norm

    gray_128 = cv2.resize(
        gray_256,
        (_SCENE_GRAD_ORI_SIZE, _SCENE_GRAD_ORI_SIZE),
        interpolation=cv2.INTER_AREA,
    )
    ori_sx = cv2.Sobel(gray_128, cv2.CV_32F, 1, 0, ksize=3).ravel()
    ori_sy = cv2.Sobel(gray_128, cv2.CV_32F, 0, 1, ksize=3).ravel()
    ori_denom = np.hypot(ori_sx, ori_sy) + _SCENE_GRAD_ORI_FLOOR
    ori_vec = np.concatenate((ori_sx / ori_denom, ori_sy / ori_denom))
    ori_vec = ori_vec - float(ori_vec.mean())
    ori_norm = float(np.linalg.norm(ori_vec))
    if ori_norm > 1e-6:
        ori_vec = ori_vec / ori_norm

    return _SceneFingerprint(
        grid_rgb=grid_rgb,
        textured_mask=textured,
        edge_vec=edge.astype(np.float32),
        grad_ori_vec=ori_vec.astype(np.float32),
    )


def _build_dedupe_thumb(pixels: np.ndarray, is_opaque: bool) -> np.ndarray:
    src = pixels[:, :, :3] if is_opaque else _ensure_rgba(pixels)
    h, w = src.shape[:2]
    interp = (
        cv2.INTER_AREA
        if h >= _DEDUPE_THUMB_SIZE and w >= _DEDUPE_THUMB_SIZE
        else cv2.INTER_LINEAR
    )
    return cv2.resize(
        src,
        (_DEDUPE_THUMB_SIZE, _DEDUPE_THUMB_SIZE),
        interpolation=interp,
    )


def _scan_singleton_bucket(entry: DiscoveredImage) -> _ScannedResBucket:
    loaded = load_image(entry)
    opaque = _is_opaque(loaded.pixels)
    thumb = _build_dedupe_thumb(loaded.pixels, opaque)
    fp = _compute_fingerprint_from_pixels(loaded.pixels, thumb)
    rec = _CuratedScanRecord(
        entry=entry,
        info=_to_scanned_info(0, loaded),
        is_opaque=opaque,
        fingerprint=fp,
        thumb_256=thumb,
    )
    return _ScannedResBucket(
        width=entry.width,
        height=entry.height,
        records=[rec],
        ref_path=entry.abs_path,
        ref_pixels=None,
        ever_changed=None,
    )


def _scan_resolution_bucket(
    items: list[DiscoveredImage],
    max_workers: int | None,
    retain_canvas: bool = True,
    on_batch: Callable[[int], None] | None = None,
) -> _ScannedResBucket:
    count = len(items)
    first = load_image(items[0])
    ref_pixels = first.pixels
    width, height = items[0].width, items[0].height
    ever_changed: np.ndarray | None = (
        np.zeros((height, width), dtype=bool) if retain_canvas else None
    )
    first_opaque = _is_opaque(ref_pixels)
    first_thumb = _build_dedupe_thumb(ref_pixels, first_opaque)
    first_fp = _compute_fingerprint_from_pixels(ref_pixels, first_thumb)

    records: list[_CuratedScanRecord | None] = [None] * count
    records[0] = _CuratedScanRecord(
        entry=items[0],
        info=_to_scanned_info(0, first),
        is_opaque=first_opaque,
        fingerprint=first_fp,
        thumb_256=first_thumb,
    )
    if on_batch is not None:
        on_batch(1)

    if count > 1:
        workers = _resolve_io_workers(max_workers, count - 1)

        def _scan_one(idx: int) -> tuple[int, _CuratedScanRecord, np.ndarray | None]:
            loaded = load_image(items[idx])
            opaque = _is_opaque(loaded.pixels)
            thumb = _build_dedupe_thumb(loaded.pixels, opaque)
            fp = _compute_fingerprint_from_pixels(loaded.pixels, thumb)
            diff = (
                _pixels_differ_mask(loaded.pixels, ref_pixels)
                if retain_canvas
                else None
            )
            rec = _CuratedScanRecord(
                entry=items[idx],
                info=_to_scanned_info(idx, loaded),
                is_opaque=opaque,
                fingerprint=fp,
                thumb_256=thumb,
            )
            return idx, rec, diff

        for idx, rec, diff in _iter_parallel_bounded(
            range(1, count), _scan_one, workers
        ):
            records[idx] = rec
            if ever_changed is not None and diff is not None:
                ever_changed |= diff
            if on_batch is not None:
                on_batch(1)

    final_records = [r for r in records if r is not None]
    return _ScannedResBucket(
        width=width,
        height=height,
        records=final_records,
        ref_path=items[0].abs_path,
        ref_pixels=ref_pixels if retain_canvas else None,
        ever_changed=ever_changed,
    )


def _duplicate_keep_rank(
    rec: _CuratedScanRecord, is_exact: bool
) -> tuple[int, int, int, int, tuple[object, ...]]:
    """Lower tuple sorts first (preferred copy to keep)."""
    fmt = rec.info.source_format.upper()
    if fmt in _LOSSLESS_SOURCE_FORMATS:
        fmt_rank = 0
    elif fmt == "WEBP":
        fmt_rank = 1
    else:
        fmt_rank = 2

    # For lossy/re-encode matches, prefer larger file size (higher bitrate/quality)
    size_rank = 0 if (is_exact and fmt_rank == 0) else -rec.entry.file_size
    meta = rec.info.raw_metadata
    meta_score = (
        (2 if meta.icc_bytes else 0)
        + (2 if meta.exif_bytes else 0)
        + len(meta.text)
    )
    stem_len = len(Path(rec.entry.relative_path).stem)
    return (
        fmt_rank,
        size_rank,
        -meta_score,
        stem_len,
        natural_sort_key(rec.entry.relative_path),
    )


def _record_curated(
    skipped: _CuratedScanRecord,
    kept: _CuratedScanRecord,
    reason: DedupeReason,
) -> CuratedDuplicate:
    return CuratedDuplicate(
        skipped_path=skipped.entry.relative_path,
        kept_path=kept.entry.relative_path,
        reason=reason,
        skipped_size=(skipped.entry.width, skipped.entry.height),
        kept_size=(kept.entry.width, kept.entry.height),
        skipped_bytes=skipped.entry.file_size,
    )


def _curate_exact_duplicates_in_bucket(
    bucket: _ScannedResBucket, curated: list[CuratedDuplicate]
) -> None:
    by_sha: dict[str, list[_CuratedScanRecord]] = defaultdict(list)
    for rec in bucket.records:
        by_sha[rec.info.pixel_sha256].append(rec)

    survivors: list[_CuratedScanRecord] = []
    for group in by_sha.values():
        if len(group) == 1:
            survivors.append(group[0])
            continue
        ordered = sorted(group, key=lambda r: _duplicate_keep_rank(r, is_exact=True))
        winner = ordered[0]
        survivors.append(winner)
        for loser in ordered[1:]:
            curated.append(_record_curated(loser, winner, "exact"))

    # Handle mixed opaque RGB vs RGBA files whose visible RGB pixels are bit-identical
    opaque_modes = {r.info.export_mode for r in survivors if r.is_opaque}
    if len(opaque_modes) > 1:
        opaque_by_thumb: dict[bytes, list[_CuratedScanRecord]] = defaultdict(list)
        non_opaque: list[_CuratedScanRecord] = []
        for rec in survivors:
            if rec.is_opaque:
                opaque_by_thumb[rec.thumb_256.tobytes()].append(rec)
            else:
                non_opaque.append(rec)

        deduped_opaque: list[_CuratedScanRecord] = []
        for group in opaque_by_thumb.values():
            if len(group) == 1:
                deduped_opaque.append(group[0])
                continue
            ordered = sorted(group, key=lambda r: _duplicate_keep_rank(r, is_exact=True))
            kept_group: list[tuple[_CuratedScanRecord, np.ndarray]] = []
            for rec in ordered:
                px_rgb = _load_rgb_or_rgba(rec, want_rgba=False)
                matched_winner: _CuratedScanRecord | None = None
                for k_rec, k_px in kept_group:
                    if np.array_equal(px_rgb, k_px):
                        matched_winner = k_rec
                        break
                if matched_winner is not None:
                    curated.append(_record_curated(rec, matched_winner, "exact"))
                else:
                    kept_group.append((rec, px_rgb))
            deduped_opaque.extend(k_rec for k_rec, _ in kept_group)
        survivors = deduped_opaque + non_opaque

    survivors.sort(key=lambda r: natural_sort_key(r.entry.relative_path))
    bucket.records = survivors


def _curate_lossy_reencodes_in_bucket(
    bucket: _ScannedResBucket,
    curated: list[CuratedDuplicate],
    max_cache_bytes: int = 256 * 1024 * 1024,
) -> None:
    if min(bucket.width, bucket.height) < _DEDUPE_MIN_LOSSY_DIM:
        return
    records = bucket.records
    count = len(records)
    if count < 2:
        return
    lossless_idxs = [
        i
        for i, r in enumerate(records)
        if r.info.source_format.upper() in _LOSSLESS_SOURCE_FORMATS
    ]
    lossy_idxs = [
        i
        for i, r in enumerate(records)
        if r.info.source_format.upper() not in _LOSSLESS_SOURCE_FORMATS
    ]
    if not lossy_idxs:
        return

    pixel_cache: ByteLRU[tuple[int, bool], np.ndarray] = ByteLRU(max_cache_bytes)

    def _get_px(idx: int, want_rgba: bool) -> np.ndarray:
        key = (idx, want_rgba)
        arr = pixel_cache.get(key)
        if arr is None:
            arr = _load_rgb_or_rgba(records[idx], want_rgba=want_rgba)
            pixel_cache.put(key, arr, int(arr.nbytes))
        return arr

    # Phase 1: Match each lossy copy directly against lossless masters so two distinct
    # lossless images can never be transitively merged through a bridging JPEG.
    curated_lossy: set[int] = set()
    coarse_mat = _build_dedupe_coarse_matrix(records)
    if lossless_idxs:
        lossy_arr = np.asarray(lossy_idxs, dtype=np.intp)
        master_arr = np.asarray(lossless_idxs, dtype=np.intp)
        cand_rows, cand_cols = _coarse_dedupe_candidate_pairs(
            coarse_mat[lossy_arr], coarse_mat[master_arr], same_set=False
        )
        cands_by_lossy: dict[int, list[tuple[float, int]]] = defaultdict(list)
        for r_pos, c_pos in zip(cand_rows.tolist(), cand_cols.tolist()):
            l_idx = lossy_idxs[r_pos]
            m_idx = lossless_idxs[c_pos]
            passed, score = _thumbs_pass_dedupe_screen(
                records[l_idx].thumb_256, records[m_idx].thumb_256
            )
            if passed:
                cands_by_lossy[l_idx].append((score, m_idx))

        for l_idx in lossy_idxs:
            cands = cands_by_lossy.get(l_idx)
            if not cands:
                continue
            cands.sort(key=lambda pair: pair[0])
            for _, m_idx in cands:
                need_rgba = not (records[l_idx].is_opaque and records[m_idx].is_opaque)
                if _verify_near_duplicate_pixels(
                    _get_px(l_idx, need_rgba), _get_px(m_idx, need_rgba)
                ):
                    curated.append(
                        _record_curated(records[l_idx], records[m_idx], "lossy_reencode")
                    )
                    curated_lossy.add(l_idx)
                    bucket.had_non_exact_drop = True
                    break

    # Phase 2: Deduplicate remaining lossy-vs-lossy re-encodes (keep highest bitrate)
    rem_lossy = [i for i in lossy_idxs if i not in curated_lossy]
    if len(rem_lossy) >= 2:
        rem_arr = np.asarray(rem_lossy, dtype=np.intp)
        cand_rows, cand_cols = _coarse_dedupe_candidate_pairs(
            coarse_mat[rem_arr], coarse_mat[rem_arr], same_set=True
        )
        screened_pairs: list[tuple[int, int]] = []
        for pos_a, pos_b in zip(cand_rows.tolist(), cand_cols.tolist()):
            ia = rem_lossy[pos_a]
            ib = rem_lossy[pos_b]
            passed, _ = _thumbs_pass_dedupe_screen(
                records[ia].thumb_256, records[ib].thumb_256
            )
            if passed:
                screened_pairs.append((ia, ib))

        if screened_pairs:
            parent = {i: i for i in rem_lossy}

            def _find(x: int) -> int:
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            for ia, ib in screened_pairs:
                if _find(ia) == _find(ib):
                    continue
                need_rgba = not (records[ia].is_opaque and records[ib].is_opaque)
                if _verify_near_duplicate_pixels(
                    _get_px(ia, need_rgba), _get_px(ib, need_rgba)
                ):
                    ra, rb = _find(ia), _find(ib)
                    if ra != rb:
                        parent[rb] = ra

            comps: dict[int, list[int]] = defaultdict(list)
            for idx in rem_lossy:
                comps[_find(idx)].append(idx)
            for grp in comps.values():
                if len(grp) <= 1:
                    continue
                ordered = sorted(
                    grp, key=lambda idx: _duplicate_keep_rank(records[idx], is_exact=False)
                )
                winner_rec = records[ordered[0]]
                for loser_idx in ordered[1:]:
                    curated.append(
                        _record_curated(records[loser_idx], winner_rec, "lossy_reencode")
                    )
                    curated_lossy.add(loser_idx)
                    bucket.had_non_exact_drop = True

    if curated_lossy:
        survivors = [r for idx, r in enumerate(records) if idx not in curated_lossy]
        survivors.sort(key=lambda r: natural_sort_key(r.entry.relative_path))
        bucket.records = survivors


def _curate_lower_res_buckets(
    scanned_buckets: dict[tuple[int, int], _ScannedResBucket],
    curated: list[CuratedDuplicate],
    on_progress: Callable[[int, int], None] | None = None,
    max_cache_bytes: int = 256 * 1024 * 1024,
) -> None:
    ordered_keys = sorted(
        scanned_buckets.keys(), key=lambda wh: (wh[0] * wh[1], wh[0]), reverse=True
    )
    total_keys = max(1, len(ordered_keys))
    kept_higher: list[tuple[tuple[int, int], _ScannedResBucket]] = []
    coarse_cache: dict[tuple[int, int], np.ndarray] = {}
    if on_progress is not None:
        on_progress(0, total_keys)

    for b_idx, key in enumerate(ordered_keys, start=1):
        lo_bucket = scanned_buckets[key]
        if not lo_bucket.records:
            if on_progress is not None:
                on_progress(b_idx, total_keys)
            continue
        lo_w, lo_h = lo_bucket.width, lo_bucket.height
        lo_area = lo_w * lo_h
        lo_ar = lo_w / lo_h
        lo_coarse = _build_dedupe_coarse_matrix(lo_bucket.records)

        eligible_hi = [
            (hb_key, hb)
            for hb_key, hb in kept_higher
            if hb.records
            and (hb.width * hb.height) > lo_area
            and abs(lo_ar - (hb.width / hb.height)) / max(lo_ar, hb.width / hb.height)
            <= _DEDUPE_MAX_ASPECT_REL_DIFF
        ]
        if not eligible_hi:
            coarse_cache[key] = lo_coarse
            kept_higher.append((key, lo_bucket))
            if on_progress is not None:
                on_progress(b_idx, total_keys)
            continue

        downscaled_cache: ByteLRU[tuple[Path, bool], np.ndarray] = ByteLRU(
            max_cache_bytes
        )
        survivors: list[_CuratedScanRecord] = []
        survivor_indices: list[int] = []

        hi_records = [hi_rec for _, hb in eligible_hi for hi_rec in hb.records]
        hi_coarse = np.vstack([coarse_cache[hb_key] for hb_key, _ in eligible_hi])
        cand_rows, cand_cols = _coarse_dedupe_candidate_pairs(
            lo_coarse, hi_coarse, same_set=False
        )
        cands_by_lo: dict[int, list[tuple[float, _CuratedScanRecord]]] = defaultdict(list)
        for lo_idx, hi_idx in zip(cand_rows.tolist(), cand_cols.tolist()):
            lo_rec = lo_bucket.records[lo_idx]
            hi_rec = hi_records[hi_idx]
            passed, score = _thumbs_pass_dedupe_screen(
                lo_rec.thumb_256, hi_rec.thumb_256
            )
            if passed:
                cands_by_lo[lo_idx].append((score, hi_rec))

        for lo_idx, lo_rec in enumerate(lo_bucket.records):
            candidates = cands_by_lo.get(lo_idx)
            if not candidates:
                survivors.append(lo_rec)
                survivor_indices.append(lo_idx)
                continue

            candidates.sort(key=lambda pair: pair[0])
            lo_px_cache: dict[bool, np.ndarray] = {}
            matched_hi: _CuratedScanRecord | None = None

            for _, hi_rec in candidates:
                need_rgba = not (lo_rec.is_opaque and hi_rec.is_opaque)
                lo_px = lo_px_cache.get(need_rgba)
                if lo_px is None:
                    lo_px = _load_rgb_or_rgba(lo_rec, want_rgba=need_rgba)
                    lo_px_cache[need_rgba] = lo_px

                cache_key = (hi_rec.entry.abs_path, need_rgba)
                hi_down = downscaled_cache.get(cache_key)
                if hi_down is None:
                    hi_full = _load_rgb_or_rgba(hi_rec, want_rgba=need_rgba)
                    hi_down = cv2.resize(
                        hi_full, (lo_w, lo_h), interpolation=cv2.INTER_AREA
                    )
                    downscaled_cache.put(cache_key, hi_down, int(hi_down.nbytes))

                if _verify_near_duplicate_pixels(lo_px, hi_down):
                    matched_hi = hi_rec
                    break

            if matched_hi is not None:
                curated.append(_record_curated(lo_rec, matched_hi, "lower_res"))
                lo_bucket.had_non_exact_drop = True
            else:
                survivors.append(lo_rec)
                survivor_indices.append(lo_idx)

        lo_bucket.records = survivors
        if survivors:
            coarse_cache[key] = (
                lo_coarse
                if len(survivor_indices) == lo_coarse.shape[0]
                else lo_coarse[survivor_indices]
            )
            kept_higher.append((key, lo_bucket))
        if on_progress is not None:
            on_progress(b_idx, total_keys)


def _build_dedupe_coarse_matrix(records: list[_CuratedScanRecord]) -> np.ndarray:
    """Downsample 256x256 dedupe thumbnails to (N, 768) float32 16x16 RGB block means."""
    g = _DEDUPE_COARSE_GRID
    blk = _DEDUPE_THUMB_SIZE // g
    out = np.empty((len(records), g * g * 3), dtype=np.float32)
    for idx, rec in enumerate(records):
        rgb = rec.thumb_256[:, :, :3]
        out[idx] = (
            rgb.reshape(g, blk, g, blk, 3)
            .mean(axis=(1, 3), dtype=np.float32)
            .ravel()
        )
    return out


def _coarse_dedupe_candidate_pairs(
    vecs_a: np.ndarray,
    vecs_b: np.ndarray,
    same_set: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Return index pairs whose 16x16 RGB L2^2 distance is within the exact Holder bound."""
    if vecs_a.shape[0] == 0 or vecs_b.shape[0] == 0:
        empty = np.empty(0, dtype=np.intp)
        return empty, empty
    norms_a = np.einsum("ij,ij->i", vecs_a, vecs_a)
    norms_b = norms_a if same_set else np.einsum("ij,ij->i", vecs_b, vecs_b)
    dist2 = norms_a[:, None] + norms_b[None, :] - 2.0 * (vecs_a @ vecs_b.T)
    mask = dist2 <= _DEDUPE_COARSE_MAX_DIST2
    if same_set:
        mask = np.triu(mask, k=1)
    rows, cols = np.nonzero(mask)
    return rows, cols


def _thumbs_pass_dedupe_screen(
    thumb_a: np.ndarray, thumb_b: np.ndarray
) -> tuple[bool, float]:
    if thumb_a.shape[2] != thumb_b.shape[2]:
        a_arr = _ensure_rgba(thumb_a)
        b_arr = _ensure_rgba(thumb_b)
    else:
        a_arr = thumb_a
        b_arr = thumb_b

    diff = a_arr.astype(np.int16) - b_arr.astype(np.int16)
    g_mae = float(np.abs(diff).mean())
    if g_mae > _DEDUPE_SCREEN_MAX_MAE:
        return False, g_mae

    ch = diff.shape[2]
    grid = _DEDUPE_THUMB_SIZE // _DEDUPE_THUMB_BLOCK
    blk = diff.reshape(grid, _DEDUPE_THUMB_BLOCK, grid, _DEDUPE_THUMB_BLOCK, ch)
    max_signed = float(np.abs(blk.mean(axis=(1, 3))).mean(axis=2).max())
    return max_signed <= _DEDUPE_SCREEN_MAX_SIGNED_BLK, max_signed


def _verify_near_duplicate_pixels(img_a: np.ndarray, img_b: np.ndarray) -> bool:
    signed = img_a.astype(np.int16) - img_b.astype(np.int16)
    abs_d = np.abs(signed)
    if float(abs_d.mean()) > _DEDUPE_MAX_GLOBAL_MAE:
        return False

    h, w, ch = abs_d.shape
    block = min(_DEDUPE_VERIFY_BLOCK, h, w)
    gh, gw = max(1, h // block), max(1, w // block)
    bh, bw = gh * block, gw * block

    blk_abs = abs_d[:bh, :bw].reshape(gh, block, gw, block, ch).mean(axis=(1, 3, 4))
    if float(blk_abs.max()) > _DEDUPE_MAX_ABS_BLOCK:
        return False

    blk_signed = np.abs(
        signed[:bh, :bw].reshape(gh, block, gw, block, ch).mean(axis=(1, 3))
    ).mean(axis=2)
    return float(blk_signed.max()) <= _DEDUPE_MAX_SIGNED_BLOCK


def _load_rgb_or_rgba(rec: _CuratedScanRecord, want_rgba: bool) -> np.ndarray:
    raw, is_bgr = _load_pixels_for_active_matrix(rec.entry, rec.info)
    px = _bgr_to_rgb_if_needed(raw, is_bgr)
    if want_rgba:
        return _ensure_rgba(px)
    return np.ascontiguousarray(px[:, :, :3])


def _reindex_scanned_info(
    variant_id: int, info: ScannedVariantInfo
) -> ScannedVariantInfo:
    return ScannedVariantInfo(
        variant_id=variant_id,
        abs_path=info.abs_path,
        relative_path=info.relative_path,
        source_format=info.source_format,
        export_mode=info.export_mode,
        pixel_sha256=info.pixel_sha256,
        mtime_ns=info.mtime_ns,
        file_size=info.file_size,
        raw_metadata=info.raw_metadata,
        fast_png_bgr=info.fast_png_bgr,
    )


def _common_subfolder_prefix(items: list[DiscoveredImage]) -> str:
    """Return longest shared non-root relative directory prefix across items."""
    part_lists = [
        tuple(p for p in Path(entry.relative_path).parent.parts if p not in ("", "."))
        for entry in items
    ]
    if not part_lists or any(not parts for parts in part_lists):
        return ""
    common = part_lists[0]
    for parts in part_lists[1:]:
        limit = min(len(common), len(parts))
        match_len = 0
        while match_len < limit and common[match_len] == parts[match_len]:
            match_len += 1
        if match_len == 0:
            return ""
        common = common[:match_len]
    return "/".join(common)


def _assign_scene_labels(
    scene_specs: list[tuple[str, list[DiscoveredImage]]],
) -> list[str]:
    """Derive clean, unique scene labels using shared subfolder paths when present."""
    total_scenes = len(scene_specs)
    raw_bases: list[str] = []
    for idx, (folder_key, items) in enumerate(scene_specs):
        if folder_key and folder_key != ".":
            raw_bases.append(folder_key)
            continue
        shared_dir = _common_subfolder_prefix(items)
        if shared_dir:
            raw_bases.append(shared_dir)
        elif total_scenes == 1:
            raw_bases.append("Scene 1")
        else:
            raw_bases.append(f"Scene {idx + 1} ({items[0].width}x{items[0].height})")

    base_counts: dict[str, int] = defaultdict(int)
    base_res_counts: dict[tuple[str, int, int], int] = defaultdict(int)
    for base, (_, items) in zip(raw_bases, scene_specs):
        base_counts[base] += 1
        base_res_counts[(base, items[0].width, items[0].height)] += 1

    seen_base_idx: dict[str, int] = defaultdict(int)
    labels: list[str] = []
    for base, (_, items) in zip(raw_bases, scene_specs):
        if base_counts[base] == 1:
            labels.append(base)
            continue
        w, h = items[0].width, items[0].height
        if base_res_counts[(base, w, h)] == 1:
            labels.append(f"{base} ({w}x{h})")
        else:
            seen_base_idx[base] += 1
            labels.append(f"{base} ({seen_base_idx[base]})")
    return labels


def _bbox_iou(a: BBox, b: BBox) -> float:
    ix0 = max(a.x, b.x)
    iy0 = max(a.y, b.y)
    ix1 = min(a.x + a.width, b.x + b.width)
    iy1 = min(a.y + a.height, b.y + b.height)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def _detect_dominant_binary_split(
    num_variants: int,
    mask_counts: dict[int, int],
    mask_bboxes: dict[int, BBox],
) -> tuple[int, int] | None:
    """Detect a single dominant binary mask that may split orthogonal traits across two halves."""
    shared_masks = [
        mask for mask in mask_bboxes if 2 <= mask.bit_count() < num_variants
    ]
    if len(shared_masks) < 4:
        return None
    total_shared = sum(mask_counts.get(m, 0) for m in shared_masks)
    if total_shared <= 0:
        return None
    dom_mask = max(shared_masks, key=lambda m: mask_counts.get(m, 0))
    dom_px = mask_counts.get(dom_mask, 0)
    all_mask = (1 << num_variants) - 1
    dom_comp = all_mask ^ dom_mask
    if min(dom_mask.bit_count(), dom_comp.bit_count()) < max(2, num_variants // 4):
        return None
    if any(
        m != dom_mask
        and (m & dom_mask) == 0
        and mask_counts.get(m, 0) * 2 > dom_px
        for m in shared_masks
    ):
        return None
    return (dom_mask, total_shared)


def _mask_numeric_tokens(mask: int, relative_paths: list[str]) -> frozenset[str]:
    tokens: set[str] = set()
    cur = mask
    while cur:
        lsb = cur & -cur
        v_idx = lsb.bit_length() - 1
        cur ^= lsb
        if 0 <= v_idx < len(relative_paths):
            stem = Path(relative_paths[v_idx]).stem.lower()
            nums = re.findall(r"\d+", stem)
            if nums:
                tokens.add(nums[-1].lstrip("0") or "0")
    return frozenset(tokens)


def _unify_global_split_twins(
    split_mask: int,
    all_mask: int,
    sub_atomic: list[int],
    ctx: _ControlContext,
) -> tuple[list[int], dict[int, int], dict[int, BBox]] | None:
    """Pair and unify spatially identical trait halves separated by a global binary pass."""
    mask_counts = ctx.mask_counts
    mask_bboxes = ctx.mask_bboxes
    dom_box = mask_bboxes.get(split_mask)
    if dom_box is None:
        return None
    comp_mask = all_mask ^ split_mask
    side_a = [
        m
        for m in sub_atomic
        if m != comp_mask and (m & split_mask) == 0 and m in mask_bboxes
    ]
    side_b = [
        m
        for m in sub_atomic
        if m != split_mask and (m & comp_mask) == 0 and m in mask_bboxes
    ]
    if len(side_a) < 2 or len(side_b) < 2:
        return None

    side_b_by_pop: dict[int, list[int]] = {}
    for m in side_b:
        side_b_by_pop.setdefault(m.bit_count(), []).append(m)

    num_toks: dict[int, frozenset[str]] = {}
    scored_pairs: list[tuple[float, float, int, int, int, int]] = []
    for ma in side_a:
        candidates_b = side_b_by_pop.get(ma.bit_count())
        if not candidates_b:
            continue
        ba = mask_bboxes[ma]
        if not _bboxes_spatially_related(dom_box, ba):
            continue
        pa = mask_counts.get(ma, 0)
        toks_a = num_toks.setdefault(
            ma, _mask_numeric_tokens(ma, ctx.relative_paths)
        )
        for mb in candidates_b:
            pb = mask_counts.get(mb, 0)
            if min(pa, pb) * 3 < max(pa, pb):
                continue
            iou = _bbox_iou(ba, mask_bboxes[mb])
            if iou >= 0.80:
                toks_b = num_toks.setdefault(
                    mb, _mask_numeric_tokens(mb, ctx.relative_paths)
                )
                tok_overlap = len(toks_a & toks_b)
                px_sim = min(pa, pb) / max(1, max(pa, pb))
                scored_pairs.append(
                    (round(iou, 3), round(px_sim, 3), tok_overlap, pa + pb, ma, mb)
                )

    if len(scored_pairs) < 2:
        return None
    scored_pairs.sort(reverse=True)
    matched_a: set[int] = set()
    matched_b: set[int] = set()
    twin_pairs: list[tuple[int, int]] = []
    for _iou, _px_sim, _tok_ov, _weight, ma, mb in scored_pairs:
        if ma in matched_a or mb in matched_b:
            continue
        matched_a.add(ma)
        matched_b.add(mb)
        twin_pairs.append((ma, mb))
    min_side = min(len(side_a), len(side_b))
    if len(twin_pairs) < 2 or len(twin_pairs) * 2 < min_side:
        return None

    matched_px = sum(
        mask_counts.get(ma, 0) + mask_counts.get(mb, 0) for ma, mb in twin_pairs
    )
    total_side_px = sum(mask_counts.get(m, 0) for m in side_a) + sum(
        mask_counts.get(m, 0) for m in side_b
    )
    if total_side_px <= 0 or matched_px * 2 < total_side_px:
        return None

    replaced = matched_a | matched_b
    work_counts = dict(mask_counts)
    work_bboxes = dict(mask_bboxes)
    work_atomic = [m for m in sub_atomic if m not in replaced]
    work_atomic_set = set(work_atomic)
    for ma, mb in twin_pairs:
        merged = ma | mb
        work_counts[merged] = (
            work_counts.get(merged, 0)
            + mask_counts.get(ma, 0)
            + mask_counts.get(mb, 0)
        )
        boxes = [mask_bboxes[ma], mask_bboxes[mb]]
        if merged in work_bboxes:
            boxes.append(work_bboxes[merged])
        unioned = _union_bboxes(boxes)
        if unioned is not None:
            work_bboxes[merged] = unioned
        if merged not in work_atomic_set:
            work_atomic.append(merged)
            work_atomic_set.add(merged)

    return (work_atomic, work_counts, work_bboxes)


def _bboxes_spatially_related(a: BBox, b: BBox) -> bool:
    ix0 = max(a.x, b.x)
    iy0 = max(a.y, b.y)
    ix1 = min(a.x + a.width, b.x + b.width)
    iy1 = min(a.y + a.height, b.y + b.height)
    if ix1 <= ix0 or iy1 <= iy0:
        return False
    inter = (ix1 - ix0) * (iy1 - iy0)
    return inter >= 0.2 * min(a.area, b.area)


def _is_spatially_coherent_clique(
    clq: list[int], mask_bboxes: dict[int, BBox]
) -> bool:
    if len(clq) < 2:
        return False
    ref = mask_bboxes.get(clq[0])
    if ref is None:
        return False
    return all(
        (box := mask_bboxes.get(m)) is not None and _bboxes_spatially_related(ref, box)
        for m in clq[1:]
    )


def _detect_story_residual_variants(
    num_variants: int,
    mask_counts: dict[int, int],
    mask_bboxes: dict[int, BBox],
    canvas_area: int | None,
) -> list[int]:
    """Identify variants carrying massive single-frame story/overlay residuals."""
    if num_variants < 4:
        return []
    eff_area = canvas_area if (canvas_area is not None and canvas_area > 0) else 0
    if eff_area <= 0 and mask_bboxes:
        union_box = _union_bboxes(list(mask_bboxes.values()))
        eff_area = union_box.area if union_box is not None else 0
    min_story_px = max(
        _STORY_MIN_RESIDUAL_PX, int(eff_area * _STORY_MIN_CANVAS_RATIO)
    )

    raw_massive = [
        v_idx
        for v_idx in range(num_variants)
        if (1 << v_idx) in mask_bboxes
        and mask_counts.get(1 << v_idx, 0) >= min_story_px
    ]
    if len(raw_massive) < 2:
        return []

    if len(raw_massive) == num_variants:
        return raw_massive if num_variants >= 5 else []

    raw_set = set(raw_massive)
    clean_res = sorted(
        mask_counts.get(1 << v_idx, 0)
        for v_idx in range(num_variants)
        if v_idx not in raw_set
    )
    clean_med = clean_res[len(clean_res) // 2]
    floor_px = max(min_story_px, clean_med * _STORY_BIMODAL_RATIO)
    story_vars = [
        v_idx
        for v_idx in raw_massive
        if mask_counts.get(1 << v_idx, 0) >= floor_px
    ]
    if len(story_vars) < 2:
        return []

    if num_variants < 5:
        clean_count = num_variants - len(story_vars)
        if clean_count < 2:
            return []
        story_mask = 0
        for v_idx in story_vars:
            story_mask |= 1 << v_idx
        has_shared_clean = any(
            2 <= m.bit_count() < num_variants and (m & ~story_mask) != 0
            for m in mask_bboxes
        )
        if not has_shared_clean:
            return []

    return story_vars


def _filter_residual_overlap_masks(
    num_variants: int,
    story_mask: int,
    mask_counts: dict[int, int],
    mask_bboxes: dict[int, BBox],
) -> tuple[dict[int, int], dict[int, BBox]]:
    """Drop accidental story-only overlap masks dwarfed by each member's residual."""
    filt_counts = dict(mask_counts)
    filt_bboxes = dict(mask_bboxes)
    for mask in list(filt_bboxes):
        if not (2 <= mask.bit_count() < num_variants):
            continue
        if (mask & story_mask) != mask:
            continue
        min_resid = min(
            mask_counts.get(1 << v_idx, 0) for v_idx in _mask_to_tuple(mask)
        )
        if (
            min_resid > 0
            and mask_counts.get(mask, 0) < min_resid * _STORY_OVERLAP_MAX_RATIO
        ):
            filt_bboxes.pop(mask, None)
            filt_counts.pop(mask, None)
    return filt_counts, filt_bboxes


def _infer_story_option_labels(
    story_vars: list[int], relative_paths: list[str]
) -> list[str]:
    """Derive concise filename-ordered labels for Story / Overlay variants."""
    paths = [Path(relative_paths[v_idx]) for v_idx in story_vars]
    stems = [p.stem for p in paths]
    token_lists = [
        [tok for tok in _TOKEN_SPLIT_RE.split(stem) if tok] for stem in stems
    ]

    if len(token_lists) >= 2 and len({len(t) for t in token_lists}) == 1:
        varying_pos = [
            pos
            for pos in range(len(token_lists[0]))
            if len({toks[pos] for toks in token_lists}) > 1
        ]
        distinctive = [[toks[pos] for pos in varying_pos] for toks in token_lists]
    else:
        pref = 0
        min_len = min((len(t) for t in token_lists), default=0)
        while pref < min_len and len({t[pref] for t in token_lists}) == 1:
            pref += 1
        suff = 0
        while (
            suff < min_len - pref
            and len({t[len(t) - 1 - suff] for t in token_lists}) == 1
        ):
            suff += 1
        distinctive = [
            toks[pref : len(toks) - suff if suff else len(toks)]
            for toks in token_lists
        ]

    last_tokens = [rem[-1] if rem else stems[i] for i, rem in enumerate(distinctive)]
    use_last_only = len(set(last_tokens)) == len(last_tokens)

    raw_labels: list[str] = []
    for idx, rem in enumerate(distinctive):
        if use_last_only:
            cand = last_tokens[idx]
        elif rem:
            cand = " ".join(rem[-2:])
        else:
            cand = stems[idx] or f"Page {idx + 1}"
        raw_labels.append(cand)

    counts: dict[str, int] = defaultdict(int)
    for lbl in raw_labels:
        counts[lbl] += 1

    labels: list[str] = []
    used: set[str] = set()
    for idx, cand in enumerate(raw_labels):
        if counts[cand] > 1:
            parent_name = paths[idx].parent.name
            if parent_name and parent_name not in (".", ""):
                cand = f"{parent_name} {cand}"
        if cand in used:
            cand = f"{cand} ({idx + 1})"
        used.add(cand)
        labels.append(cand)
    return labels


def _build_story_control_group(
    story_vars: list[int],
    clean_mask: int,
    mask_bboxes: dict[int, BBox],
    relative_paths: list[str],
) -> tuple[ControlGroup, list[int]]:
    """Construct top-level Story / Overlay radio group ordered naturally by filename."""
    ordered_vars = sorted(
        story_vars, key=lambda v_idx: natural_sort_key(relative_paths[v_idx])
    )
    story_labels = _infer_story_option_labels(ordered_vars, relative_paths)

    options: list[TraitOption] = []
    option_masks: list[int] = []
    if clean_mask != 0:
        options.append(
            TraitOption(
                option_id="O00",
                label="None",
                support_variants=_mask_to_tuple(clean_mask),
                preview_bbox=None,
            )
        )
        option_masks.append(clean_mask)

    for v_idx, lbl in zip(ordered_vars, story_labels):
        bit = 1 << v_idx
        options.append(
            TraitOption(
                option_id=f"O{len(options):02d}",
                label=lbl,
                support_variants=(v_idx,),
                preview_bbox=mask_bboxes.get(bit),
            )
        )
        option_masks.append(bit)

    return (
        ControlGroup(
            group_id="G00",
            label=STORY_GROUP_LABEL,
            kind="radio",
            options=tuple(options),
        ),
        option_masks,
    )


def _build_small_scene_radio_fallback(
    num_variants: int,
    mask_bboxes: dict[int, BBox],
    relative_paths: list[str],
) -> list[ControlGroup]:
    """Build a single radio group for small 2-4 variant scenes lacking shared traits."""
    if not (2 <= num_variants <= 4):
        return []
    option_masks = [1 << i for i in range(num_variants)]
    fallback_bbox = _union_bboxes(
        [mask_bboxes[m] for m in option_masks if m in mask_bboxes]
    )
    options = _build_group_options(
        option_masks=option_masks,
        has_default=True,
        mask_bboxes=mask_bboxes,
        fallback_bbox=fallback_bbox,
        relative_paths=relative_paths,
    )
    return [
        ControlGroup(
            group_id="G00",
            label="Group 1",
            kind="radio",
            options=tuple(options),
        )
    ]


def _tuple_to_mask(variants: tuple[int, ...]) -> int:
    mask = 0
    for v_idx in variants:
        mask |= 1 << v_idx
    return mask


def _count_group_signatures(num_variants: int, groups: list[ControlGroup]) -> int:
    if not groups:
        return 1 if num_variants > 0 else 0
    per_group: list[list[int]] = []
    for grp in groups:
        arr = [-1] * num_variants
        for o_idx, opt in enumerate(grp.options):
            for v_idx in opt.support_variants:
                arr[v_idx] = o_idx
        per_group.append(arr)
    return len({tuple(arr[v] for arr in per_group) for v in range(num_variants)})


@dataclass(slots=True)
class _ControlContext:
    mask_counts: dict[int, int]
    mask_bboxes: dict[int, BBox]
    relative_paths: list[str]
    anchor_bit: int = 1
    fixed_groups: tuple[ControlGroup, ...] = ()


def _absorb_remainder_refining_groups(
    num_variants: int,
    groups: list[ControlGroup],
    rem_masks: dict[str, int],
    ctx: _ControlContext,
) -> list[ControlGroup]:
    """Absorb lower-weight groups whose only role is splitting a radio remainder."""
    if len(groups) < 2:
        return groups

    mask_counts = ctx.mask_counts
    mask_bboxes = ctx.mask_bboxes
    relative_paths = ctx.relative_paths
    fixed = list(ctx.fixed_groups)
    work = list(groups)
    active_rems = dict(rem_masks)
    base_distinct = _count_group_signatures(num_variants, fixed + work)

    absorbed = True
    while absorbed and len(work) >= 2:
        absorbed = False
        for s_idx in range(len(work) - 1, -1, -1):
            s_grp = work[s_idx]
            s_masks = [_tuple_to_mask(o.support_variants) for o in s_grp.options]
            s_rem = active_rems.get(s_grp.group_id, 0)
            s_px = sum(mask_counts.get(m, 0) for m in s_masks if m != s_rem)
            s_explicit_boxes = [
                mask_bboxes[m] for m in s_masks if m != s_rem and m in mask_bboxes
            ]
            s_bbox = _union_bboxes(s_explicit_boxes) or s_grp.options[0].preview_bbox
            if s_bbox is None:
                continue

            for r_idx, r_grp in enumerate(work):
                if r_idx == s_idx or r_grp.kind != "radio":
                    continue
                rem_mask = active_rems.get(r_grp.group_id, 0)
                if rem_mask == 0:
                    continue
                r_masks = [_tuple_to_mask(o.support_variants) for o in r_grp.options]
                if rem_mask not in r_masks:
                    continue
                r_px = sum(mask_counts.get(m, 0) for m in r_masks if m != rem_mask)
                if s_px >= r_px:
                    continue
                explicit_ns = [m.bit_count() for m in r_masks if m != rem_mask]
                if not explicit_ns or rem_mask.bit_count() <= max(explicit_ns):
                    continue

                parts = [rem_mask & sm for sm in s_masks if (rem_mask & sm) != 0]
                if len(parts) < 2 or any(p.bit_count() < 2 for p in parts):
                    continue
                r_bbox = _union_bboxes(
                    [mask_bboxes[m] for m in r_masks if m != rem_mask and m in mask_bboxes]
                )
                if r_bbox is None or not _bboxes_spatially_related(s_bbox, r_bbox):
                    continue

                new_masks = sorted(
                    parts + [m for m in r_masks if m != rem_mask],
                    key=lambda m: (0 if (m & ctx.anchor_bit) else 1, _lowest_bit(m)),
                )
                sibling_bbox = _union_bboxes(
                    [mask_bboxes[m] for m in new_masks if m in mask_bboxes]
                )
                new_opts = _build_group_options(
                    option_masks=new_masks,
                    has_default=True,
                    mask_bboxes=mask_bboxes,
                    fallback_bbox=sibling_bbox,
                    relative_paths=relative_paths,
                )
                new_r = ControlGroup(
                    group_id=r_grp.group_id,
                    label=r_grp.label,
                    kind="radio",
                    options=tuple(new_opts),
                )
                trial = [
                    new_r if idx == r_idx else grp
                    for idx, grp in enumerate(work)
                    if idx != s_idx
                ]
                if _count_group_signatures(num_variants, fixed + trial) == base_distinct:
                    work = trial
                    active_rems[r_grp.group_id] = max(parts, key=int.bit_count)
                    absorbed = True
                    break
            if absorbed:
                break

    return work


def _resolve_subordinate_default_mask(
    s_masks: list[int], s_rem: int, mask_counts: dict[int, int]
) -> int:
    if s_rem != 0 and s_rem in s_masks:
        return s_rem
    zero_px = [m for m in s_masks if mask_counts.get(m, 0) == 0]
    if len(zero_px) == 1:
        return zero_px[0]
    return max(s_masks, key=int.bit_count)


def _build_refined_radio_group(
    r_grp: ControlGroup, option_masks: list[int], ctx: _ControlContext
) -> ControlGroup:
    ordered = sorted(
        option_masks,
        key=lambda m: (0 if (m & ctx.anchor_bit) else 1, _lowest_bit(m)),
    )
    sibling_bbox = _union_bboxes(
        [ctx.mask_bboxes[m] for m in ordered if m in ctx.mask_bboxes]
    )
    new_opts = _build_group_options(
        option_masks=ordered,
        has_default=True,
        mask_bboxes=ctx.mask_bboxes,
        fallback_bbox=sibling_bbox,
        relative_paths=ctx.relative_paths,
    )
    kind = "toggle" if len(new_opts) == 2 else r_grp.kind
    return ControlGroup(
        group_id=r_grp.group_id,
        label=r_grp.label,
        kind=kind,
        options=tuple(new_opts),
    )


def _absorb_nested_refining_groups(
    num_variants: int,
    groups: list[ControlGroup],
    rem_masks: dict[str, int],
    ctx: _ControlContext,
) -> list[ControlGroup]:
    """Fold a subordinate group whose explicit options each strictly refine one parent option."""
    if len(groups) < 2:
        return groups

    mask_counts = ctx.mask_counts
    mask_bboxes = ctx.mask_bboxes
    fixed = list(ctx.fixed_groups)
    work = list(groups)
    active_rems = dict(rem_masks)
    base_distinct = _count_group_signatures(num_variants, fixed + work)

    absorbed = True
    while absorbed and len(work) >= 2:
        absorbed = False
        for s_idx in range(len(work) - 1, -1, -1):
            s_grp = work[s_idx]
            s_masks = [_tuple_to_mask(o.support_variants) for o in s_grp.options]
            s_rem = active_rems.get(s_grp.group_id, 0)
            s_default = _resolve_subordinate_default_mask(s_masks, s_rem, mask_counts)
            s_explicit = [m for m in s_masks if m != s_default]
            if not s_explicit:
                continue
            s_px = sum(mask_counts.get(m, 0) for m in s_explicit)
            s_bbox = _union_bboxes(
                [mask_bboxes[m] for m in s_explicit if m in mask_bboxes]
            )
            if s_bbox is None:
                continue

            for r_idx, r_grp in enumerate(work):
                if r_idx == s_idx or r_grp.kind != "radio":
                    continue
                r_masks = [_tuple_to_mask(o.support_variants) for o in r_grp.options]
                r_rem = active_rems.get(r_grp.group_id, 0)
                r_px = sum(mask_counts.get(m, 0) for m in r_masks if m != r_rem)
                if s_px >= r_px:
                    continue

                parent_map: dict[int, list[int]] = {}
                all_nested = True
                for sm in s_explicit:
                    owners = [rm for rm in r_masks if sm != rm and (rm & sm) == sm]
                    if len(owners) != 1:
                        all_nested = False
                        break
                    parent_map.setdefault(owners[0], []).append(sm)
                if not all_nested or not parent_map:
                    continue

                r_bbox = _union_bboxes(
                    [mask_bboxes[m] for m in r_masks if m in mask_bboxes]
                )
                if r_bbox is None or not _bboxes_spatially_related(s_bbox, r_bbox):
                    continue

                # Start with full exact refinement of every touched parent option.
                new_r_masks: list[int] = []
                tiny_leftovers: list[tuple[int, int]] = []
                for rm in r_masks:
                    children = parent_map.get(rm)
                    if not children:
                        new_r_masks.append(rm)
                        continue
                    leftover = rm
                    for child in children:
                        leftover &= ~child
                    new_r_masks.extend(children)
                    if leftover != 0:
                        new_r_masks.append(leftover)
                        if leftover.bit_count() == 1:
                            largest_child = max(children, key=int.bit_count)
                            tiny_leftovers.append((leftover, largest_child))

                def _trial_with(masks: list[int]) -> list[ControlGroup]:
                    cand = _build_refined_radio_group(r_grp, masks, ctx)
                    return [
                        cand if idx == r_idx else grp
                        for idx, grp in enumerate(work)
                        if idx != s_idx
                    ]

                if _count_group_signatures(num_variants, fixed + _trial_with(new_r_masks)) != base_distinct:
                    continue

                # Fold 1-variant leftovers into their largest sibling child when lossless.
                for leftover, largest_child in tiny_leftovers:
                    if leftover in new_r_masks and largest_child in new_r_masks:
                        folded = [
                            (largest_child | leftover) if m == largest_child else m
                            for m in new_r_masks
                            if m != leftover
                        ]
                        if _count_group_signatures(num_variants, fixed + _trial_with(folded)) == base_distinct:
                            new_r_masks = folded

                # Prune parent splits that other groups already disambiguate.
                for rm in parent_map:
                    sub = [m for m in new_r_masks if (rm & m) == m]
                    if len(sub) <= 1:
                        continue
                    pruned = [rm] + [m for m in new_r_masks if m not in sub]
                    if _count_group_signatures(num_variants, fixed + _trial_with(pruned)) == base_distinct:
                        new_r_masks = pruned

                work = _trial_with(new_r_masks)
                if r_rem != 0 and r_rem in parent_map:
                    rem_parts = [m for m in new_r_masks if (r_rem & m) == m]
                    if rem_parts:
                        active_rems[r_grp.group_id] = max(rem_parts, key=int.bit_count)
                absorbed = True
                break
            if absorbed:
                break

    return work


def _collapse_base_seam_options(
    num_variants: int,
    groups: list[ControlGroup],
    rem_masks: dict[str, int],
    ctx: _ControlContext,
) -> list[ControlGroup]:
    """Merge small orthogonal-axis seam splits back into a single option."""
    fixed = list(ctx.fixed_groups)
    if len(groups) + len(fixed) < 2 or not groups:
        return groups
    mask_counts = ctx.mask_counts
    mask_bboxes = ctx.mask_bboxes
    relative_paths = ctx.relative_paths
    work = list(groups)
    base_distinct = _count_group_signatures(num_variants, fixed + work)

    for g_idx, grp in enumerate(work):
        if grp.kind != "radio" or len(grp.options) < 3:
            continue

        rem_origin = rem_masks.get(grp.group_id, 0)
        opt_masks = [_tuple_to_mask(o.support_variants) for o in grp.options]
        other_groups_masks = [
            [_tuple_to_mask(o.support_variants) for o in og.options]
            for og in fixed
        ] + [
            [_tuple_to_mask(o.support_variants) for o in og.options]
            for og_idx, og in enumerate(work)
            if og_idx != g_idx
        ]

        changed = True
        while changed and len(opt_masks) >= 3:
            changed = False
            max_n = max(m.bit_count() for m in opt_masks)
            dom_px = sorted(
                mask_counts.get(m, 0)
                for m in opt_masks
                if m.bit_count() == max_n and mask_counts.get(m, 0) > 0
            )
            if not dom_px:
                dom_px = sorted(
                    mask_counts.get(m, 0)
                    for m in opt_masks
                    if mask_counts.get(m, 0) > 0
                )
            if not dom_px:
                break
            ref_px = dom_px[len(dom_px) // 2]
            seam_cands = [
                m
                for m in opt_masks
                if (rem_origin != 0 and (m & rem_origin) == m)
                or mask_counts.get(m, 0) < ref_px * 0.5
                or (
                    m.bit_count() < max_n
                    and mask_counts.get(m, 0) <= ref_px * 0.55
                )
            ]
            if len(seam_cands) < 2:
                break

            for i, m_a in enumerate(seam_cands):
                for m_b in seam_cands[i + 1 :]:
                    if m_a.bit_count() + m_b.bit_count() > max_n:
                        continue
                    separated = any(
                        all(not ((m_a & om) and (m_b & om)) for om in og_masks)
                        for og_masks in other_groups_masks
                    )
                    if not separated:
                        continue

                    merged = m_a | m_b
                    cand_masks = sorted(
                        [merged] + [m for m in opt_masks if m not in (m_a, m_b)],
                        key=lambda m: (
                            0 if (m & ctx.anchor_bit) else 1,
                            _lowest_bit(m),
                        ),
                    )
                    sibling_bbox = _union_bboxes(
                        [mask_bboxes[m] for m in cand_masks if m in mask_bboxes]
                    )
                    cand_opts = _build_group_options(
                        option_masks=cand_masks,
                        has_default=True,
                        mask_bboxes=mask_bboxes,
                        fallback_bbox=sibling_bbox,
                        relative_paths=relative_paths,
                    )
                    cand_grp = ControlGroup(
                        group_id=grp.group_id,
                        label=grp.label,
                        kind=grp.kind,
                        options=tuple(cand_opts),
                    )
                    trial = list(work)
                    trial[g_idx] = cand_grp
                    if (
                        _count_group_signatures(num_variants, fixed + trial)
                        == base_distinct
                    ):
                        work[g_idx] = cand_grp
                        grp = cand_grp
                        if rem_origin != 0 and (
                            (m_a & rem_origin) == m_a or (m_b & rem_origin) == m_b
                        ):
                            rem_origin |= merged
                        opt_masks = cand_masks
                        changed = True
                        break
                if changed:
                    break

    return work


def _merge_witnessed_option_splits(
    num_variants: int,
    groups: list[ControlGroup],
    ctx: _ControlContext,
) -> list[ControlGroup]:
    """Merge radio options separated by another group when a shared pixel witness exists."""
    fixed = list(ctx.fixed_groups)
    if len(groups) + len(fixed) < 2 or not groups:
        return groups

    mask_counts = ctx.mask_counts
    mask_bboxes = ctx.mask_bboxes
    work = list(groups)
    base_distinct = _count_group_signatures(num_variants, fixed + work)

    for g_idx, grp in enumerate(work):
        if grp.kind != "radio" or len(grp.options) < 3:
            continue

        opt_masks = [_tuple_to_mask(o.support_variants) for o in grp.options]
        other_groups_masks = [
            [_tuple_to_mask(o.support_variants) for o in og.options]
            for og in fixed
        ] + [
            [_tuple_to_mask(o.support_variants) for o in og.options]
            for og_idx, og in enumerate(work)
            if og_idx != g_idx
        ]

        changed = True
        while changed and len(opt_masks) >= 3:
            changed = False
            candidates: list[tuple[float, int, int, int, int]] = []
            for i, m_a in enumerate(opt_masks):
                for m_b in opt_masks[i + 1 :]:
                    merged = m_a | m_b
                    w_px = mask_counts.get(merged, 0)
                    mb = mask_bboxes.get(merged)
                    if w_px <= 0 or mb is None:
                        continue
                    pa = mask_counts.get(m_a, 0)
                    pb = mask_counts.get(m_b, 0)
                    ref_px = min(pa, pb) if (pa > 0 and pb > 0) else max(pa, pb)
                    if ref_px <= 0 or w_px < ref_px * _WITNESS_MERGE_MIN_PIXEL_RATIO:
                        continue
                    ba = mask_bboxes.get(m_a)
                    bb = mask_bboxes.get(m_b)
                    if ba is None and bb is None:
                        continue
                    if ba is not None and not _bboxes_spatially_related(mb, ba):
                        continue
                    if bb is not None and not _bboxes_spatially_related(mb, bb):
                        continue
                    separated = any(
                        all(not ((m_a & om) and (m_b & om)) for om in og_masks)
                        for og_masks in other_groups_masks
                    )
                    if not separated:
                        continue
                    candidates.append((w_px / ref_px, w_px, m_a, m_b, merged))

            candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
            for _, _, m_a, m_b, merged in candidates:
                cand_masks = [merged] + [m for m in opt_masks if m not in (m_a, m_b)]
                cand_grp = _build_refined_radio_group(grp, cand_masks, ctx)
                trial = list(work)
                trial[g_idx] = cand_grp
                if _count_group_signatures(num_variants, fixed + trial) == base_distinct:
                    work[g_idx] = cand_grp
                    grp = cand_grp
                    opt_masks = [_tuple_to_mask(o.support_variants) for o in cand_grp.options]
                    changed = True
                    break

    return work


def _filter_composite_masks(
    candidates: list[int], mask_counts: dict[int, int]
) -> list[int]:
    """Filter derived interaction seams and disjoint unions from candidate masks.

    Pass 1 removes orthogonal-axis interaction seams (`M = A & B` or `M = A & ~B`
    with strictly lower pixel weight than `A`) first so small overlap seams cannot
    cause Pass 2 to delete larger primary traits like `A = (A & B) | (A & ~B)`.
    Pass 2 then drops true disjoint unions `C = A | B`.
    """
    cand_set = set(candidates)
    by_weight = sorted(
        candidates,
        key=lambda m: (mask_counts.get(m, 0), m.bit_count()),
        reverse=True,
    )

    dropped: set[int] = set()
    for mask in candidates:
        m_px = mask_counts.get(mask, 0)
        supersets = [
            a
            for a in by_weight
            if a != mask and (a & mask) == mask and mask_counts.get(a, 0) > m_px
        ]
        if not supersets:
            continue

        is_seam = False
        for i, a in enumerate(supersets):
            for b in supersets[i + 1 :]:
                if (a & b) == mask:
                    is_seam = True
                    break
            if is_seam:
                break

        if not is_seam:
            for a in supersets:
                comp = a ^ mask
                if comp not in cand_set:
                    continue
                for b in by_weight:
                    if b in (a, mask, comp):
                        continue
                    if (a & b) == comp and mask_counts.get(b, 0) > m_px:
                        is_seam = True
                        break
                if is_seam:
                    break

        if is_seam:
            dropped.add(mask)

    remaining = [m for m in candidates if m not in dropped]
    ordered = sorted(remaining, key=lambda m: m.bit_count())
    kept: list[int] = []
    kept_set: set[int] = set()
    for mask in ordered:
        is_disjoint_union = False
        for a in kept:
            if (mask & a) != a:
                continue
            if (mask ^ a) in kept_set:
                is_disjoint_union = True
                break
        if not is_disjoint_union:
            kept.append(mask)
            kept_set.add(mask)

    return kept


def _build_group_options(
    option_masks: list[int],
    has_default: bool,
    mask_bboxes: dict[int, BBox],
    fallback_bbox: BBox | None,
    relative_paths: list[str],
) -> list[TraitOption]:
    inferred_labels = _infer_option_labels(option_masks, relative_paths, has_default)
    options: list[TraitOption] = []
    for opt_idx, mask in enumerate(option_masks):
        bbox = mask_bboxes.get(mask, fallback_bbox)
        options.append(
            TraitOption(
                option_id=f"O{opt_idx:02d}",
                label=inferred_labels[opt_idx],
                support_variants=_mask_to_tuple(mask),
                preview_bbox=bbox,
            )
        )
    return options


def _infer_option_labels(
    option_masks: list[int], relative_paths: list[str], has_default: bool
) -> list[str]:
    variant_tokens: list[list[str]] = []
    for rel in relative_paths:
        p = Path(rel)
        raw_parts = list(p.parent.parts) + [p.stem]
        tokens: list[str] = []
        for part in raw_parts:
            if part in ("", "."):
                continue
            toks = [t for t in _TOKEN_SPLIT_RE.split(part) if t]
            # Combine word + trailing digit (e.g. 'Outfit' + '1' -> 'Outfit 1')
            merged: list[str] = []
            idx = 0
            while idx < len(toks):
                if (
                    idx + 1 < len(toks)
                    and not toks[idx].isdigit()
                    and toks[idx + 1].isdigit()
                ):
                    merged.append(f"{toks[idx]} {toks[idx + 1]}")
                    idx += 2
                else:
                    merged.append(toks[idx])
                    idx += 1
            tokens.extend(merged)
        variant_tokens.append(tokens)

    raw_candidates: list[list[str]] = []
    for opt_idx, mask in enumerate(option_masks):
        members = _mask_to_tuple(mask)
        others: list[int] = []
        for other_idx, other_mask in enumerate(option_masks):
            if other_idx != opt_idx:
                others.extend(_mask_to_tuple(other_mask))

        token_freq: dict[str, int] = defaultdict(int)
        for v_idx in members:
            for tok in set(variant_tokens[v_idx]):
                if tok.isdigit():
                    continue
                token_freq[tok] += 1

        other_freq: dict[str, int] = defaultdict(int)
        for v_idx in others:
            for tok in set(variant_tokens[v_idx]):
                other_freq[tok] += 1

        min_member_hits = max(1, (len(members) * 4 + 4) // 5)
        best_tokens = [
            tok
            for tok, cnt in token_freq.items()
            if cnt >= min_member_hits
            and other_freq.get(tok, 0) <= int(len(others) * 0.15)
        ]
        best_tokens.sort(key=lambda t: (-token_freq[t], -len(t), t.lower()))
        raw_candidates.append(best_tokens)

    unlabeled_count = sum(1 for toks in raw_candidates if not toks)
    labels: list[str] = []
    used_labels: set[str] = set()
    for opt_idx, best_tokens in enumerate(raw_candidates):
        if best_tokens:
            candidate = " ".join(best_tokens[:2])
        elif (has_default and opt_idx == 0) or (
            unlabeled_count == 1 and len(raw_candidates) >= 2
        ):
            candidate = "Default"
        else:
            candidate = f"Option {opt_idx + 1}"

        if candidate in used_labels:
            candidate = f"{candidate} ({opt_idx + 1})"
        used_labels.add(candidate)
        labels.append(candidate)

    return labels


def _is_opaque(pixels: np.ndarray) -> bool:
    if pixels.shape[2] == 3:
        return True
    return bool(np.all(pixels[:, :, 3] == 255))


def _pixels_differ_mask(pixels: np.ndarray, ref_pixels: np.ndarray) -> np.ndarray:
    c_cur = pixels.shape[2]
    c_ref = ref_pixels.shape[2]
    if c_cur == c_ref:
        if (
            c_cur == 4
            and pixels.flags["C_CONTIGUOUS"]
            and ref_pixels.flags["C_CONTIGUOUS"]
        ):
            h, w = pixels.shape[:2]
            return pixels.view(np.uint32).reshape(h, w) != ref_pixels.view(
                np.uint32
            ).reshape(h, w)
        return np.any(pixels != ref_pixels, axis=2)
    if c_cur == 4:
        return np.any(pixels[:, :, :3] != ref_pixels, axis=2) | (pixels[:, :, 3] != 255)
    return np.any(pixels != ref_pixels[:, :, :3], axis=2) | (ref_pixels[:, :, 3] != 255)


def _bgr_to_rgb_if_needed(pixels: np.ndarray, is_bgr: bool) -> np.ndarray:
    if not is_bgr:
        return pixels
    conv = cv2.COLOR_BGRA2RGBA if pixels.shape[2] == 4 else cv2.COLOR_BGR2RGB
    return np.ascontiguousarray(cv2.cvtColor(pixels, conv))


def _load_pixels_for_active_matrix(
    entry: DiscoveredImage, info: ScannedVariantInfo
) -> tuple[np.ndarray, bool]:
    return load_image_pixels_only(
        entry.abs_path, info.export_mode, fast_png_bgr=info.fast_png_bgr
    )


def _ensure_rgba(pixels: np.ndarray) -> np.ndarray:
    if pixels.shape[2] == 4:
        return pixels
    alpha = np.full(pixels.shape[:2] + (1,), 255, dtype=np.uint8)
    return np.ascontiguousarray(np.concatenate((pixels, alpha), axis=2))


def _pack_pixels_at_coords(
    pixels: np.ndarray, ys: np.ndarray, xs: np.ndarray, channels: int
) -> np.ndarray:
    sampled = pixels[ys, xs]
    if channels == 4:
        if sampled.shape[1] == 3:
            out = np.empty((len(ys), 4), dtype=np.uint8)
            out[:, :3] = sampled
            out[:, 3] = 255
            return np.ascontiguousarray(out).view(np.uint32).ravel()
        return np.ascontiguousarray(sampled).view(np.uint32).ravel()
    return (
        sampled[:, 0].astype(np.uint32)
        | (sampled[:, 1].astype(np.uint32) << np.uint32(8))
        | (sampled[:, 2].astype(np.uint32) << np.uint32(16))
    )


def _pack_bgr_pixels_at_coords(
    pixels: np.ndarray, ys: np.ndarray, xs: np.ndarray, channels: int
) -> np.ndarray:
    sampled = pixels[ys, xs]
    packed = (
        sampled[:, 2].astype(np.uint32)
        | (sampled[:, 1].astype(np.uint32) << np.uint32(8))
        | (sampled[:, 0].astype(np.uint32) << np.uint32(16))
    )
    if channels == 4:
        if sampled.shape[1] == 4:
            packed |= sampled[:, 3].astype(np.uint32) << np.uint32(24)
        else:
            packed |= np.uint32(0xFF000000)
    return packed


def _unpack_pixels_into_canvas(
    canvas: np.ndarray,
    ys: np.ndarray,
    xs: np.ndarray,
    packed: np.ndarray,
    channels: int,
) -> None:
    if len(ys) == 0:
        return
    raw_u8 = np.ascontiguousarray(packed, dtype=np.uint32).view(np.uint8).reshape(-1, 4)
    canvas[ys, xs] = raw_u8[:, :channels]


def _unique_masks_to_ints(
    masks: np.ndarray, num_words: int
) -> tuple[list[int], np.ndarray]:
    if num_words == 1:
        uniq, inv = np.unique(masks, return_inverse=True)
        return [int(v) for v in uniq.tolist()], inv
    contiguous = np.ascontiguousarray(masks)
    row_view = contiguous.view(np.dtype((np.void, num_words * 8))).ravel()
    uniq, inv = np.unique(row_view, return_inverse=True)
    ints = [
        int.from_bytes(raw.tobytes(), byteorder="little", signed=False) for raw in uniq
    ]
    return ints, inv


def _mask_to_tuple(mask: int) -> tuple[int, ...]:
    out: list[int] = []
    rem = mask
    while rem:
        lsb = rem & -rem
        out.append(lsb.bit_length() - 1)
        rem ^= lsb
    return tuple(out)


def _lowest_bit(mask: int) -> int:
    return (mask & -mask).bit_length() - 1 if mask else -1


def _tight_bbox(ys: np.ndarray, xs: np.ndarray) -> BBox:
    y0 = int(ys.min())
    y1 = int(ys.max())
    x0 = int(xs.min())
    x1 = int(xs.max())
    return BBox(x=x0, y=y0, width=x1 - x0 + 1, height=y1 - y0 + 1)


def _union_bboxes(bboxes: list[BBox]) -> BBox | None:
    if not bboxes:
        return None
    x0 = min(b.x for b in bboxes)
    y0 = min(b.y for b in bboxes)
    x1 = max(b.x + b.width for b in bboxes)
    y1 = max(b.y + b.height for b in bboxes)
    return BBox(x=x0, y=y0, width=x1 - x0, height=y1 - y0)


def _to_scanned_info(variant_id: int, loaded: LoadedImage) -> ScannedVariantInfo:
    return ScannedVariantInfo(
        variant_id=variant_id,
        abs_path=loaded.abs_path,
        relative_path=loaded.relative_path,
        source_format=loaded.source_format,
        export_mode=loaded.export_mode,
        pixel_sha256=loaded.pixel_sha256,
        mtime_ns=loaded.mtime_ns,
        file_size=loaded.file_size,
        raw_metadata=loaded.raw_metadata,
        fast_png_bgr=loaded.fast_png_bgr,
    )


def _resolve_workers(max_workers: int | None, task_count: int) -> int:
    if max_workers is not None:
        return max(1, min(max_workers, task_count))
    return max(1, min(16, os.cpu_count() or 1, task_count))


def _resolve_io_workers(max_workers: int | None, task_count: int) -> int:
    if max_workers is not None:
        return max(1, min(max_workers, task_count))
    return max(1, min(12, os.cpu_count() or 1, task_count))
