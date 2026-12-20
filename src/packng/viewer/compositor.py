"""Pure-NumPy LRU-cached layer compositor, top-down trait resolver, and region highlighter."""

from __future__ import annotations

import os
import threading
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Literal

import cv2
import numpy as np

from packng.archive import PackngArchive
from packng.codecs import (
    JXL_LARGE_LAYER_AREA,
    CompactDecodedLayer,
    compact_pixels_to_rgba_layer,
    decode_jxl_layer,
    decode_png_layer,
    decode_zstf_compact,
)
from packng.models import (
    ArchiveManifest,
    BBox,
    ControlGroup,
    LayerSpec,
    SceneSpec,
    TraitOption,
    find_dependent_group_ids,
    infer_default_variant_index,
)

HighlightMode = Literal["border", "overlay", "both"]


@dataclass(frozen=True, slots=True)
class HighlightStyle:
    """Visual styling options for toggle region highlighting."""

    mode: HighlightMode = "border"
    border_rgb: tuple[int, int, int] = (255, 0, 0)
    border_opacity: int = 85
    border_stroke: int = 16
    overlay_rgb: tuple[int, int, int] = (255, 0, 0)
    overlay_opacity: int = 40
    subtract_occluded: bool = True

    def __post_init__(self) -> None:
        if self.mode not in ("border", "overlay", "both"):
            raise ValueError(f"Unsupported highlight mode: {self.mode!r}")
        if not 0 <= self.border_opacity <= 100:
            raise ValueError("border_opacity must be between 0 and 100")
        if not 0 <= self.overlay_opacity <= 100:
            raise ValueError("overlay_opacity must be between 0 and 100")
        if self.border_stroke < 1:
            raise ValueError("border_stroke must be >= 1")


@dataclass(frozen=True, slots=True)
class CompositeResult:
    """Rendered RGBA image produced by the compositor."""

    scene_index: int
    variant_index: int | None
    is_exact: bool
    label: str
    rgba_pixels: np.ndarray
    active_layer_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class SelectionResolution:
    """Resolved trait selection mapping to an exact variant or custom scene mix."""

    scene_index: int
    matched_variant_index: int | None
    is_exact: bool
    effective_selections: dict[str, str]
    active_layer_ids: tuple[str, ...]
    available_options: dict[str, frozenset[str]]


class ArchiveCompositor:
    """UI-toolkit-agnostic layer compositor with compact sparse LRU layer cache."""

    def __init__(
        self,
        archive: PackngArchive,
        cache_budget_mb: int = 768,
        composite_cache_mb: int = 256,
    ) -> None:
        """Initialize compositor around an open PackngArchive.

        Args:
            archive: Open PackngArchive instance.
            cache_budget_mb: Maximum decoded layer RAM cache in megabytes.
            composite_cache_mb: Maximum rendered RGBA composite cache in megabytes.
        """
        self.archive = archive
        self._manifest = archive.manifest
        self._cache_lock = threading.Lock()
        self._cache_budget_bytes = max(16, cache_budget_mb) * 1024 * 1024
        self._cache_bytes = 0
        self._layer_cache: OrderedDict[str, CompactDecodedLayer] = OrderedDict()
        self._composite_budget_bytes = max(16, composite_cache_mb) * 1024 * 1024
        self._composite_bytes = 0
        self._composite_cache: OrderedDict[
            tuple[int, tuple[str, ...]], tuple[np.ndarray, int]
        ] = OrderedDict()
        self._swatch_cache: dict[tuple[int, str, str, int], np.ndarray] = {}
        self._variant_thumb_cache: dict[tuple[int, int, int], np.ndarray] = {}
        self._region_mask_budget_bytes = 64 * 1024 * 1024
        self._region_mask_bytes = 0
        self._region_mask_cache: OrderedDict[
            tuple[int, str, str, bool], tuple[BBox, np.ndarray] | None
        ] = OrderedDict()
        self._highlight_budget_bytes = 64 * 1024 * 1024
        self._highlight_bytes = 0
        self._highlight_cache: OrderedDict[
            tuple[int, str, str, HighlightStyle], tuple[np.ndarray, int, int] | None
        ] = OrderedDict()
        self._layer_map_cache: dict[int, dict[str, LayerSpec]] = {}
        self._ordered_controls_cache: dict[
            int, tuple[tuple[ControlGroup, ...], tuple[ControlGroup, ...]]
        ] = {}
        self._layer_scene_dims: dict[str, tuple[int, int]] = {}
        for idx, sc in enumerate(self._manifest.scenes):
            dims = (sc.canvas.width, sc.canvas.height)
            self._layer_map_cache[idx] = sc.layer_map()
            self._layer_scene_dims[sc.base_layer.layer_id] = dims
            for lyr in sc.layers:
                self._layer_scene_dims[lyr.layer_id] = dims

    @property
    def manifest(self) -> ArchiveManifest:
        """Return the current working ArchiveManifest (including unsaved label edits)."""
        return self._manifest

    def scene_count(self) -> int:
        """Return total number of root scenes in the archive."""
        return len(self._manifest.scenes)

    def get_scene(self, scene_idx: int) -> SceneSpec:
        """Return SceneSpec for scene_idx."""
        return self._manifest.scenes[scene_idx]

    def decode_cached_layer(
        self, layer: LayerSpec
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Decode a layer with bounded compact LRU caching in RAM.

        Args:
            layer: LayerSpec to decode.

        Returns:
            Tuple of (pixels uint8 array, optional boolean mask).
        """
        canvas_w, canvas_h = self._layer_scene_dims.get(
            layer.layer_id, (layer.bbox.x + layer.bbox.width, layer.bbox.y + layer.bbox.height)
        )
        entry = self._get_or_decode_compact(layer, canvas_w, canvas_h)
        return _expand_compact_entry(entry, layer, canvas_w)

    def _get_or_decode_compact(
        self, layer: LayerSpec, canvas_w: int, canvas_h: int
    ) -> CompactDecodedLayer:
        key = layer.layer_id
        with self._cache_lock:
            cached = self._layer_cache.get(key)
            if cached is not None:
                self._layer_cache.move_to_end(key)
                return cached

        payload, mask_bytes = self.archive.read_layer_payloads(layer)
        entry = _decode_payload_to_compact(
            layer, payload, mask_bytes, (canvas_w, canvas_h), jxl_threads=0
        )
        with self._cache_lock:
            self._store_layer_entry_locked(key, entry)
        return entry

    def _store_layer_entry_locked(self, key: str, entry: CompactDecodedLayer) -> None:
        existing = self._layer_cache.pop(key, None)
        if existing is not None:
            self._cache_bytes -= existing.nbytes
        item_bytes = entry.nbytes
        while (
            self._layer_cache
            and self._cache_bytes + item_bytes > self._cache_budget_bytes
        ):
            _, evicted = self._layer_cache.popitem(last=False)
            self._cache_bytes -= evicted.nbytes
        self._layer_cache[key] = entry
        self._cache_bytes += item_bytes

    def _prefetch_layers(
        self,
        scene: SceneSpec,
        layers: list[LayerSpec],
        stop_event: threading.Event | None = None,
    ) -> dict[str, CompactDecodedLayer]:
        """Decode uncached layers using two-tier JXL multithreading safely across threads."""
        canvas_dims = (scene.canvas.width, scene.canvas.height)
        result: dict[str, CompactDecodedLayer] = {}
        missing: list[LayerSpec] = []
        seen_missing: set[str] = set()

        with self._cache_lock:
            for layer in layers:
                lid = layer.layer_id
                cached = self._layer_cache.get(lid)
                if cached is not None:
                    self._layer_cache.move_to_end(lid)
                    result[lid] = cached
                elif lid not in seen_missing:
                    seen_missing.add(lid)
                    missing.append(layer)

        if not missing:
            return result
        if stop_event is not None and stop_event.is_set():
            return result

        jobs = [(lyr, *self.archive.read_layer_payloads(lyr)) for lyr in missing]

        mt_jxl_jobs = [
            job
            for job in jobs
            if job[0].codec == "jxl-lossless"
            and (job[0].bbox.area >= JXL_LARGE_LAYER_AREA or len(jobs) <= 2)
        ]
        pool_jobs = [
            job
            for job in jobs
            if not (
                job[0].codec == "jxl-lossless"
                and (job[0].bbox.area >= JXL_LARGE_LAYER_AREA or len(jobs) <= 2)
            )
        ]

        decoded_list: list[tuple[str, CompactDecodedLayer]] = []
        for lyr, payload, mask_bytes in mt_jxl_jobs:
            if stop_event is not None and stop_event.is_set():
                return result
            decoded_list.append(
                (
                    lyr.layer_id,
                    _decode_payload_to_compact(
                        lyr, payload, mask_bytes, canvas_dims, jxl_threads=0
                    ),
                )
            )

        if pool_jobs:
            if stop_event is not None and stop_event.is_set():
                return result
            if len(pool_jobs) == 1:
                lyr, payload, mask_bytes = pool_jobs[0]
                decoded_list.append(
                    (
                        lyr.layer_id,
                        _decode_payload_to_compact(
                            lyr, payload, mask_bytes, canvas_dims, jxl_threads=0
                        ),
                    )
                )
            else:
                workers = min(8, os.cpu_count() or 1, len(pool_jobs))
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    decoded_entries = list(
                        pool.map(
                            lambda item: _decode_payload_to_compact(
                                item[0],
                                item[1],
                                item[2],
                                canvas_dims,
                                jxl_threads=1,
                            ),
                            pool_jobs,
                        )
                    )
                for idx, entry in enumerate(decoded_entries):
                    decoded_list.append((pool_jobs[idx][0].layer_id, entry))

        with self._cache_lock:
            for lid, entry in decoded_list:
                self._store_layer_entry_locked(lid, entry)
                result[lid] = entry

            # Touch requested layers again so base/early layers stay MRU
            for layer in layers:
                lid = layer.layer_id
                if lid in self._layer_cache:
                    self._layer_cache.move_to_end(lid)

        return result

    def _store_composite_locked(
        self, comp_key: tuple[int, tuple[str, ...]], canvas: np.ndarray
    ) -> None:
        existing = self._composite_cache.pop(comp_key, None)
        if existing is not None:
            self._composite_bytes -= existing[1]
        item_bytes = int(canvas.nbytes)
        while (
            self._composite_cache
            and self._composite_bytes + item_bytes > self._composite_budget_bytes
        ):
            _, (_, evicted_bytes) = self._composite_cache.popitem(last=False)
            self._composite_bytes -= evicted_bytes
        self._composite_cache[comp_key] = (canvas, item_bytes)
        self._composite_bytes += item_bytes

    def is_scene_cached(self, scene_idx: int) -> bool:
        """Return True if the default variant composite for scene_idx is in LRU cache."""
        if not (0 <= scene_idx < len(self._manifest.scenes)):
            return False
        scene = self._manifest.scenes[scene_idx]
        default_v = infer_default_variant_index(scene.controls, len(scene.variants))
        v_idx = default_v if default_v is not None else 0
        layer_map = self._layer_map_cache[scene_idx]
        ordered = sorted(
            (layer_map[lid] for lid in scene.variants[v_idx].layer_ids),
            key=lambda item: item.z_order,
        )
        comp_key = (scene_idx, tuple(lyr.layer_id for lyr in ordered))
        with self._cache_lock:
            return comp_key in self._composite_cache

    def prefetch_scene(
        self, scene_idx: int, stop_event: threading.Event | None = None
    ) -> bool:
        """Pre-decode and composite a scene's default variant into LRU cache.

        Safe to call from a background worker thread; aborts cleanly when
        ``stop_event`` is set without mutating UI state.

        Args:
            scene_idx: Target root scene index to warm.
            stop_event: Optional threading.Event for cooperative cancellation.

        Returns:
            True if the scene composite is cached upon return, False if cancelled
            or out of bounds.
        """
        if not (0 <= scene_idx < len(self._manifest.scenes)):
            return False
        if stop_event is not None and stop_event.is_set():
            return False

        scene = self._manifest.scenes[scene_idx]
        default_v = infer_default_variant_index(scene.controls, len(scene.variants))
        v_idx = default_v if default_v is not None else 0
        layer_map = self._layer_map_cache[scene_idx]
        ordered = sorted(
            (layer_map[lid] for lid in scene.variants[v_idx].layer_ids),
            key=lambda item: item.z_order,
        )
        comp_key = (scene_idx, tuple(lyr.layer_id for lyr in ordered))

        with self._cache_lock:
            if comp_key in self._composite_cache:
                return True

        entries = self._prefetch_layers(
            scene, [scene.base_layer, *ordered], stop_event=stop_event
        )
        if stop_event is not None and stop_event.is_set():
            return False
        base_entry = entries.get(scene.base_layer.layer_id)
        if base_entry is None or base_entry.rgba_pixels is None:
            return False
        if any(lyr.layer_id not in entries for lyr in ordered):
            return False

        canvas = base_entry.rgba_pixels.copy()
        _blit_layers_onto_canvas(canvas, ordered, entries)
        if stop_event is not None and stop_event.is_set():
            return False

        with self._cache_lock:
            self._store_composite_locked(comp_key, canvas)
        return True

    def render_layers(
        self, scene_idx: int, layer_ids: tuple[str, ...]
    ) -> np.ndarray:
        """Composite base plus the specified active layers inside scene_idx.

        Strictly isolated to scene_idx; rejects layer IDs belonging to other scenes.

        Args:
            scene_idx: Target root scene index.
            layer_ids: Tuple of delta layer IDs belonging to scene_idx.

        Returns:
            Contiguous RGBA uint8 array of shape (H, W, 4).

        Raises:
            KeyError: If any layer_id does not belong to scene_idx.
        """
        scene = self._manifest.scenes[scene_idx]
        layer_map = self._layer_map_cache[scene_idx]
        ordered = sorted(
            (layer_map[lid] for lid in layer_ids), key=lambda item: item.z_order
        )
        comp_key = (scene_idx, tuple(lyr.layer_id for lyr in ordered))
        with self._cache_lock:
            cached_rgba = self._composite_cache.get(comp_key)
            if cached_rgba is not None:
                self._composite_cache.move_to_end(comp_key)
                return cached_rgba[0]

        entries = self._prefetch_layers(scene, [scene.base_layer, *ordered])
        base_entry = entries[scene.base_layer.layer_id]
        if base_entry.rgba_pixels is None:
            raise ValueError(f"Base layer {scene.base_layer.layer_id} must be dense RGBA")

        canvas = base_entry.rgba_pixels.copy()
        _blit_layers_onto_canvas(canvas, ordered, entries)

        with self._cache_lock:
            self._store_composite_locked(comp_key, canvas)
        return canvas

    def render_variant(self, scene_idx: int, variant_idx: int) -> CompositeResult:
        """Render an exact original variant from scene_idx.

        Args:
            scene_idx: Root scene index.
            variant_idx: Variant index inside that scene.

        Returns:
            CompositeResult with 100% bit-exact RGBA pixels.
        """
        scene = self._manifest.scenes[scene_idx]
        variant = scene.variants[variant_idx]
        rgba = self.render_layers(scene_idx, variant.layer_ids)
        return CompositeResult(
            scene_index=scene_idx,
            variant_index=variant_idx,
            is_exact=True,
            label=variant.relative_path,
            rgba_pixels=rgba,
            active_layer_ids=variant.layer_ids,
        )

    def prewarm_scene(
        self,
        scene_idx: int,
        swatch_size: int = 48,
        progress_cb: Callable[[int, int, str], bool] | None = None,
    ) -> bool:
        """Decode base layer, Variant 0, and all option swatches with progress callbacks.

        Groups swatch generation by representative variant so each needed variant
        is composited at most once.

        Args:
            scene_idx: Target root scene index.
            swatch_size: Swatch icon max pixel dimension.
            progress_cb: Optional callback(done, total, message) returning False to cancel.

        Returns:
            True if completed, False if cancelled via progress_cb.
        """
        scene = self._manifest.scenes[scene_idx]
        layer_map = self._layer_map_cache[scene_idx]
        swatch_targets: list[tuple[str, str, int, BBox | None]] = []
        for ctrl in scene.controls:
            if ctrl.kind == "toggle" and len(ctrl.options) == 2:
                opt = ctrl.options[1]
                rep = opt.support_variants[0] if opt.support_variants else 0
                swatch_targets.append(
                    (ctrl.group_id, opt.option_id, rep, opt.preview_bbox)
                )
            else:
                for opt in ctrl.options:
                    rep = opt.support_variants[0] if opt.support_variants else 0
                    swatch_targets.append(
                        (ctrl.group_id, opt.option_id, rep, opt.preview_bbox)
                    )

        # Group by rep_variant so each needed representative variant is composited once
        swatch_targets.sort(key=lambda item: item[2])
        total_steps = 2 + len(swatch_targets)
        step = 0

        if progress_cb is not None and not progress_cb(
            step,
            total_steps,
            f"Decoding base canvas ({scene.canvas.width}x{scene.canvas.height})...",
        ):
            return False

        # Batch-decode base + all unique layers needed by Variant 0 and all swatches at once
        needed_layers: list[LayerSpec] = [scene.base_layer]
        seen_lids: set[str] = {scene.base_layer.layer_id}
        rep_variants_needed = {0} | {rep for _, _, rep, _ in swatch_targets}
        for v_idx in sorted(rep_variants_needed):
            for lid in scene.variants[v_idx].layer_ids:
                if lid not in seen_lids:
                    seen_lids.add(lid)
                    needed_layers.append(layer_map[lid])
        entries = self._prefetch_layers(scene, needed_layers)
        step += 1

        if progress_cb is not None and not progress_cb(
            step, total_steps, "Compositing initial variant..."
        ):
            return False
        v0_rgba = self.render_variant(scene_idx, 0).rgba_pixels
        step += 1

        base_entry = entries[scene.base_layer.layer_id]
        base_rgba = base_entry.rgba_pixels
        scratch_canvas: np.ndarray | None = None
        last_rep: int | None = None
        last_rgba: np.ndarray | None = None

        for idx, (gid, oid, rep, preview_bbox) in enumerate(swatch_targets, start=1):
            if progress_cb is not None and not progress_cb(
                step,
                total_steps,
                f"Generating toggle preview {idx} / {len(swatch_targets)}...",
            ):
                return False
            cache_key = (scene_idx, gid, oid, swatch_size)
            if cache_key not in self._swatch_cache:
                if rep == 0:
                    rep_rgba = v0_rgba
                elif rep == last_rep and last_rgba is not None:
                    rep_rgba = last_rgba
                else:
                    variant = scene.variants[rep]
                    ordered = sorted(
                        (layer_map[lid] for lid in variant.layer_ids),
                        key=lambda item: item.z_order,
                    )
                    comp_key = (scene_idx, tuple(lyr.layer_id for lyr in ordered))
                    with self._cache_lock:
                        cached = self._composite_cache.get(comp_key)
                    if cached is not None:
                        rep_rgba = cached[0]
                    elif base_rgba is not None:
                        if scratch_canvas is None:
                            scratch_canvas = base_rgba.copy()
                        else:
                            np.copyto(scratch_canvas, base_rgba)
                        rep_entries = self._prefetch_layers(
                            scene, [scene.base_layer, *ordered]
                        )
                        _blit_layers_onto_canvas(scratch_canvas, ordered, rep_entries)
                        rep_rgba = scratch_canvas
                    else:
                        rep_rgba = self.render_variant(scene_idx, rep).rgba_pixels
                    last_rep = rep
                    last_rgba = rep_rgba
                crop = _crop_with_context(rep_rgba, preview_bbox)
                self._swatch_cache[cache_key] = _resize_rgba_fit(crop, swatch_size)
            step += 1

        if progress_cb is not None:
            progress_cb(total_steps, total_steps, "Ready")
        return True

    def selections_for_variant(
        self, scene_idx: int, variant_idx: int
    ) -> dict[str, str]:
        """Return the {group_id: option_id} mapping matching a given variant."""
        scene = self._manifest.scenes[scene_idx]
        selected: dict[str, str] = {}
        for ctrl in scene.controls:
            for opt in ctrl.options:
                if variant_idx in opt.support_variants:
                    selected[ctrl.group_id] = opt.option_id
                    break
            else:
                if ctrl.options:
                    selected[ctrl.group_id] = ctrl.options[0].option_id
        return selected

    def identify_dependent_groups(self, scene_idx: int) -> frozenset[str]:
        """Identify control groups that are mathematically determined by other groups.

        A group is dependent (an overlap/auto-correction group) when removing it
        leaves the number of distinct variant equivalence classes unchanged,
        meaning it provides zero independent user choices beyond the essential groups.

        Args:
            scene_idx: Active root scene index.

        Returns:
            Frozenset of dependent group_ids.
        """
        scene = self._manifest.scenes[scene_idx]
        return find_dependent_group_ids(len(scene.variants), scene.controls)

    def ordered_controls(
        self, scene_idx: int
    ) -> tuple[tuple[ControlGroup, ...], tuple[ControlGroup, ...]]:
        """Split a scene's controls into (essential_controls, dependent_controls)."""
        cached = self._ordered_controls_cache.get(scene_idx)
        if cached is not None:
            return cached
        scene = self._manifest.scenes[scene_idx]
        dep_ids = self.identify_dependent_groups(scene_idx)
        essential = tuple(c for c in scene.controls if c.group_id not in dep_ids)
        dependent = tuple(c for c in scene.controls if c.group_id in dep_ids)
        result = (essential, dependent)
        self._ordered_controls_cache[scene_idx] = result
        return result

    def compute_available_options(
        self,
        scene_idx: int,
        selections: dict[str, str],
        lock_to_originals: bool = True,
    ) -> dict[str, frozenset[str]]:
        """Compute enabled option IDs per group using top-down cascading priority.

        Essential groups are evaluated top-down first; dependent overlap-correction
        groups are always evaluated after essential groups so they never constrain
        or override essential user toggles.

        Args:
            scene_idx: Active root scene index.
            selections: Current {group_id: option_id} selections.
            lock_to_originals: Whether to enforce top-down valid-variant constraints.

        Returns:
            Mapping of group_id -> frozenset of enabled option_ids.
        """
        scene = self._manifest.scenes[scene_idx]
        essential, dependent = self.ordered_controls(scene_idx)
        if not lock_to_originals:
            avail = {
                ctrl.group_id: frozenset(opt.option_id for opt in ctrl.options)
                for ctrl in essential
            }
            for ctrl in dependent:
                avail[ctrl.group_id] = frozenset()
            return avail

        available: dict[str, frozenset[str]] = {}
        prefix_variants = set(range(len(scene.variants)))

        for ctrl in (*essential, *dependent):
            enabled = frozenset(
                opt.option_id
                for opt in ctrl.options
                if bool(prefix_variants.intersection(opt.support_variants))
            )
            available[ctrl.group_id] = enabled
            chosen_id = selections.get(ctrl.group_id)
            chosen_opt = next(
                (o for o in ctrl.options if o.option_id == chosen_id and o.option_id in enabled),
                None,
            )
            if chosen_opt is None:
                chosen_opt = next((o for o in ctrl.options if o.option_id in enabled), None)
            if chosen_opt is not None:
                prefix_variants &= set(chosen_opt.support_variants)

        for ctrl in dependent:
            available[ctrl.group_id] = frozenset()

        return available

    def resolve_selection(
        self,
        scene_idx: int,
        selections: dict[str, str],
        lock_to_originals: bool = True,
        pinned_group_id: str | None = None,
    ) -> SelectionResolution:
        """Resolve UI trait selections within a single scene.

        Never crosses scene boundaries. When lock_to_originals is True, applies
        strict top-down cascading: Groups 0..i constrain Group i+1, disabling
        incompatible lower options and automatically adjusting only lower groups
        whose current choice is no longer compatible.

        Args:
            scene_idx: Active root scene index.
            selections: Mapping of group_id -> selected option_id.
            lock_to_originals: If True, enforce top-down original-variant lock.
            pinned_group_id: Optional group_id changed by the user (kept for API compat).

        Returns:
            SelectionResolution with effective selections, active layers, and
            per-group available option IDs.
        """
        del pinned_group_id  # Top-down order deterministically governs priority
        scene = self._manifest.scenes[scene_idx]
        if not scene.controls:
            v0 = scene.variants[0]
            return SelectionResolution(
                scene_index=scene_idx,
                matched_variant_index=0,
                is_exact=True,
                effective_selections={},
                active_layer_ids=v0.layer_ids,
                available_options={},
            )

        option_lookup: dict[str, dict[str, tuple[int, ...]]] = {
            ctrl.group_id: {opt.option_id: opt.support_variants for opt in ctrl.options}
            for ctrl in scene.controls
        }

        essential, dependent = self.ordered_controls(scene_idx)
        ordered_ctrls = (*essential, *dependent)

        if lock_to_originals:
            prefix_variants = set(range(len(scene.variants)))
            available: dict[str, frozenset[str]] = {}
            resolved_sel: dict[str, str] = {}

            for g_idx, ctrl in enumerate(ordered_ctrls):
                valid_opts = [
                    opt
                    for opt in ctrl.options
                    if bool(prefix_variants.intersection(opt.support_variants))
                ]
                available[ctrl.group_id] = frozenset(opt.option_id for opt in valid_opts)

                requested_id = selections.get(ctrl.group_id)
                chosen = next(
                    (opt for opt in valid_opts if opt.option_id == requested_id),
                    None,
                )
                if chosen is None and valid_opts:
                    # Pick valid option maximizing agreement with remaining lower selections
                    chosen = _best_cascade_option(
                        valid_opts,
                        prefix_variants,
                        ordered_ctrls[g_idx + 1 :],
                        selections,
                    )
                if chosen is not None:
                    resolved_sel[ctrl.group_id] = chosen.option_id
                    prefix_variants &= set(chosen.support_variants)

            matched_idx = min(prefix_variants) if prefix_variants else 0
            variant = scene.variants[matched_idx]
            final_sel = self.selections_for_variant(scene_idx, matched_idx)
            final_avail = self.compute_available_options(
                scene_idx, final_sel, lock_to_originals=True
            )
            return SelectionResolution(
                scene_index=scene_idx,
                matched_variant_index=matched_idx,
                is_exact=True,
                effective_selections=final_sel,
                active_layer_ids=variant.layer_ids,
                available_options=final_avail,
            )

        # Custom Mix unlocked (strictly within scene_idx): essential options enabled
        all_avail = self.compute_available_options(
            scene_idx, selections, lock_to_originals=False
        )
        exact_candidates = set(range(len(scene.variants)))
        for ctrl in essential:
            opt_id = selections.get(ctrl.group_id, ctrl.options[0].option_id)
            exact_candidates &= set(option_lookup[ctrl.group_id].get(opt_id, ()))

        if exact_candidates:
            matched_idx = min(exact_candidates)
            variant = scene.variants[matched_idx]
            return SelectionResolution(
                scene_index=scene_idx,
                matched_variant_index=matched_idx,
                is_exact=True,
                effective_selections=self.selections_for_variant(scene_idx, matched_idx),
                active_layer_ids=variant.layer_ids,
                available_options=all_avail,
            )

        active_group_supports: list[set[int]] = []
        effective: dict[str, str] = {}
        for ctrl in essential:
            opt_id = selections.get(ctrl.group_id, ctrl.options[0].option_id)
            effective[ctrl.group_id] = opt_id
            sup = option_lookup[ctrl.group_id].get(opt_id, ())
            if sup:
                active_group_supports.append(set(sup))
        for ctrl in dependent:
            effective[ctrl.group_id] = selections.get(
                ctrl.group_id, ctrl.options[0].option_id
            )

        synth_layers: list[str] = []
        for layer in sorted(scene.layers, key=lambda lyr: lyr.z_order):
            layer_sup = set(layer.support_variants)
            if layer.role == "shared" and any(
                grp_sup <= layer_sup for grp_sup in active_group_supports
            ):
                synth_layers.append(layer.layer_id)

        return SelectionResolution(
            scene_index=scene_idx,
            matched_variant_index=None,
            is_exact=False,
            effective_selections=effective,
            active_layer_ids=tuple(synth_layers),
            available_options=all_avail,
        )

    def render_selection(
        self,
        scene_idx: int,
        selections: dict[str, str],
        lock_to_originals: bool = True,
        pinned_group_id: str | None = None,
    ) -> tuple[CompositeResult, SelectionResolution]:
        """Resolve selections and render the resulting RGBA image."""
        res = self.resolve_selection(
            scene_idx,
            selections,
            lock_to_originals=lock_to_originals,
            pinned_group_id=pinned_group_id,
        )
        if res.is_exact and res.matched_variant_index is not None:
            comp = self.render_variant(scene_idx, res.matched_variant_index)
            return comp, res

        rgba = self.render_layers(scene_idx, res.active_layer_ids)
        comp = CompositeResult(
            scene_index=scene_idx,
            variant_index=None,
            is_exact=False,
            label="Custom Mix (Synthesized)",
            rgba_pixels=rgba,
            active_layer_ids=res.active_layer_ids,
        )
        return comp, res

    def _store_region_mask(
        self,
        key: tuple[int, str, str, bool],
        value: tuple[BBox, np.ndarray] | None,
    ) -> None:
        old = self._region_mask_cache.pop(key, None)
        if old is not None:
            self._region_mask_bytes -= int(old[1].nbytes)
        item_bytes = int(value[1].nbytes) if value is not None else 0
        while (
            self._region_mask_cache
            and self._region_mask_bytes + item_bytes > self._region_mask_budget_bytes
        ):
            _, evicted = self._region_mask_cache.popitem(last=False)
            if evicted is not None:
                self._region_mask_bytes -= int(evicted[1].nbytes)
        self._region_mask_cache[key] = value
        self._region_mask_bytes += item_bytes

    def _store_highlight(
        self,
        key: tuple[int, str, str, HighlightStyle],
        value: tuple[np.ndarray, int, int] | None,
    ) -> None:
        old = self._highlight_cache.pop(key, None)
        if old is not None:
            self._highlight_bytes -= int(old[0].nbytes)
        item_bytes = int(value[0].nbytes) if value is not None else 0
        while (
            self._highlight_cache
            and self._highlight_bytes + item_bytes > self._highlight_budget_bytes
        ):
            _, evicted = self._highlight_cache.popitem(last=False)
            if evicted is not None:
                self._highlight_bytes -= int(evicted[0].nbytes)
        self._highlight_cache[key] = value
        self._highlight_bytes += item_bytes

    def _get_cropped_region_mask(
        self,
        scene_idx: int,
        group_id: str,
        option_id: str,
        subtract_occluded: bool = True,
    ) -> tuple[BBox, np.ndarray] | None:
        cache_key = (scene_idx, group_id, option_id, subtract_occluded)
        if cache_key in self._region_mask_cache:
            self._region_mask_cache.move_to_end(cache_key)
            return self._region_mask_cache[cache_key]

        scene = self._manifest.scenes[scene_idx]
        layer_map = self._layer_map_cache[scene_idx]
        target_ctrl, target_opt = _find_group_and_option(scene, group_id, option_id)
        height, width = scene.canvas.height, scene.canvas.width
        mask = np.zeros((height, width), dtype=bool)

        opt_sup = set(target_opt.support_variants)
        sibling_sups = [
            set(o.support_variants)
            for o in target_ctrl.options
            if o.option_id != option_id
        ]

        # 1. Exact layers matching this option's support, plus partial sibling-union layers
        matched_layers: list[LayerSpec] = [
            layer
            for layer in scene.layers
            if (l_sup := set(layer.support_variants)) == opt_sup
            or (
                opt_sup
                and opt_sup < l_sup
                and any(not (sib & l_sup) for sib in sibling_sups)
                and _is_union_of_options(l_sup, target_ctrl)
            )
        ]
        if matched_layers:
            matched_ids = {lyr.layer_id for lyr in matched_layers}
            _stamp_layer_group_masks(
                self,
                scene,
                [(matched_layers, matched_ids)],
                mask,
                (layer_map, subtract_occluded),
            )

        # 2. If option is baked into base (e.g. Default option), union sibling option masks
        if not bool(np.any(mask)):
            sib_groups: list[tuple[list[LayerSpec], set[str]]] = []
            for sib in target_ctrl.options:
                if sib.option_id == option_id:
                    continue
                sib_sup = set(sib.support_variants)
                sib_layers = [
                    layer
                    for layer in scene.layers
                    if set(layer.support_variants) == sib_sup
                ]
                if sib_layers:
                    sib_groups.append(
                        (sib_layers, {lyr.layer_id for lyr in sib_layers})
                    )
            if sib_groups:
                _stamp_layer_group_masks(
                    self, scene, sib_groups, mask, (layer_map, subtract_occluded)
                )

        # 3. Fallback to preview_bbox if still empty
        if not bool(np.any(mask)) and target_opt.preview_bbox is not None:
            b = target_opt.preview_bbox
            mask[b.y : b.y + b.height, b.x : b.x + b.width] = True

        cropped = _crop_boolean_mask_tight(mask)
        self._store_region_mask(cache_key, cropped)
        return cropped

    def compute_option_region_mask(
        self,
        scene_idx: int,
        group_id: str,
        option_id: str,
        subtract_occluded: bool = True,
    ) -> np.ndarray:
        """Compute the exact (H, W) boolean pixel mask covered by a toggle option.

        Args:
            scene_idx: Active root scene index.
            group_id: ControlGroup identifier.
            option_id: TraitOption identifier inside the group.
            subtract_occluded: When True, subtract pixels overwritten by higher-Z
                layers in any variant supporting the option's layer so Z-order
                absorbed overlap pixels are hidden from the highlight.

        Returns:
            Boolean NumPy array of shape (H, W) marking pixels modified by the option.

        Raises:
            KeyError: If group_id or option_id does not exist in scene_idx.
        """
        scene = self._manifest.scenes[scene_idx]
        full = np.zeros((scene.canvas.height, scene.canvas.width), dtype=bool)
        cropped = self._get_cropped_region_mask(
            scene_idx, group_id, option_id, subtract_occluded=subtract_occluded
        )
        if cropped is not None:
            bbox, sub = cropped
            full[bbox.y : bbox.y + bbox.height, bbox.x : bbox.x + bbox.width] = sub
        return full

    def render_option_highlight_cropped(
        self,
        scene_idx: int,
        group_id: str,
        option_id: str,
        style: HighlightStyle,
    ) -> tuple[np.ndarray, int, int] | None:
        """Render a tight-cropped RGBA highlight overlay and canvas (x, y) offset.

        Avoids allocating and uploading a full-canvas transparent bitmap when an
        option covers only a localized region of the artwork.

        Args:
            scene_idx: Active root scene index.
            group_id: ControlGroup identifier.
            option_id: TraitOption identifier.
            style: HighlightStyle controlling border/overlay color, opacity, and stroke.

        Returns:
            Tuple of (cropped RGBA uint8 array, offset_x, offset_y), or None if empty.
        """
        hl_key = (scene_idx, group_id, option_id, style)
        if hl_key in self._highlight_cache:
            self._highlight_cache.move_to_end(hl_key)
            return self._highlight_cache[hl_key]

        cropped = self._get_cropped_region_mask(
            scene_idx, group_id, option_id, subtract_occluded=style.subtract_occluded
        )
        if cropped is None:
            self._store_highlight(hl_key, None)
            return None

        scene = self._manifest.scenes[scene_idx]
        bbox, sub_mask = cropped
        pad = (style.border_stroke + 2) if style.mode in ("border", "both") else 0
        px0 = max(0, bbox.x - pad)
        py0 = max(0, bbox.y - pad)
        px1 = min(scene.canvas.width, bbox.x + bbox.width + pad)
        py1 = min(scene.canvas.height, bbox.y + bbox.height + pad)

        padded = np.zeros((py1 - py0, px1 - px0), dtype=bool)
        oy = bbox.y - py0
        ox = bbox.x - px0
        padded[oy : oy + bbox.height, ox : ox + bbox.width] = sub_mask

        rgba = _render_highlight_cropped_rgba(
            padded,
            BBox(x=ox, y=oy, width=bbox.width, height=bbox.height),
            sub_mask,
            style,
        )
        result = (rgba, px0, py0)
        self._store_highlight(hl_key, result)
        return result

    def render_option_highlight(
        self,
        scene_idx: int,
        group_id: str,
        option_id: str,
        style: HighlightStyle,
    ) -> np.ndarray:
        """Render an RGBA highlight overlay (outside border and/or fill) for an option.

        Args:
            scene_idx: Active root scene index.
            group_id: ControlGroup identifier.
            option_id: TraitOption identifier.
            style: HighlightStyle controlling border/overlay color, opacity, and stroke.

        Returns:
            Contiguous RGBA uint8 array of shape (H, W, 4) ready to composite on top
            of the canvas view.
        """
        scene = self._manifest.scenes[scene_idx]
        full = np.zeros((scene.canvas.height, scene.canvas.width, 4), dtype=np.uint8)
        cropped = self.render_option_highlight_cropped(
            scene_idx, group_id, option_id, style
        )
        if cropped is not None:
            rgba, ox, oy = cropped
            ch, cw, _ = rgba.shape
            full[oy : oy + ch, ox : ox + cw] = rgba
        return full

    def generate_option_swatch(
        self,
        scene_idx: int,
        group_id: str,
        option_id: str,
        max_size: int = 56,
    ) -> np.ndarray:
        """Render a cropped in-memory RGBA visual preview swatch for a trait option.

        Args:
            scene_idx: Root scene index.
            group_id: ControlGroup identifier.
            option_id: TraitOption identifier inside the group.
            max_size: Maximum swatch width/height in pixels.

        Returns:
            Contiguous RGBA uint8 thumbnail array.

        Raises:
            KeyError: If group_id or option_id does not exist in scene_idx.
        """
        cache_key = (scene_idx, group_id, option_id, max_size)
        cached = self._swatch_cache.get(cache_key)
        if cached is not None:
            return cached

        scene = self._manifest.scenes[scene_idx]
        _, target_opt = _find_group_and_option(scene, group_id, option_id)

        rep_variant = self._pick_default_anchored_variant(
            scene_idx, group_id, target_opt.support_variants
        )
        full_rgba = self.render_variant(scene_idx, rep_variant).rgba_pixels
        crop = _crop_with_context(full_rgba, target_opt.preview_bbox)
        swatch = _resize_rgba_fit(crop, max_size)
        self._swatch_cache[cache_key] = swatch
        return swatch

    def generate_variant_thumbnail(
        self,
        scene_idx: int,
        variant_idx: int,
        max_size: int = 160,
    ) -> np.ndarray:
        """Render a cached full-frame RGBA thumbnail for a single scene variant.

        Args:
            scene_idx: Root scene index.
            variant_idx: Zero-based variant index inside the scene.
            max_size: Maximum thumbnail width/height in pixels.

        Returns:
            Contiguous RGBA uint8 thumbnail array.
        """
        cache_key = (scene_idx, variant_idx, max_size)
        cached = self._variant_thumb_cache.get(cache_key)
        if cached is not None:
            return cached
        full_rgba = self.render_variant(scene_idx, variant_idx).rgba_pixels
        thumb = _resize_rgba_fit(full_rgba, max_size)
        self._variant_thumb_cache[cache_key] = thumb
        return thumb

    def _pick_default_anchored_variant(
        self,
        scene_idx: int,
        group_id: str,
        support_variants: tuple[int, ...],
    ) -> int:
        if not support_variants:
            return 0
        if len(support_variants) == 1:
            return support_variants[0]
        essential, _ = self.ordered_controls(scene_idx)
        default_sets = [
            frozenset(grp.options[0].support_variants)
            for grp in essential
            if grp.group_id != group_id and grp.options
        ]
        if not default_sets:
            return support_variants[0]
        return max(
            support_variants,
            key=lambda v_idx: (sum(1 for s in default_sets if v_idx in s), -v_idx),
        )

    def update_scene_labels(
        self,
        scene_idx: int,
        new_controls: tuple[ControlGroup, ...],
        new_scene_label: str | None = None,
    ) -> ArchiveManifest:
        """Update scene label and control group names/ordering in memory.

        Preserves cached swatches, region masks, and highlight bitmaps for options
        whose support variants and preview bounding boxes did not change.

        Args:
            scene_idx: Target scene index.
            new_controls: Updated tuple of ControlGroup objects.
            new_scene_label: Optional updated scene display label.

        Returns:
            Updated ArchiveManifest ready for persistence via update_manifest().
        """
        scenes = list(self._manifest.scenes)
        old_scene = scenes[scene_idx]
        old_sigs = {
            (ctrl.group_id, opt.option_id): (opt.support_variants, opt.preview_bbox)
            for ctrl in old_scene.controls
            for opt in ctrl.options
        }
        new_sigs = {
            (ctrl.group_id, opt.option_id): (opt.support_variants, opt.preview_bbox)
            for ctrl in new_controls
            for opt in ctrl.options
        }
        changed_opts = {
            key
            for key in (old_sigs.keys() | new_sigs.keys())
            if old_sigs.get(key) != new_sigs.get(key)
        }

        updated_scene = replace(
            old_scene,
            label=new_scene_label if new_scene_label is not None else old_scene.label,
            controls=new_controls,
        )
        scenes[scene_idx] = updated_scene
        self._manifest = replace(self._manifest, scenes=tuple(scenes))
        self._ordered_controls_cache.pop(scene_idx, None)

        if changed_opts:
            default_changed = any(opt_id == "O00" for _, opt_id in changed_opts)
            self._swatch_cache = {
                k: v
                for k, v in self._swatch_cache.items()
                if k[0] != scene_idx
                or (not default_changed and (k[1], k[2]) not in changed_opts)
            }
            for k in [
                key
                for key in self._region_mask_cache
                if key[0] == scene_idx and (key[1], key[2]) in changed_opts
            ]:
                evicted = self._region_mask_cache.pop(k, None)
                if evicted is not None:
                    self._region_mask_bytes -= int(evicted[1].nbytes)
            for k in [
                key
                for key in self._highlight_cache
                if key[0] == scene_idx and (key[1], key[2]) in changed_opts
            ]:
                evicted_hl = self._highlight_cache.pop(k, None)
                if evicted_hl is not None:
                    self._highlight_bytes -= int(evicted_hl[0].nbytes)

        return self._manifest


def _pack_rgba_u32(rgb: tuple[int, int, int], opacity_pct: int) -> np.uint32:
    alpha = int(round(opacity_pct * 255 / 100.0))
    return np.uint32(
        rgb[0] | (rgb[1] << 8) | (rgb[2] << 16) | (alpha << 24)
    )


def _render_highlight_cropped_rgba(
    padded_mask: np.ndarray,
    inner_bbox: BBox,
    inner_mask: np.ndarray,
    style: HighlightStyle,
) -> np.ndarray:
    height, width = padded_mask.shape
    rgba = np.zeros((height, width, 4), dtype=np.uint8)
    rgba_u32 = rgba.view(np.uint32).reshape(height, width)

    if style.mode in ("overlay", "both"):
        ov_u32 = _pack_rgba_u32(style.overlay_rgb, style.overlay_opacity)
        roi_u32 = rgba_u32[
            inner_bbox.y : inner_bbox.y + inner_bbox.height,
            inner_bbox.x : inner_bbox.x + inner_bbox.width,
        ]
        np.copyto(roi_u32, ov_u32, where=inner_mask)

    if style.mode in ("border", "both"):
        dist_sub = cv2.distanceTransform(
            (~padded_mask).astype(np.uint8), cv2.DIST_L2, 5
        )
        border_sub = (~padded_mask) & (dist_sub <= float(style.border_stroke))
        bd_u32 = _pack_rgba_u32(style.border_rgb, style.border_opacity)
        np.copyto(rgba_u32, bd_u32, where=border_sub)

    return rgba


def render_highlight_rgba(
    mask: np.ndarray,
    style: HighlightStyle,
    dist_outside: np.ndarray | None = None,
) -> np.ndarray:
    """Render an outside-only Euclidean border and/or region fill into an RGBA bitmap.

    Args:
        mask: Boolean (H, W) array indicating the toggle's covered pixels.
        style: HighlightStyle specifying mode, RGB colors, opacities, and stroke width.
        dist_outside: Optional precomputed cv2.distanceTransform of (~mask).

    Returns:
        Contiguous RGBA uint8 array of shape (H, W, 4).
    """
    height, width = mask.shape
    rgba = np.zeros((height, width, 4), dtype=np.uint8)
    tight = _crop_boolean_mask_tight(mask)
    if tight is None:
        return rgba
    bbox, sub_mask = tight
    rgba_u32 = rgba.view(np.uint32).reshape(height, width)

    if style.mode in ("overlay", "both"):
        ov_u32 = _pack_rgba_u32(style.overlay_rgb, style.overlay_opacity)
        roi_u32 = rgba_u32[
            bbox.y : bbox.y + bbox.height, bbox.x : bbox.x + bbox.width
        ]
        np.copyto(roi_u32, ov_u32, where=sub_mask)

    if style.mode in ("border", "both"):
        bd_u32 = _pack_rgba_u32(style.border_rgb, style.border_opacity)
        if dist_outside is not None:
            border_mask = (~mask) & (dist_outside <= float(style.border_stroke))
            np.copyto(rgba_u32, bd_u32, where=border_mask)
        else:
            pad = style.border_stroke + 2
            py0 = max(0, bbox.y - pad)
            py1 = min(height, bbox.y + bbox.height + pad)
            px0 = max(0, bbox.x - pad)
            px1 = min(width, bbox.x + bbox.width + pad)
            sub_padded = mask[py0:py1, px0:px1]
            dist_sub = cv2.distanceTransform(
                (~sub_padded).astype(np.uint8), cv2.DIST_L2, 5
            )
            border_sub = (~sub_padded) & (dist_sub <= float(style.border_stroke))
            np.copyto(rgba_u32[py0:py1, px0:px1], bd_u32, where=border_sub)

    return rgba


def _blit_layers_onto_canvas(
    canvas: np.ndarray,
    ordered: list[LayerSpec],
    entries: dict[str, CompactDecodedLayer],
) -> None:
    canvas_u32 = canvas.view(np.uint32).ravel()
    for layer in ordered:
        entry = entries[layer.layer_id]
        if entry.flat_indices is not None and entry.sparse_rgba_u32 is not None:
            canvas_u32[entry.flat_indices] = entry.sparse_rgba_u32
        elif entry.rgba_pixels is not None:
            b = layer.bbox
            region = canvas[b.y : b.y + b.height, b.x : b.x + b.width]
            if entry.mask is not None:
                cv2.copyTo(entry.rgba_pixels, entry.mask.view(np.uint8), region)
            else:
                region[:, :] = entry.rgba_pixels


def _crop_boolean_mask_tight(mask: np.ndarray) -> tuple[BBox, np.ndarray] | None:
    row_any = np.any(mask, axis=1)
    if not bool(np.any(row_any)):
        return None
    nz_rows = np.flatnonzero(row_any)
    y0 = int(nz_rows[0])
    y1 = int(nz_rows[-1]) + 1
    col_any = np.any(mask[y0:y1], axis=0)
    nz_cols = np.flatnonzero(col_any)
    x0 = int(nz_cols[0])
    x1 = int(nz_cols[-1]) + 1
    bbox = BBox(x=x0, y=y0, width=x1 - x0, height=y1 - y0)
    return bbox, np.ascontiguousarray(mask[y0:y1, x0:x1])


def _find_group_and_option(
    scene: SceneSpec, group_id: str, option_id: str
) -> tuple[ControlGroup, TraitOption]:
    for ctrl in scene.controls:
        if ctrl.group_id == group_id:
            for opt in ctrl.options:
                if opt.option_id == option_id:
                    return ctrl, opt
    raise KeyError(f"Option {group_id}/{option_id} not found in scene {scene.scene_id}")


def _is_union_of_options(layer_sup: set[int], ctrl: ControlGroup) -> bool:
    covered: set[int] = set()
    for opt in ctrl.options:
        o_sup = set(opt.support_variants)
        if o_sup and o_sup <= layer_sup:
            covered |= o_sup
    return covered == layer_sup


def _decode_payload_to_compact(
    layer: LayerSpec,
    payload: bytes,
    mask_bytes: bytes | None,
    canvas_dims: tuple[int, int],
    jxl_threads: int = 1,
) -> CompactDecodedLayer:
    canvas_w, canvas_h = canvas_dims
    if layer.codec == "zstd-filtered":
        entry = decode_zstf_compact(
            payload, layer.bbox.x, layer.bbox.y, canvas_w, canvas_h
        )
    elif layer.codec == "png":
        pixels, mask = decode_png_layer(payload, mask_bytes, layer.mode)
        entry = compact_pixels_to_rgba_layer(
            pixels, mask, layer.bbox.x, layer.bbox.y, canvas_dims
        )
    elif layer.codec == "jxl-lossless":
        pixels, mask = decode_jxl_layer(
            payload, mask_bytes, layer.mode, numthreads=jxl_threads
        )
        entry = compact_pixels_to_rgba_layer(
            pixels, mask, layer.bbox.x, layer.bbox.y, canvas_dims
        )
    else:
        raise ValueError(f"Unsupported layer codec: {layer.codec!r}")

    expected_shape = (layer.bbox.height, layer.bbox.width)
    if (entry.height, entry.width) != expected_shape:
        raise ValueError(
            f"Layer {layer.layer_id} decoded shape {(entry.height, entry.width)} "
            f"mismatches bbox {expected_shape}"
        )
    return entry


def _expand_compact_entry(
    entry: CompactDecodedLayer, layer: LayerSpec, canvas_width: int
) -> tuple[np.ndarray, np.ndarray | None]:
    if entry.rgba_pixels is not None:
        if entry.source_channels == 3:
            return np.ascontiguousarray(entry.rgba_pixels[:, :, :3]), entry.mask
        return entry.rgba_pixels, entry.mask

    assert entry.flat_indices is not None and entry.sparse_rgba_u32 is not None
    b = layer.bbox
    rgba = np.zeros((b.height, b.width, 4), dtype=np.uint8)
    mask = np.zeros((b.height, b.width), dtype=bool)
    ys, xs = np.divmod(entry.flat_indices, canvas_width)
    ly = ys - b.y
    lx = xs - b.x
    vals_rgba = entry.sparse_rgba_u32.view(np.uint8).reshape(-1, 4)
    rgba[ly, lx] = vals_rgba
    mask[ly, lx] = True
    if entry.source_channels == 3:
        return np.ascontiguousarray(rgba[:, :, :3]), mask
    return rgba, mask


def _collect_higher_occluders(
    scene: SceneSpec,
    layer: LayerSpec,
    exclude_ids: set[str],
    layer_by_id: dict[str, LayerSpec],
) -> list[LayerSpec]:
    b = layer.bbox
    bx1 = b.x + b.width
    by1 = b.y + b.height
    seen: set[str] = set()
    occluders: list[LayerSpec] = []
    for v_idx in layer.support_variants:
        if v_idx < 0 or v_idx >= len(scene.variants):
            continue
        for other_id in scene.variants[v_idx].layer_ids:
            if other_id in seen or other_id in exclude_ids:
                continue
            other = layer_by_id.get(other_id)
            if other is None or other.z_order <= layer.z_order:
                continue
            ob = other.bbox
            if (
                ob.x < bx1
                and ob.x + ob.width > b.x
                and ob.y < by1
                and ob.y + ob.height > b.y
            ):
                seen.add(other_id)
                occluders.append(other)
    return occluders


def _stamp_entry_into_mask(
    entry: CompactDecodedLayer, layer: LayerSpec, target_2d: np.ndarray
) -> None:
    if entry.flat_indices is not None:
        target_2d.ravel()[entry.flat_indices] = True
        return
    b = layer.bbox
    roi = target_2d[b.y : b.y + b.height, b.x : b.x + b.width]
    if entry.mask is not None:
        roi |= entry.mask
    elif layer.mode == "alpha_key" and entry.rgba_pixels is not None:
        roi |= entry.rgba_pixels[:, :, 3] != 0
    else:
        roi[:, :] = True


def _clear_occluder_from_mask(
    o_entry: CompactDecodedLayer,
    other: LayerSpec,
    layer_bbox: BBox,
    layer_buf_2d: np.ndarray,
) -> None:
    if o_entry.flat_indices is not None:
        layer_buf_2d.ravel()[o_entry.flat_indices] = False
        return
    ob = other.bbox
    ix0 = max(layer_bbox.x, ob.x)
    iy0 = max(layer_bbox.y, ob.y)
    ix1 = min(layer_bbox.x + layer_bbox.width, ob.x + ob.width)
    iy1 = min(layer_bbox.y + layer_bbox.height, ob.y + ob.height)
    if ix1 <= ix0 or iy1 <= iy0:
        return
    dst = layer_buf_2d[iy0:iy1, ix0:ix1]
    if o_entry.mask is not None:
        dst &= ~o_entry.mask[iy0 - ob.y : iy1 - ob.y, ix0 - ob.x : ix1 - ob.x]
    elif other.mode == "alpha_key" and o_entry.rgba_pixels is not None:
        src = (
            o_entry.rgba_pixels[iy0 - ob.y : iy1 - ob.y, ix0 - ob.x : ix1 - ob.x, 3]
            != 0
        )
        dst &= ~src
    else:
        dst[:, :] = False


def _stamp_layer_group_masks(
    compositor: ArchiveCompositor,
    scene: SceneSpec,
    layer_groups: list[tuple[list[LayerSpec], set[str]]],
    out_mask: np.ndarray,
    opts: tuple[dict[str, LayerSpec], bool],
) -> None:
    layer_by_id, subtract_occluded = opts
    all_to_prefetch: list[LayerSpec] = []
    seen_lids: set[str] = set()
    layer_occluders: list[tuple[LayerSpec, list[LayerSpec]]] = []

    for layers, exclude_ids in layer_groups:
        for lyr in layers:
            if lyr.layer_id not in seen_lids:
                seen_lids.add(lyr.layer_id)
                all_to_prefetch.append(lyr)
            occs = (
                _collect_higher_occluders(scene, lyr, exclude_ids, layer_by_id)
                if subtract_occluded
                else []
            )
            layer_occluders.append((lyr, occs))
            for occ in occs:
                if occ.layer_id not in seen_lids:
                    seen_lids.add(occ.layer_id)
                    all_to_prefetch.append(occ)

    if not all_to_prefetch:
        return
    entries = compositor._prefetch_layers(scene, all_to_prefetch)

    if len(layer_occluders) == 1:
        lyr, occs = layer_occluders[0]
        _stamp_entry_into_mask(entries[lyr.layer_id], lyr, out_mask)
        for occ in occs:
            _clear_occluder_from_mask(entries[occ.layer_id], occ, lyr.bbox, out_mask)
        return

    scratch_2d: np.ndarray | None = None
    for lyr, occs in layer_occluders:
        entry = entries[lyr.layer_id]
        if not occs:
            _stamp_entry_into_mask(entry, lyr, out_mask)
            continue
        if scratch_2d is None:
            scratch_2d = np.zeros_like(out_mask)
        b = lyr.bbox
        _stamp_entry_into_mask(entry, lyr, scratch_2d)
        for occ in occs:
            _clear_occluder_from_mask(entries[occ.layer_id], occ, b, scratch_2d)
        roi_scratch = scratch_2d[b.y : b.y + b.height, b.x : b.x + b.width]
        out_mask[b.y : b.y + b.height, b.x : b.x + b.width] |= roi_scratch
        roi_scratch[:, :] = False


def _best_cascade_option(
    valid_opts: list[TraitOption],
    prefix_variants: set[int],
    lower_controls: tuple[ControlGroup, ...],
    selections: dict[str, str],
) -> TraitOption:
    best_opt = valid_opts[0]
    best_score = -1
    for opt in valid_opts:
        cand_vars = prefix_variants.intersection(opt.support_variants)
        score = 0
        for l_ctrl in lower_controls:
            req_id = selections.get(l_ctrl.group_id)
            if req_id is None:
                continue
            l_opt = next((o for o in l_ctrl.options if o.option_id == req_id), None)
            if l_opt is not None and bool(cand_vars.intersection(l_opt.support_variants)):
                score += 1
        if score > best_score:
            best_score = score
            best_opt = opt
    return best_opt


def _crop_with_context(rgba: np.ndarray, bbox: BBox | None) -> np.ndarray:
    height, width, _ = rgba.shape
    if bbox is None:
        return rgba
    pad_x = max(4, int(bbox.width * 0.12))
    pad_y = max(4, int(bbox.height * 0.12))
    x0 = max(0, bbox.x - pad_x)
    y0 = max(0, bbox.y - pad_y)
    x1 = min(width, bbox.x + bbox.width + pad_x)
    y1 = min(height, bbox.y + bbox.height + pad_y)
    return rgba[y0:y1, x0:x1]


def _resize_rgba_fit(crop: np.ndarray, max_size: int) -> np.ndarray:
    height, width, _ = crop.shape
    scale = min(max_size / max(1, width), max_size / max(1, height), 1.0)
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    if new_w == width and new_h == height:
        return np.ascontiguousarray(crop)
    # Pre-decimate huge crops to ~4x target size before INTER_AREA box filtering
    step_y = max(1, height // (new_h * 4))
    step_x = max(1, width // (new_w * 4))
    src = crop[::step_y, ::step_x] if (step_y > 1 or step_x > 1) else crop
    resized = cv2.resize(
        np.ascontiguousarray(src),
        (new_w, new_h),
        interpolation=cv2.INTER_AREA,
    )
    return np.ascontiguousarray(resized)
