"""Unit tests for the pure-NumPy viewer ArchiveCompositor."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from packng.archive import PackngArchive, pack_inputs
from packng.io_image import compute_pixel_sha256, convert_canvas_to_export_mode
from packng.models import (
    ControlGroup,
    PackConfig,
    TraitOption,
    find_dependent_group_ids,
)
from packng.viewer.compositor import (
    ArchiveCompositor,
    HighlightStyle,
    render_highlight_rgba,
)


def test_compositor_renders_exact_variants_and_caches_layers(
    combinatorial_dataset: Path, outputs_root: Path
) -> None:
    arc_path = outputs_root / "comp_combinatorial.packng"
    pack_inputs(
        [combinatorial_dataset],
        arc_path,
        PackConfig(compression_level=3, min_shared_savings=64),
    )

    with PackngArchive(arc_path) as arc:
        comp = ArchiveCompositor(arc, cache_budget_mb=32)
        scene = comp.get_scene(0)
        for v_idx, variant in enumerate(scene.variants):
            result = comp.render_variant(0, v_idx)
            assert result.is_exact is True
            export_arr = convert_canvas_to_export_mode(
                result.rgba_pixels, variant.export_mode
            )
            assert compute_pixel_sha256(export_arr) == variant.pixel_sha256


def test_lock_to_originals_snaps_and_unlock_synthesizes_custom_mix(
    incomplete_unlabeled_dataset: Path, outputs_root: Path
) -> None:
    arc_path = outputs_root / "comp_incomplete.packng"
    pack_inputs(
        [incomplete_unlabeled_dataset],
        arc_path,
        PackConfig(compression_level=3, min_shared_savings=32),
    )

    with PackngArchive(arc_path) as arc:
        comp = ArchiveCompositor(arc)
        scene = comp.get_scene(0)
        assert len(scene.controls) >= 2

        # Find a selection pair across any two controls with no original variant
        missing_sel: dict[str, str] | None = None
        pinned_gid: str | None = None
        for idx_a, ga in enumerate(scene.controls):
            for gb in scene.controls[idx_a + 1 :]:
                for oa in ga.options:
                    for ob in gb.options:
                        if not (set(oa.support_variants) & set(ob.support_variants)):
                            missing_sel = {
                                ctrl.group_id: ctrl.options[0].option_id
                                for ctrl in scene.controls
                            }
                            missing_sel[ga.group_id] = oa.option_id
                            missing_sel[gb.group_id] = ob.option_id
                            pinned_gid = ga.group_id
                            break
                    if missing_sel is not None:
                        break
                if missing_sel is not None:
                    break
            if missing_sel is not None:
                break

        assert missing_sel is not None
        assert pinned_gid is not None

        # Top-down cascading: selecting ga's option keeps ga pinned, disables incompatible
        # options in lower group gb, and snaps gb to a compatible option
        locked_comp, locked_res = comp.render_selection(
            0, missing_sel, lock_to_originals=True, pinned_group_id=pinned_gid
        )
        assert locked_res.is_exact is True
        assert locked_res.matched_variant_index is not None
        assert locked_res.effective_selections[pinned_gid] == missing_sel[pinned_gid]
        assert locked_comp.is_exact is True
        # Lower incompatible option must be excluded from available_options
        lower_gid = [gid for gid in missing_sel if gid != pinned_gid][-1]
        assert missing_sel[lower_gid] not in locked_res.available_options[lower_gid]

        # Unlocked Custom Mix enables all options and synthesizes novel combination
        free_comp, free_res = comp.render_selection(
            0, missing_sel, lock_to_originals=False, pinned_group_id=pinned_gid
        )
        assert free_res.is_exact is False
        assert free_res.matched_variant_index is None
        assert free_comp.is_exact is False
        assert missing_sel[lower_gid] in free_res.available_options[lower_gid]
        assert free_comp.rgba_pixels.shape == (100, 100, 4)


def test_compositor_prevents_cross_scene_layer_mixing(
    multi_scene_dataset: Path, outputs_root: Path
) -> None:
    arc_path = outputs_root / "comp_multiscene.packng"
    pack_inputs([multi_scene_dataset], arc_path, PackConfig(compression_level=3))

    with PackngArchive(arc_path) as arc:
        comp = ArchiveCompositor(arc)
        assert comp.scene_count() == 3
        scene1_layers = comp.get_scene(1).layers
        assert len(scene1_layers) >= 1
        with pytest.raises(KeyError):
            comp.render_layers(0, (scene1_layers[0].layer_id,))


def test_compositor_generates_swatches_and_updates_labels(
    combinatorial_dataset: Path, outputs_root: Path
) -> None:
    arc_path = outputs_root / "comp_swatches.packng"
    pack_inputs(
        [combinatorial_dataset],
        arc_path,
        PackConfig(compression_level=3, min_shared_savings=64),
    )

    with PackngArchive(arc_path) as arc:
        comp = ArchiveCompositor(arc)
        ctrl = comp.get_scene(0).controls[0]
        opt = ctrl.options[0]
        swatch = comp.generate_option_swatch(0, ctrl.group_id, opt.option_id, max_size=48)
        assert swatch.ndim == 3 and swatch.shape[2] == 4
        assert max(swatch.shape[0], swatch.shape[1]) <= 48

        renamed_ctrl = replace(ctrl, label="Renamed Axis")
        new_controls = (renamed_ctrl,) + comp.get_scene(0).controls[1:]
        updated = comp.update_scene_labels(0, new_controls, new_scene_label="Main Scene")
        assert updated.scenes[0].label == "Main Scene"
        assert updated.scenes[0].controls[0].label == "Renamed Axis"


def test_highlight_style_defaults_and_outside_border_vs_overlay_rendering() -> None:
    default_style = HighlightStyle()
    assert default_style.mode == "border"
    assert default_style.border_rgb == (255, 0, 0)
    assert default_style.border_opacity == 85
    assert default_style.border_stroke == 16
    assert default_style.overlay_rgb == (255, 0, 0)
    assert default_style.overlay_opacity == 40

    mask = np.zeros((80, 80), dtype=bool)
    mask[30:50, 30:50] = True

    border_rgba = render_highlight_rgba(
        mask, HighlightStyle(mode="border", border_stroke=4, border_opacity=85)
    )
    # Interior of mask must remain untouched (border is strictly outside)
    assert bool(np.all(border_rgba[mask][:, 3] == 0))
    # Pixels 1..4 px outside the mask receive the border color and alpha
    assert int(border_rgba[28, 40, 0]) == 255
    assert int(border_rgba[28, 40, 3]) == int(round(0.85 * 255))
    # Far outside pixels remain transparent
    assert int(border_rgba[5, 5, 3]) == 0

    overlay_rgba = render_highlight_rgba(
        mask, HighlightStyle(mode="overlay", overlay_opacity=40)
    )
    assert bool(np.all(overlay_rgba[~mask][:, 3] == 0))
    assert int(overlay_rgba[40, 40, 0]) == 255
    assert int(overlay_rgba[40, 40, 3]) == int(round(0.40 * 255))

    both_rgba = render_highlight_rgba(
        mask, HighlightStyle(mode="both", border_stroke=3)
    )
    assert int(both_rgba[40, 40, 3]) == int(round(0.40 * 255))
    assert int(both_rgba[28, 40, 3]) == int(round(0.85 * 255))


def test_compositor_option_region_mask_and_highlight_overlay(
    combinatorial_dataset: Path, outputs_root: Path
) -> None:
    arc_path = outputs_root / "comp_highlight.packng"
    pack_inputs(
        [combinatorial_dataset],
        arc_path,
        PackConfig(compression_level=3, min_shared_savings=64),
    )

    with PackngArchive(arc_path) as arc:
        comp = ArchiveCompositor(arc)
        ctrl = comp.get_scene(0).controls[0]
        opt = ctrl.options[-1]
        mask = comp.compute_option_region_mask(0, ctrl.group_id, opt.option_id)
        assert mask.shape == (120, 100)
        assert int(mask.sum()) > 0
        overlay = comp.render_option_highlight(
            0, ctrl.group_id, opt.option_id, HighlightStyle()
        )
        assert overlay.shape == (120, 100, 4)
        assert bool(np.any(overlay[:, :, 3] > 0))


def test_find_dependent_group_ids_identifies_overlap_correction_group() -> None:
    # 4 Red Rects (G00) x 4 Blue Squares (G02) x 2 Yellow Bars (G03) = 32 variants,
    # plus a redundant G01 overlap group.
    g00 = ControlGroup(
        group_id="G00",
        label="Group 1",
        kind="radio",
        options=tuple(
            TraitOption(f"O0{k}", f"Red {k + 1}", tuple(range(k * 8, (k + 1) * 8)))
            for k in range(4)
        ),
    )
    g01_overlap = ControlGroup(
        group_id="G01",
        label="Group 2",
        kind="radio",
        options=(
            TraitOption("O00", "Default", tuple(list(range(0, 8)) + list(range(24, 32)))),
            TraitOption("O01", "Option 2", (8, 11, 12, 15, 16, 19, 20, 23)),
            TraitOption("O02", "Option 3", (9, 10, 13, 14, 17, 18, 21, 22)),
        ),
    )
    g02 = ControlGroup(
        group_id="G02",
        label="Group 3",
        kind="radio",
        options=tuple(
            TraitOption(f"O0{k}", f"Blue {k + 1}", tuple(range(k, 32, 4)))
            for k in range(4)
        ),
    )
    g03 = ControlGroup(
        group_id="G03",
        label="Toggle 4",
        kind="toggle",
        options=(
            TraitOption("O00", "Default", tuple(i for i in range(32) if (i % 8) >= 4)),
            TraitOption("O01", "Alt", tuple(i for i in range(32) if (i % 8) < 4)),
        ),
    )

    dep_ids = find_dependent_group_ids(32, (g00, g01_overlap, g02, g03))
    assert dep_ids == frozenset({"G01"})


def test_prewarm_scene_reports_progress_and_supports_cancellation(
    combinatorial_dataset: Path, outputs_root: Path
) -> None:
    arc_path = outputs_root / "comp_prewarm.packng"
    pack_inputs(
        [combinatorial_dataset],
        arc_path,
        PackConfig(compression_level=3, min_shared_savings=64),
    )

    events: list[tuple[int, int, str]] = []
    with PackngArchive(arc_path) as arc:
        comp = ArchiveCompositor(arc)
        completed = comp.prewarm_scene(
            0,
            swatch_size=48,
            progress_cb=lambda d, t, m: (events.append((d, t, m)) or True),
        )
        assert completed is True
        assert len(events) >= 3
        assert events[-1][0] == events[-1][1]

        # Verify cancellation halts early
        comp_cancel = ArchiveCompositor(arc)
        cancelled = comp_cancel.prewarm_scene(
            0, swatch_size=48, progress_cb=lambda d, _t, _m: d < 1
        )
        assert cancelled is False


def test_compute_option_region_mask_subtract_occluded_toggles_higher_z_pixels(
    outputs_root: Path,
) -> None:
    # 7 images so plain background stays modal base (4/7), while:
    # - Trait A ([4, 5]) shares x=10..30, y=10..50 (800 px) and has v4-only pixels
    #   at x=30..50 (800 px) occluded by higher-Z Trait B ([5, 6]) at x=30..70.
    # - Z-order occlusion absorption absorbs v4's x=30..50 into Trait A (1600 px total),
    #   so subtract_occluded=True recovers the 800 visible shared pixels while
    #   subtract_occluded=False returns all 1600 stored pixels.
    src_dir = outputs_root / "comp_occluded_src"
    src_dir.mkdir(parents=True, exist_ok=True)
    h, w = 80, 90
    base = np.full((h, w, 3), 220, dtype=np.uint8)

    v0 = base.copy()
    v1 = base.copy()
    v1[60:75, 5:35] = (40, 140, 200)
    v2 = base.copy()
    v2[60:75, 45:80] = (180, 120, 40)
    v3 = v1.copy()
    v3[60:75, 45:80] = (180, 120, 40)

    v4 = base.copy()
    v4[10:50, 10:50] = (30, 40, 200)  # Trait A full (left shared + right absorbed)
    v5 = base.copy()
    v5[10:50, 10:30] = (30, 40, 200)  # Trait A left half
    v5[10:50, 30:70] = (200, 50, 30)  # Higher-Z Trait B overwrites x=30..50
    v6 = base.copy()
    v6[10:50, 30:70] = (200, 50, 30)  # Trait B alone

    from PIL import Image

    for idx, arr in enumerate((v0, v1, v2, v3, v4, v5, v6)):
        Image.fromarray(arr, mode="RGB").save(src_dir / f"v{idx}.png")

    arc_path = outputs_root / "comp_occluded.packng"
    pack_inputs(
        [src_dir],
        arc_path,
        PackConfig(compression_level=3, min_shared_savings=16),
    )

    with PackngArchive(arc_path) as arc:
        comp = ArchiveCompositor(arc)
        scene = comp.get_scene(0)
        tested = False
        for ctrl in scene.controls:
            for opt in ctrl.options:
                if set(opt.support_variants) != {4, 5}:
                    continue
                raw_mask = comp.compute_option_region_mask(
                    0, ctrl.group_id, opt.option_id, subtract_occluded=False
                )
                clean_mask = comp.compute_option_region_mask(
                    0, ctrl.group_id, opt.option_id, subtract_occluded=True
                )
                assert int(raw_mask.sum()) == 1600
                assert int(clean_mask.sum()) == 800
                assert bool(np.all(raw_mask[clean_mask]))
                ov_clean = comp.render_option_highlight(
                    0,
                    ctrl.group_id,
                    opt.option_id,
                    HighlightStyle(mode="overlay", subtract_occluded=True),
                )
                ov_raw = comp.render_option_highlight(
                    0,
                    ctrl.group_id,
                    opt.option_id,
                    HighlightStyle(mode="overlay", subtract_occluded=False),
                )
                assert int((ov_clean[:, :, 3] > 0).sum()) == 800
                assert int((ov_raw[:, :, 3] > 0).sum()) == 1600
                tested = True
        assert tested is True


def test_compositor_sparse_layer_cache_and_multi_variant_composite_lru(
    combinatorial_dataset: Path, outputs_root: Path
) -> None:
    arc_path = outputs_root / "comp_sparse_lru_png.packng"
    pack_inputs(
        [combinatorial_dataset],
        arc_path,
        PackConfig(codec="png", compression_level=3, min_shared_savings=64),
    )

    with PackngArchive(arc_path) as arc:
        comp = ArchiveCompositor(arc, cache_budget_mb=64, composite_cache_mb=32)
        scene = comp.get_scene(0)
        # Render first 3 variants and verify bit-exact SHA-256 + multi-variant LRU hits
        for vi in range(3):
            res = comp.render_variant(0, vi)
            exp = convert_canvas_to_export_mode(
                res.rgba_pixels, scene.variants[vi].export_mode
            )
            assert compute_pixel_sha256(exp) == scene.variants[vi].pixel_sha256

        assert len(comp._composite_cache) == 3
        # Re-rendering V0 must return the exact cached RGBA array object (0-work hit)
        v0_first = comp.render_variant(0, 0).rgba_pixels
        v0_second = comp.render_variant(0, 0).rgba_pixels
        assert v0_first is v0_second

        # Verify decode_cached_layer still returns exact (pixels, mask) even for sparse layers
        for lyr in scene.layers:
            pix, msk = comp.decode_cached_layer(lyr)
            assert pix.shape[:2] == (lyr.bbox.height, lyr.bbox.width)
            if lyr.mode != "opaque":
                assert msk is not None and msk.shape == (lyr.bbox.height, lyr.bbox.width)


def test_cropped_highlight_matches_full_canvas_and_label_rename_preserves_caches(
    combinatorial_dataset: Path, outputs_root: Path
) -> None:
    arc_path = outputs_root / "comp_cropped_hl_cache.packng"
    pack_inputs(
        [combinatorial_dataset],
        arc_path,
        PackConfig(compression_level=3, min_shared_savings=64),
    )

    with PackngArchive(arc_path) as arc:
        comp = ArchiveCompositor(arc)
        scene = comp.get_scene(0)
        ctrl = scene.controls[0]
        opt = ctrl.options[-1]

        # Cropped highlight pasted at (ox, oy) must be 100% bit-identical to full canvas
        for mode in ("border", "overlay", "both"):
            style = HighlightStyle(mode=mode, border_stroke=5)
            full_hl = comp.render_option_highlight(0, ctrl.group_id, opt.option_id, style)
            cropped = comp.render_option_highlight_cropped(
                0, ctrl.group_id, opt.option_id, style
            )
            assert cropped is not None
            sub_rgba, ox, oy = cropped
            rebuilt = np.zeros_like(full_hl)
            sh, sw, _ = sub_rgba.shape
            rebuilt[oy : oy + sh, ox : ox + sw] = sub_rgba
            assert np.array_equal(rebuilt, full_hl)

        # Populate swatch and region mask caches
        sw_before = comp.generate_option_swatch(0, ctrl.group_id, opt.option_id, max_size=48)
        assert (0, ctrl.group_id, opt.option_id, 48) in comp._swatch_cache
        assert (0, ctrl.group_id, opt.option_id, True) in comp._region_mask_cache

        # Renaming a label without changing support_variants must preserve caches
        renamed_opt = replace(opt, label="Custom Outfit Name")
        renamed_ctrl = replace(
            ctrl,
            label="Outfits",
            options=(*ctrl.options[:-1], renamed_opt),
        )
        comp.update_scene_labels(0, (renamed_ctrl, *scene.controls[1:]))
        assert (0, ctrl.group_id, opt.option_id, 48) in comp._swatch_cache
        assert (0, ctrl.group_id, opt.option_id, True) in comp._region_mask_cache
        assert comp._swatch_cache[(0, ctrl.group_id, opt.option_id, 48)] is sw_before

        # Swapping support_variants (like toggle Invert) must invalidate affected option caches
        swapped_opt0 = replace(ctrl.options[0], support_variants=opt.support_variants)
        swapped_opt_last = replace(
            opt, support_variants=ctrl.options[0].support_variants
        )
        swapped_ctrl = replace(
            ctrl,
            options=(swapped_opt0, *ctrl.options[1:-1], swapped_opt_last),
        )
        comp.update_scene_labels(0, (swapped_ctrl, *scene.controls[1:]))
        assert (0, ctrl.group_id, opt.option_id, 48) not in comp._swatch_cache
        assert (0, ctrl.group_id, opt.option_id, True) not in comp._region_mask_cache


def test_compositor_prefetch_scene_concurrent_and_cancellable(
    outputs_root: Path,
) -> None:
    """prefetch_scene warms neighbor scenes safely across threads and honors stop_event."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from PIL import Image

    src_dir = outputs_root / "ds_prefetch_multiscene"
    src_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(777)
    for sc in range(3):
        w = 80 + sc * 16
        h = 64 + sc * 12
        base = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        Image.fromarray(base, mode="RGB").save(src_dir / f"scene_{sc:02d}_a.png")
        alt = base.copy()
        alt[8:24, 8:24] = (240, 40, 80)
        Image.fromarray(alt, mode="RGB").save(src_dir / f"scene_{sc:02d}_b.png")

    for codec, level in (("zstd-filtered", 3), ("jxl-lossless", 5)):
        arc_path = outputs_root / f"comp_prefetch_{codec}.packng"
        pack_inputs(
            [src_dir],
            arc_path,
            PackConfig(codec=codec, compression_level=level, verify_after_pack=True),
        )

        with PackngArchive(arc_path) as arc:
            comp = ArchiveCompositor(arc, composite_cache_mb=64)
            assert comp.scene_count() == 3

            # Cancelled stop_event aborts before populating cache
            cancelled = threading.Event()
            cancelled.set()
            assert comp.prefetch_scene(1, stop_event=cancelled) is False
            assert comp.is_scene_cached(1) is False

            # Concurrent foreground render + background prefetch across all scenes
            with ThreadPoolExecutor(max_workers=3) as pool:
                f_bg1 = pool.submit(comp.prefetch_scene, 1)
                f_bg2 = pool.submit(comp.prefetch_scene, 2)
                fg0 = comp.render_variant(0, 0)
                assert f_bg1.result() is True
                assert f_bg2.result() is True

            assert fg0.rgba_pixels.shape[:2] == (
                comp.get_scene(0).canvas.height,
                comp.get_scene(0).canvas.width,
            )
            assert comp.is_scene_cached(1) is True
            assert comp.is_scene_cached(2) is True

            # Subsequent render_variant hits the pre-warmed composite cache directly
            cached_arr = comp.render_variant(1, 0).rgba_pixels
            assert cached_arr is comp.render_variant(1, 0).rgba_pixels
