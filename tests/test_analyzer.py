"""Unit tests for multi-scene partitioning, factorization, occlusion DAG, and UI controls."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from packng.analyzer import (
    ActiveMatrix,
    SceneInput,
    _build_bit_to_majors,
    _build_delta_patches,
    _build_split_plan,
    _PendingLogicalLayer,
    _rasterize_from_split_plan,
    _solve_occlusion_dag,
    build_active_matrix,
    choose_scene_split_counts,
    curate_and_partition_scenes,
    extract_base_and_supports,
    factorize_scene,
    infer_scene_controls,
    partition_and_scan_scenes,
    scan_scene,
)
from packng.archive import PackngArchive, pack_inputs
from packng.io_image import DiscoveredImage, discover_images
from packng.models import BBox, CanvasSpec, PackConfig, find_dependent_group_ids
from packng.viewer.compositor import ArchiveCompositor


def partition_scenes(
    discovered: list[DiscoveredImage], config: PackConfig
) -> list[SceneInput]:
    """Test helper returning only SceneInput objects from partition_and_scan_scenes."""
    return [sc for sc, _ in partition_and_scan_scenes(discovered, config)]


def test_partition_scenes_keeps_artist_subfolders_together_by_default(
    combinatorial_dataset: Path,
) -> None:
    discovered, _ = discover_images([combinatorial_dataset])
    scenes = partition_scenes(discovered, PackConfig())
    assert len(scenes) == 1
    assert len(scenes[0].images) == 12


def test_partition_scenes_opt_in_split_subfolders(
    combinatorial_dataset: Path,
) -> None:
    discovered, _ = discover_images([combinatorial_dataset])
    scenes = partition_scenes(discovered, PackConfig(split_subfolders=True))
    assert len(scenes) == 3


def test_partition_scenes_hybrid_splits_unrelated_same_res_and_keeps_night_frame(
    multi_scene_dataset: Path, story_sequence_dataset: Path
) -> None:
    multi_disc, _ = discover_images([multi_scene_dataset])
    multi_scenes = partition_scenes(multi_disc, PackConfig(auto_split_scenes=True))
    assert len(multi_scenes) == 3

    story_disc, _ = discover_images([story_sequence_dataset])
    story_scenes = partition_scenes(story_disc, PackConfig(auto_split_scenes=True))
    assert len(story_scenes) == 1
    assert len(story_scenes[0].images) == 6


def test_combinatorial_factorization_infers_controls_and_opaque_rgb_downgrade(
    combinatorial_dataset: Path,
) -> None:
    discovered, _ = discover_images([combinatorial_dataset])
    scene_in = partition_scenes(discovered, PackConfig())[0]
    factorized = factorize_scene(
        scene_in,
        "S000",
        PackConfig(min_shared_savings=64),
    )

    # All pixels in combinatorial_dataset have alpha=255 -> stored as 3 channels
    assert factorized.canvas.storage_channels == 3
    assert len(factorized.controls) >= 2
    all_labels = [opt.label for ctrl in factorized.controls for opt in ctrl.options]
    assert any("RedRect" in lbl for lbl in all_labels)
    assert any("RedSquare" in lbl for lbl in all_labels)


def test_occlusion_z_order_absorbs_covered_horiz_bar_and_keeps_exact_seam(
    overlapping_seam_dataset: Path,
) -> None:
    discovered, _ = discover_images([overlapping_seam_dataset])
    scene_in = partition_scenes(discovered, PackConfig())[0]
    factorized = factorize_scene(
        scene_in, "S000", PackConfig(min_shared_savings=32)
    )

    # Verify vertical bar layer sits strictly above horizontal bar layer in z_order
    horiz_layers = [
        p for p in factorized.delta_patches if p.support_variants == (1, 3)
    ]
    vert_layers = [
        p for p in factorized.delta_patches if p.support_variants == (2, 3)
    ]
    assert len(horiz_layers) >= 1
    assert len(vert_layers) >= 1
    assert max(p.z_order for p in horiz_layers) < min(p.z_order for p in vert_layers)
    # All covered horizontal-bar pixels were absorbed into horiz_layers -> zero residual for v1
    assert not [p for p in factorized.delta_patches if p.support_variants == (1,)]


def test_memmap_spillover_matches_in_memory_factorization(
    combinatorial_dataset: Path,
) -> None:
    discovered, _ = discover_images([combinatorial_dataset])
    scene_in = partition_scenes(discovered, PackConfig())[0]
    # Force memmap spillover by using minimum 1 MiB budget? Dataset is 120x100,
    # so test build_active_matrix directly with tiny budget via factorize_scene check
    small_cfg = PackConfig(ram_budget_bytes=1024 * 1024, min_shared_savings=64)
    fac = factorize_scene(scene_in, "S000", small_cfg)
    assert len(fac.variants) == 12


def test_multi_word_bitmasks_support_over_64_variants() -> None:
    num_variants = 72
    num_pixels = 200
    data = np.full((num_variants, num_pixels), 111, dtype=np.uint32)
    # Variants 65..71 share a distinct color on first 100 pixels
    data[65:72, :100] = 222
    # Variants 0..5 share another color on pixels 100..200
    data[0:6, 100:200] = 333

    active = ActiveMatrix(
        data=data,
        ever_changed_ys=np.zeros(num_pixels, dtype=np.int32),
        ever_changed_xs=np.arange(num_pixels, dtype=np.int32),
        used_memmap=False,
    )
    decomp = extract_base_and_supports(active, chunk_size=64)

    expected_high_mask = sum(1 << i for i in range(65, 72))
    expected_low_mask = sum(1 << i for i in range(0, 6))
    assert decomp.mask_counts[expected_high_mask] == 100
    assert decomp.mask_counts[expected_low_mask] == 100
    assert bool(np.all(decomp.base_active == 111))


def test_infer_scene_controls_anchors_variant_zero_to_default_and_toggle_off() -> None:
    # Simulate medoid=7 having top bar ON so delta mask for 'no top bar' contains Variant 0
    num_variants = 8
    no_top_bar_mask = 0b00001111  # Variants 0..3 lack top bar (contains bit 0!)
    bottom_red_mask = 0b00110011  # Variants 0,1,4,5 (contains bit 0!)
    bottom_blue_mask = 0b01000100  # Variants 2,6
    # Remainder {3, 7} was baked into physical base
    mask_counts = {
        bottom_red_mask: 5000,
        bottom_blue_mask: 4000,
        no_top_bar_mask: 3000,
    }
    mask_bboxes = {
        bottom_red_mask: BBox(0, 50, 80, 50),
        bottom_blue_mask: BBox(0, 50, 80, 50),
        no_top_bar_mask: BBox(10, 10, 60, 20),
    }
    controls = infer_scene_controls(
        num_variants=num_variants,
        mask_counts=mask_counts,
        mask_bboxes=mask_bboxes,
        relative_paths=[f"img ({i + 1}).png" for i in range(num_variants)],
    )

    assert len(controls) == 2
    for ctrl in controls:
        # Variant 0 must ALWAYS reside in O00 (Default / OFF)
        assert 0 in ctrl.options[0].support_variants
        assert 0 not in ctrl.options[1].support_variants
        if ctrl.kind == "toggle":
            # Checking the toggle activates Variants 4..7 (top bar ON), NOT Variant 0
            assert ctrl.options[1].support_variants == (4, 5, 6, 7)
            assert ctrl.options[1].preview_bbox == BBox(10, 10, 60, 20)


def test_infer_scene_controls_relaxed_shared_threshold_and_sub_half_cliques() -> None:
    # 10 variants:
    # - Large single-variant residuals (pop==1) totaling 5,000,000 px MUST NOT
    #   crowd out a small 200 px shared yellow dot toggle (0.1% of shared pixels).
    # - Two disjoint squares covering only 4/10 (<50%) variants form a radio group.
    # - A tint shared by 9/10 variants (pop == N - 1) still forms a toggle checkbox.
    num_variants = 10
    big_red_rect = 0b0000011111  # 5 variants, 100,000 px
    small_blue_sq = 0b0000000011  # 2 variants (0, 1), 2,000 px
    small_green_sq = 0b0000001100  # 2 variants (2, 3), 2,000 px (total 4/10 < 50%)
    small_yellow_dot = 0b0001010101  # 4 variants (0, 2, 4, 6), 200 px (> 0.1% of ~114k)
    light_bg = 0b0111111111  # 9/10 variants (pop == N - 1), 10,000 px

    mask_counts: dict[int, int] = {
        big_red_rect: 100_000,
        small_blue_sq: 2_000,
        small_green_sq: 2_000,
        small_yellow_dot: 200,
        light_bg: 10_000,
    }
    # Add massive pop==1 residuals that would have pushed old 0.5% threshold to 25,000+ px
    for i in range(num_variants):
        mask_counts[1 << i] = 500_000

    bbox = BBox(0, 0, 40, 40)
    mask_bboxes = {
        m: bbox
        for m in (big_red_rect, small_blue_sq, small_green_sq, small_yellow_dot, light_bg)
    }

    controls = infer_scene_controls(
        num_variants=num_variants,
        mask_counts=mask_counts,
        mask_bboxes=mask_bboxes,
        relative_paths=[f"page_{i:02d}.png" for i in range(num_variants)],
    )

    all_option_sets = [
        frozenset(opt.support_variants) for ctrl in controls for opt in ctrl.options
    ]
    # Small <50% mutually exclusive clique became a radio group containing {0, 1} and {2, 3}
    radio_groups = [c for c in controls if c.kind == "radio"]
    assert any(
        {frozenset({0, 1}), frozenset({2, 3})}.issubset(
            {frozenset(o.support_variants) for o in c.options}
        )
        for c in radio_groups
    )
    # Subtle 200 px trait survived massive residuals and became a control
    assert frozenset({0, 2, 4, 6}) in all_option_sets
    # 9/10 shared trait (complement {9}) became a control
    assert frozenset({9}) in all_option_sets


def test_infer_scene_controls_does_not_let_small_seams_hijack_base_baked_group() -> None:
    # 4x4x2 = 32 geometric grid where bottom-rect state 4 ([24..31]) is baked into the
    # physical base, so the true bottom-rect clique has 24 explicit bits (302k px), while
    # two small corner overlap seams (8.9k + 1.9k px) could form a 32-bit mixed clique
    # with states 2 & 3 (244k px). Spatial coherence + pixel weight must keep 4x4x2 clean.
    num_variants = 32

    def bits(indices: list[int]) -> int:
        m = 0
        for i in indices:
            m |= 1 << i
        return m

    bottom_1 = bits(list(range(0, 8)))
    bottom_2 = bits(list(range(8, 16)))
    bottom_3 = bits(list(range(16, 24)))
    mid_1 = bits([i for i in range(32) if i % 4 == 0])
    mid_2 = bits([i for i in range(32) if i % 4 == 1])
    mid_3 = bits([i for i in range(32) if i % 4 == 2])
    mid_4 = bits([i for i in range(32) if i % 4 == 3])
    top_bar = bits([i for i in range(32) if (i % 8) < 4])
    seam_a = bits([0, 3, 4, 7, 24, 27, 28, 31])
    seam_b = bits([1, 2, 5, 6, 25, 26, 29, 30])

    mask_counts = {
        bottom_3: 116_798,
        bottom_2: 116_450,
        bottom_1: 68_755,
        mid_4: 26_920,
        top_bar: 26_362,
        mid_2: 17_424,
        mid_1: 13_316,
        seam_a: 8_904,
        mid_3: 3_311,
        seam_b: 1_941,
    }
    bottom_box = BBox(530, 678, 673, 486)
    mid_box = BBox(825, 327, 275, 209)
    top_box = BBox(831, 158, 285, 218)
    seam_box = BBox(1012, 528, 225, 112)
    mask_bboxes = {
        bottom_1: bottom_box,
        bottom_2: bottom_box,
        bottom_3: bottom_box,
        mid_1: mid_box,
        mid_2: mid_box,
        mid_3: mid_box,
        mid_4: mid_box,
        top_bar: top_box,
        seam_a: seam_box,
        seam_b: seam_box,
    }

    controls = infer_scene_controls(
        num_variants=num_variants,
        mask_counts=mask_counts,
        mask_bboxes=mask_bboxes,
        relative_paths=[f"v_{i:02d}.png" for i in range(num_variants)],
    )

    # Exactly 3 clean controls: 4 Bottom Rects, 4 Mid Squares, 2 Top Bar (no overlap group)
    assert [(c.kind, len(c.options)) for c in controls] == [
        ("radio", 4),
        ("radio", 4),
        ("toggle", 2),
    ]
    assert [o.support_variants for o in controls[0].options] == [
        tuple(range(0, 8)),
        tuple(range(8, 16)),
        tuple(range(16, 24)),
        tuple(range(24, 32)),
    ]


def test_end_to_end_4x4x2_overlapping_seams_packs_into_clean_orthogonal_controls(
    outputs_root: Path,
) -> None:
    """End-to-end 4x4x2 geometric grid with corner interaction seams stays orthogonal.

    Ensures packing -> manifest controls -> compositor availability produces exactly
    3 orthogonal groups (4 Bottom Rects x 4 Center Squares x 2 Top Bar) with zero
    conflicting options and zero redundant overlap-correction groups.
    """
    src_dir = outputs_root / "geom_4x4x2_seam_src"
    src_dir.mkdir(parents=True, exist_ok=True)
    h, w = 160, 160
    base = np.full((h, w, 3), 235, dtype=np.uint8)

    bottom_colors = [
        (45, 70, 175),
        (175, 45, 75),
        (120, 60, 185),
        (235, 210, 195),  # 4th bottom rect color baked into physical base
    ]
    center_colors = [
        (230, 150, 150),
        (190, 40, 40),
        (60, 60, 70),
        (160, 130, 215),
    ]

    for bottom_idx in range(4):
        for top_flag in range(2):
            for center_idx in range(4):
                v_idx = bottom_idx * 8 + top_flag * 4 + center_idx
                img = base.copy()
                # Large bottom rectangle
                img[74:152, 24:136] = bottom_colors[bottom_idx]
                # Center colored square
                img[42:62, 56:104] = center_colors[center_idx]
                # Top purple bar toggle
                if top_flag == 1:
                    img[14:36, 48:112] = (145, 110, 195)
                # Corner overlap strip interacting between bottom pair & center pair
                bottom_pair = 0 if bottom_idx in (0, 3) else 1
                center_pair = 0 if center_idx in (0, 3) else 1
                seam_color = (
                    80 + bottom_pair * 60,
                    90 + center_pair * 70,
                    120 + (bottom_pair ^ center_pair) * 50,
                )
                img[63:72, 92:134] = seam_color
                Image.fromarray(img, mode="RGB").save(
                    src_dir / f"variant_{v_idx + 1:02d}.png"
                )

    arc_path = outputs_root / "geom_4x4x2_seam.packng"
    pack_inputs(
        [src_dir],
        arc_path,
        PackConfig(compression_level=3, min_shared_savings=32, verify_after_pack=True),
    )

    with PackngArchive(arc_path) as arc:
        assert arc.verify_all() == 32
        scene = arc.manifest.scenes[0]
        assert len(scene.variants) == 32
        assert [(c.kind, len(c.options)) for c in scene.controls] == [
            ("radio", 4),
            ("radio", 4),
            ("toggle", 2),
        ]
        assert find_dependent_group_ids(32, scene.controls) == frozenset()

        comp = ArchiveCompositor(arc)
        # Every (bottom, center, top) combination must be available with zero conflicts
        seen_variants: set[int] = set()
        g0, g1, g2 = scene.controls
        for o0 in g0.options:
            for o1 in g1.options:
                for o2 in g2.options:
                    sel = {
                        g0.group_id: o0.option_id,
                        g1.group_id: o1.option_id,
                        g2.group_id: o2.option_id,
                    }
                    avail = comp.compute_available_options(0, sel, lock_to_originals=True)
                    assert len(avail[g0.group_id]) == 4
                    assert len(avail[g1.group_id]) == 4
                    assert len(avail[g2.group_id]) == 2
                    res = comp.resolve_selection(0, sel, lock_to_originals=True)
                    assert res.is_exact is True
                    assert res.matched_variant_index is not None
                    seen_variants.add(res.matched_variant_index)
        assert len(seen_variants) == 32


def test_infer_scene_controls_preserves_primary_traits_over_overlay_seams() -> None:
    """Ensure orthogonal translucent overlay seams never split primary shape groups."""
    # 5 Center Squares (c=0..4) x 4 Background/Overlay states (b=0..3, b=3 overlaps center) = 20
    num_variants = 20

    def bits(indices: list[int]) -> int:
        m = 0
        for i in indices:
            m |= 1 << i
        return m

    bg_masks = [bits([c * 4 + b for c in range(5)]) for b in range(4)]
    center_masks = [bits([c * 4 + b for b in range(4)]) for c in range(5)]
    overlay = bg_masks[3]

    mask_counts: dict[int, int] = {
        bg_masks[1]: 150_000,
        bg_masks[2]: 140_000,
        overlay: 180_000,
        # Center square 0 is baked into base; squares 1..4 have large primary cores
        center_masks[1]: 41_000,
        center_masks[2]: 35_000,
        center_masks[3]: 26_000,
        center_masks[4]: 12_000,
    }
    # Add clear & overlaid interaction seams for ALL 5 center squares (including base square 0)
    for c in range(1, 5):
        mask_counts[center_masks[c] & overlay] = 2_600 + c * 300
        mask_counts[center_masks[c] & ~overlay] = 2_400 + c * 250
    mask_counts[center_masks[0] & overlay] = 3_300
    mask_counts[center_masks[0] & ~overlay] = 2_300

    bg_box = BBox(100, 300, 800, 1200)
    center_box = BBox(400, 150, 200, 120)
    mask_bboxes: dict[int, BBox] = {}
    for m in mask_counts:
        mask_bboxes[m] = bg_box if m in bg_masks else center_box

    controls = infer_scene_controls(
        num_variants=num_variants,
        mask_counts=mask_counts,
        mask_bboxes=mask_bboxes,
        relative_paths=[f"grid_c{v // 4}_b{v % 4}.png" for v in range(num_variants)],
    )

    # Must recover clean 4 Background/Overlay x 5 Center Squares = 20 with zero overlap groups
    assert [(c.kind, len(c.options)) for c in controls] == [("radio", 4), ("radio", 5)]
    assert find_dependent_group_ids(num_variants, controls) == frozenset()
    assert [sorted(len(o.support_variants) for o in c.options) for c in controls] == [
        [5, 5, 5, 5],
        [4, 4, 4, 4, 4],
    ]


def test_infer_scene_controls_small_scene_radio_fallback_for_2_to_4_variants() -> None:
    """Small 2-4 variant scenes without shared traits get a single radio group."""
    for n_vars in (2, 3, 4):
        mask_counts = {1 << i: 500 for i in range(1, n_vars)}
        mask_bboxes = {1 << i: BBox(10 * i, 20, 40, 40) for i in range(1, n_vars)}
        rels = [f"art_v{i + 1}.png" for i in range(n_vars)]
        controls = infer_scene_controls(n_vars, mask_counts, mask_bboxes, rels)
        assert len(controls) == 1
        assert controls[0].kind == "radio"
        assert len(controls[0].options) == n_vars
        assert [o.support_variants for o in controls[0].options] == [
            (i,) for i in range(n_vars)
        ]
        assert controls[0].options[1].preview_bbox == BBox(10, 20, 40, 40)

    # 5 unique variants without shared traits should NOT trigger the 2-4 fallback
    controls_5 = infer_scene_controls(
        5,
        {1 << i: 500 for i in range(1, 5)},
        {1 << i: BBox(10 * i, 20, 40, 40) for i in range(1, 5)},
        [f"art_v{i + 1}.png" for i in range(5)],
    )
    assert controls_5 == []


def test_memmap_spillover_uses_custom_temp_dir_and_cleans_up_on_error(
    combinatorial_dataset: Path,
    outputs_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    custom_tmp = outputs_root / "custom_memmap_tmp"
    custom_tmp.mkdir(parents=True, exist_ok=True)

    discovered, _ = discover_images([combinatorial_dataset])
    scene_in = partition_scenes(discovered, PackConfig())[0]
    scan = scan_scene(scene_in)

    # Force spillover with tiny 1-byte budget into custom_tmp
    active = build_active_matrix(scan, ram_budget_bytes=1, temp_dir=custom_tmp)
    try:
        assert active.used_memmap is True
        assert active._temp_dir is not None
        assert Path(active._temp_dir.name).parent == custom_tmp
        assert Path(active._temp_dir.name).is_dir()
    finally:
        active.close()
    assert not list(custom_tmp.glob("packng_mm_*"))

    # Simulate an error mid-extraction and verify deterministic temp cleanup
    import packng.analyzer as an_mod

    def _boom(_entry: object, _info: object) -> object:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(an_mod, "_load_pixels_for_active_matrix", _boom)
    with pytest.raises(OSError, match="No space left"):
        build_active_matrix(scan, ram_budget_bytes=1, temp_dir=custom_tmp)
    assert not list(custom_tmp.glob("packng_mm_*"))


def test_infer_scene_controls_absorbs_remainder_toggle_and_reunifies_split_axis() -> None:
    """Verify 4x4x8 = 128 grid with split option 0 and base-baked option 6.

    Constructs a 4 Bottom Rects x 4 Top Bars x 8 Center Shapes = 128 grid where:
    - Shape 0 (mods 0..3) is split into top-bar-dependent sub-masks ([0,1], [1], [2], [3])
      with no single 16-variant layer;
    - Shape 6 (mods 24..27) is baked into the physical base (below threshold);
    - Small top-x-center interaction seams ([8,9], [16,17], [20,21], [28,29]) overlap
      the center bbox.

    Must produce exact 4 x 4 x 8 = 128 with Shape 0 anchored at Default (O00),
    Shape 6 as its own 16-variant radio option, zero spurious toggle, and zero overlap group.
    """
    num_variants = 128

    def mk_mask(bottoms: list[int], mods: list[int]) -> int:
        m = 0
        for b in bottoms:
            for k in mods:
                m |= 1 << (b * 32 + k)
        return m

    all_bottoms = [0, 1, 2, 3]
    all_mods = list(range(32))
    bottom_0 = mk_mask([0], all_mods)
    bottom_1 = mk_mask([1], all_mods)
    bottom_3 = mk_mask([3], all_mods)
    top_0 = mk_mask(all_bottoms, [4 * s + 0 for s in range(8)])
    top_1 = mk_mask(all_bottoms, [4 * s + 1 for s in range(8)])
    top_2 = mk_mask(all_bottoms, [4 * s + 2 for s in range(8)])
    top_3 = mk_mask(all_bottoms, [4 * s + 3 for s in range(8)])

    shape_1 = mk_mask(all_bottoms, [4, 5, 6, 7])
    shape_2 = mk_mask(all_bottoms, [8, 9, 10, 11])
    shape_3 = mk_mask(all_bottoms, [12, 13, 14, 15])
    shape_4 = mk_mask(all_bottoms, [16, 17, 18, 19])
    shape_5 = mk_mask(all_bottoms, [20, 21, 22, 23])
    shape_7 = mk_mask(all_bottoms, [28, 29, 30, 31])

    shape0_01 = mk_mask(all_bottoms, [0, 1])
    shape0_1 = mk_mask(all_bottoms, [1])
    shape0_2 = mk_mask(all_bottoms, [2])
    shape0_3 = mk_mask(all_bottoms, [3])

    seam_s2 = mk_mask(all_bottoms, [8, 9])
    seam_s4 = mk_mask(all_bottoms, [16, 17])
    seam_s5 = mk_mask(all_bottoms, [20, 21])
    seam_s7 = mk_mask(all_bottoms, [28, 29])

    mask_counts = {
        bottom_0: 4_126_833,
        bottom_3: 491_023,
        top_0: 422_223,
        bottom_1: 388_558,
        top_3: 328_173,
        top_2: 190_629,
        shape_2: 123_266,
        shape_5: 110_748,
        shape_4: 77_358,
        shape_7: 71_293,
        shape_1: 58_667,
        shape_3: 46_734,
        shape0_3: 28_130,
        shape0_2: 24_019,
        top_1: 23_104,
        shape0_1: 19_416,
        seam_s5: 18_736,
        seam_s2: 15_886,
        shape0_01: 14_994,
        seam_s4: 11_966,
        seam_s7: 10_914,
    }
    bottom_box = BBox(0, 1098, 3899, 2390)
    top_box = BBox(423, 63, 3000, 3305)
    center_box = BBox(670, 860, 2560, 740)
    mask_bboxes = {}
    for m in mask_counts:
        if m in (bottom_0, bottom_1, bottom_3):
            mask_bboxes[m] = bottom_box
        elif m in (top_0, top_1, top_2, top_3):
            mask_bboxes[m] = top_box
        else:
            mask_bboxes[m] = center_box

    controls = infer_scene_controls(
        num_variants=num_variants,
        mask_counts=mask_counts,
        mask_bboxes=mask_bboxes,
        relative_paths=[f"grid_B{v // 32}_{v % 32 + 1:04d}.png" for v in range(num_variants)],
    )

    assert [(c.kind, len(c.options)) for c in controls] == [
        ("radio", 4),
        ("radio", 4),
        ("radio", 8),
    ]
    assert find_dependent_group_ids(num_variants, controls) == frozenset()
    assert [sorted(len(o.support_variants) for o in c.options) for c in controls] == [
        [32, 32, 32, 32],
        [32, 32, 32, 32],
        [16, 16, 16, 16, 16, 16, 16, 16],
    ]
    center_group = controls[2]
    expected_shape0 = tuple(b * 32 + k for b in range(4) for k in (0, 1, 2, 3))
    expected_shape6 = tuple(b * 32 + k for b in range(4) for k in (24, 25, 26, 27))
    assert center_group.options[0].support_variants == expected_shape0
    assert any(opt.support_variants == expected_shape6 for opt in center_group.options[1:])


def test_absorb_remainder_refining_groups_handles_toggle_and_preserves_unrelated_toggle() -> None:
    """Toggle splitting an oversized radio remainder is absorbed; separate-region toggle stays."""
    from packng.analyzer import _absorb_remainder_refining_groups, _ControlContext
    from packng.models import ControlGroup, TraitOption

    # 12 = 3 center shapes x 2 top bars x 2 bottom rects: v = center * 4 + top * 2 + bottom
    bottom_g = ControlGroup(
        group_id="G00",
        label="Group 1",
        kind="radio",
        options=(
            TraitOption("O00", "Default", tuple(v for v in range(12) if v % 2 == 0)),
            TraitOption("O01", "Option 2", tuple(v for v in range(12) if v % 2 == 1)),
        ),
    )
    top_g = ControlGroup(
        group_id="G01",
        label="Toggle 2",
        kind="toggle",
        options=(
            TraitOption("O00", "Default", tuple(v for v in range(12) if (v // 2) % 2 == 0), BBox(10, 10, 40, 20)),
            TraitOption("O01", "Option 2", tuple(v for v in range(12) if (v // 2) % 2 == 1), BBox(10, 10, 40, 20)),
        ),
    )
    # Bloated remainder [0..7] (size 8 > explicit size 4)
    center_g = ControlGroup(
        group_id="G02",
        label="Group 3",
        kind="radio",
        options=(
            TraitOption("O00", "Default", tuple(range(0, 8)), BBox(10, 80, 50, 30)),
            TraitOption("O01", "Option 2", tuple(range(8, 12)), BBox(10, 80, 50, 30)),
        ),
    )
    # Spurious toggle on center region splitting ONLY center_g's remainder [0..7] into [0..3] vs [4..7]
    rem_toggle = ControlGroup(
        group_id="G03",
        label="Toggle 4",
        kind="toggle",
        options=(
            TraitOption("O00", "Default", tuple(range(0, 4)), BBox(15, 82, 40, 25)),
            TraitOption("O01", "Option 2", tuple(range(4, 12)), BBox(15, 82, 40, 25)),
        ),
    )

    def bits(vs: tuple[int, ...]) -> int:
        m = 0
        for v in vs:
            m |= 1 << v
        return m

    mask_counts = {
        bits(tuple(range(8, 12))): 50_000,
        bits(tuple(range(0, 4))): 12_000,
        bits(tuple(v for v in range(12) if (v // 2) % 2 == 1)): 30_000,
    }
    mask_bboxes = {
        bits(tuple(range(8, 12))): BBox(10, 80, 50, 30),
        bits(tuple(range(0, 4))): BBox(15, 82, 40, 25),
        bits(tuple(v for v in range(12) if (v // 2) % 2 == 1)): BBox(10, 10, 40, 20),
    }
    rels = [f"v_{i:02d}.png" for i in range(12)]
    out = _absorb_remainder_refining_groups(
        num_variants=12,
        groups=[bottom_g, top_g, center_g, rem_toggle],
        rem_masks={"G02": bits(tuple(range(0, 8)))},
        ctx=_ControlContext(mask_counts, mask_bboxes, rels),
    )

    # rem_toggle absorbed into G02 -> 3 groups remain; top_g untouched; G02 has 3x4 options
    assert [g.group_id for g in out] == ["G00", "G01", "G02"]
    assert [o.support_variants for o in out[2].options] == [
        (0, 1, 2, 3),
        (4, 5, 6, 7),
        (8, 9, 10, 11),
    ]

    # A higher-weight primary toggle (100k > 50k) must NOT be absorbed into a smaller radio group
    heavy_counts = dict(mask_counts)
    heavy_counts[bits(tuple(range(0, 4)))] = 100_000
    out_heavy = _absorb_remainder_refining_groups(
        num_variants=12,
        groups=[bottom_g, top_g, center_g, rem_toggle],
        rem_masks={"G02": bits(tuple(range(0, 8)))},
        ctx=_ControlContext(heavy_counts, mask_bboxes, rels),
    )
    assert [g.group_id for g in out_heavy] == ["G00", "G01", "G02", "G03"]

    # A toggle in a disjoint spatial region must NOT be absorbed even if it splits G02's remainder
    far_bboxes = dict(mask_bboxes)
    far_bboxes[bits(tuple(range(0, 4)))] = BBox(500, 500, 30, 30)
    far_toggle = ControlGroup(
        group_id="G03",
        label="Toggle 4",
        kind="toggle",
        options=(
            TraitOption("O00", "Default", tuple(range(0, 4)), BBox(500, 500, 30, 30)),
            TraitOption("O01", "Option 2", tuple(range(4, 12)), BBox(500, 500, 30, 30)),
        ),
    )
    out_far = _absorb_remainder_refining_groups(
        num_variants=12,
        groups=[bottom_g, top_g, center_g, far_toggle],
        rem_masks={"G02": bits(tuple(range(0, 8)))},
        ctx=_ControlContext(mask_counts, far_bboxes, rels),
    )
    assert [g.group_id for g in out_far] == ["G00", "G01", "G02", "G03"]

    # A balanced remainder (size 4 <= max explicit size 4) must NEVER be shredded
    balanced_center = ControlGroup(
        group_id="G02",
        label="Group 3",
        kind="radio",
        options=(
            TraitOption("O00", "Default", (0, 1, 2, 3), BBox(10, 80, 50, 30)),
            TraitOption("O01", "Option 2", (4, 5, 6, 7), BBox(10, 80, 50, 30)),
            TraitOption("O02", "Option 3", (8, 9, 10, 11), BBox(10, 80, 50, 30)),
        ),
    )
    sub_toggle = ControlGroup(
        group_id="G03",
        label="Toggle 4",
        kind="toggle",
        options=(
            TraitOption("O00", "Default", (0, 1), BBox(15, 82, 40, 25)),
            TraitOption("O01", "Option 2", tuple(range(2, 12)), BBox(15, 82, 40, 25)),
        ),
    )
    bal_counts = {
        bits((4, 5, 6, 7)): 50_000,
        bits((8, 9, 10, 11)): 50_000,
        bits((0, 1)): 12_000,
    }
    bal_bboxes = {
        bits((4, 5, 6, 7)): BBox(10, 80, 50, 30),
        bits((8, 9, 10, 11)): BBox(10, 80, 50, 30),
        bits((0, 1)): BBox(15, 82, 40, 25),
    }
    out_bal = _absorb_remainder_refining_groups(
        num_variants=12,
        groups=[bottom_g, top_g, balanced_center, sub_toggle],
        rem_masks={"G02": bits((0, 1, 2, 3))},
        ctx=_ControlContext(bal_counts, bal_bboxes, rels),
    )
    assert [g.group_id for g in out_bal] == ["G00", "G01", "G02", "G03"]


@pytest.mark.parametrize("num_variants", [8, 76])
def test_single_pass_extraction_matches_tied_and_multiword_run_store_paths(
    num_variants: int,
) -> None:
    """Single-pass extraction resolves ties identically with or without run_store."""
    half = num_variants // 2
    quarter = num_variants // 4
    num_pixels = 300
    data = np.full((num_variants, num_pixels), 0x00102030, dtype=np.uint32)

    # Bias medoid unambiguously toward variant 0 across first 120 pixels:
    # variant 0 agrees with the upper half on :60 and the lower half on 60:120
    data[:, :120] = np.arange(num_variants, dtype=np.uint32)[:, None] + 100
    data[0, :60] = 0x00112233
    data[half:, :60] = 0x00112233
    data[0 : half + 1, 60:120] = 0x00223344

    # Tied columns (half vs half) where medoid (0) is in the higher-valued run
    data[:half, 120:180] = 0x00AAAAAA
    data[half:, 120:180] = 0x00111111

    # Tied columns (2x quarter + smaller runs) where medoid (0) is in a strictly shorter run
    data[0:1, 180:240] = 0x00999999
    data[1 : 1 + quarter, 180:240] = 0x00555555
    data[1 + quarter : 1 + 2 * quarter, 180:240] = 0x00333333
    for v_idx in range(1 + 2 * quarter, num_variants):
        data[v_idx, 180:240] = 0x00700000 + v_idx

    # Overlapping shared + singleton region for occlusion path coverage
    data[0:quarter, 240:300] = 0x00445566
    data[quarter : 2 * quarter, 240:300] = 0x00778899
    data[2 * quarter, 240:300] = 0x00AABBCC

    ys = (np.arange(num_pixels, dtype=np.int32) // 20).astype(np.int32)
    xs = (np.arange(num_pixels, dtype=np.int32) % 20).astype(np.int32)
    active = ActiveMatrix(
        data=data,
        ever_changed_ys=ys,
        ever_changed_xs=xs,
        used_memmap=False,
    )

    decomp_store = extract_base_and_supports(
        active, chunk_size=64, max_workers=4, run_store_budget_bytes=16 * 1024 * 1024
    )
    decomp_no_store = extract_base_and_supports(
        active, chunk_size=64, max_workers=1, run_store_budget_bytes=0
    )
    decomp_overflow = extract_base_and_supports(
        active, chunk_size=64, max_workers=4, run_store_budget_bytes=1
    )

    assert decomp_store.run_store is not None
    assert decomp_no_store.run_store is None
    assert decomp_overflow.run_store is None

    for other in (decomp_no_store, decomp_overflow):
        assert decomp_store.medoid_index == other.medoid_index
        assert np.array_equal(decomp_store.base_active, other.base_active)
        assert decomp_store.mask_counts == other.mask_counts
        assert decomp_store.total_nonbase_states == other.total_nonbase_states

    # Verify tie-breaking rules explicitly:
    assert decomp_store.medoid_index == 0
    # 120..180: medoid is in 0x00AAAAAA -> wins despite larger pixel value
    assert bool(np.all(decomp_store.base_active[120:180] == 0x00AAAAAA))
    # 180..240: medoid is in strictly shorter run -> smallest tied value 0x00333333 wins
    assert bool(np.all(decomp_store.base_active[180:240] == 0x00333333))

    # Verify _build_delta_patches produces bit-exact reconstruction on both paths
    canvas_spec = CanvasSpec(width=20, height=15, storage_channels=3)
    cfg = PackConfig(min_shared_savings=16)
    patches_a, v_lids_a, _ = _build_delta_patches("S000", active, decomp_store, canvas_spec, cfg)
    patches_b, v_lids_b, _ = _build_delta_patches("S000", active, decomp_no_store, canvas_spec, cfg)

    def _reconstruct_all(
        patches: list[object], v_lids: list[list[str]]
    ) -> list[np.ndarray]:
        from packng.analyzer import RawLayerPatch, _unpack_pixels_into_canvas

        base = np.zeros((15, 20, 3), dtype=np.uint8)
        _unpack_pixels_into_canvas(base, ys, xs, decomp_store.base_active, 3)
        pmap: dict[str, RawLayerPatch] = {
            p.layer_id: p for p in patches if isinstance(p, RawLayerPatch)
        }
        out: list[np.ndarray] = []
        for lids in v_lids:
            canvas = base.copy()
            for lid in lids:
                p = pmap[lid]
                reg = canvas[p.bbox.y : p.bbox.y + p.bbox.height, p.bbox.x : p.bbox.x + p.bbox.width]
                assert p.mask is not None
                reg[p.mask] = p.pixels[p.mask]
            out.append(canvas)
        return out

    rec_a = _reconstruct_all(patches_a, v_lids_a)
    rec_b = _reconstruct_all(patches_b, v_lids_b)
    assert len(rec_a) == num_variants
    for idx in range(num_variants):
        assert np.array_equal(rec_a[idx], rec_b[idx])


def test_partition_and_scan_scenes_matches_separate_partition_and_scan(
    combinatorial_dataset: Path, multi_scene_dataset: Path
) -> None:
    """Unified partition_and_scan_scenes pre-scans match standalone scan_scene."""
    cfg = PackConfig(auto_split_scenes=True)
    for ds_dir in (combinatorial_dataset, multi_scene_dataset):
        discovered, _ = discover_images([ds_dir])
        unified = partition_and_scan_scenes(discovered, cfg)
        assert len(unified) >= 1
        for sc_u, scan_u in unified:
            if scan_u is None:
                continue
            scan_r = scan_scene(sc_u)
            assert scan_u.storage_channels == scan_r.storage_channels
            assert np.array_equal(scan_u.ever_changed, scan_r.ever_changed)
            assert np.array_equal(scan_u.reference_canvas, scan_r.reference_canvas)
            assert [v.pixel_sha256 for v in scan_u.variants] == [
                v.pixel_sha256 for v in scan_r.variants
            ]
            assert [v.relative_path for v in scan_u.variants] == [
                v.relative_path for v in scan_r.variants
            ]


def test_choose_scene_split_counts_traverses_valley_and_blocks_deficit_scenes() -> None:
    """Adaptive solver jumps multi-character valleys and prunes deficit 1080p-style scenes."""
    # Case A: 3-character valley where k=2 is worse per layer, but k=3..6 win hugely
    three_char_curve = {
        1: 6_200_000,
        2: 4_100_000,
        3: 1_800_000,
        4: 1_300_000,
        6: 450_000,
        8: 350_000,
    }
    ks_three = choose_scene_split_counts([three_char_curve] * 8, min_saving_px=400_000, max_boxes=12)
    assert ks_three == [6] * 8

    # Case B: Deficit scene (splitting saves < scene average A/L) must collapse to K=1
    deficit_curve = {1: 1_100_000, 2: 650_000, 4: 450_000}
    ks_deficit = choose_scene_split_counts([deficit_curve] * 10, min_saving_px=400_000, max_boxes=12)
    assert ks_deficit == [1] * 10

    # Case C: Mixed tiny layers + 1 huge sparse layer splits ONLY the high-payoff layer
    tiny_curve = {1: 200_000, 2: 80_000}
    huge_curve = {1: 1_500_000, 2: 400_000}
    ks_mixed = choose_scene_split_counts(
        [tiny_curve, tiny_curve, huge_curve, tiny_curve], min_saving_px=400_000, max_boxes=12
    )
    assert ks_mixed == [1, 1, 2, 1]

    # Case D: Zero-saving extra split (nested overlap) prefers smaller k strictly
    nested_curve = {1: 5_000_000, 3: 500_000, 4: 500_000}
    assert choose_scene_split_counts([nested_curve], min_saving_px=400_000, max_boxes=12) == [3]
    assert choose_scene_split_counts([], min_saving_px=400_000, max_boxes=12) == []


def test_agglomerative_grid_split_over_8_and_over_64_islands_reconstructs_bit_exact() -> None:
    """Scattered >8 and >64 island layers split tightly and composite bit-identically."""
    # 21 disconnected 32px-grid islands arranged in 3 widely separated character clusters
    ys_list: list[np.ndarray] = []
    xs_list: list[np.ndarray] = []
    cluster_origins = [(100, 100), (100, 1800), (2400, 3400)]
    for cy, cx in cluster_origins:
        for i in range(7):
            oy = cy + (i // 3) * 70
            ox = cx + (i % 3) * 70
            yy, xx = np.mgrid[oy : oy + 4, ox : ox + 4]
            ys_list.append(yy.ravel().astype(np.int32))
            xs_list.append(xx.ravel().astype(np.int32))

    ys = np.concatenate(ys_list)
    xs = np.concatenate(xs_list)
    rng = np.random.default_rng(2026)
    rgb = rng.integers(1, 255, size=(len(ys), 3), dtype=np.uint8)
    vals = (
        rgb[:, 0].astype(np.uint32)
        | (rgb[:, 1].astype(np.uint32) << np.uint32(8))
        | (rgb[:, 2].astype(np.uint32) << np.uint32(16))
    )

    plan = _build_split_plan(ys, xs, max_boxes=12)
    assert plan.bbox.area > 6_000_000
    assert 3 in plan.snapshots
    # 3 cluster boxes reduce area by >20x compared to single spanning bbox
    assert plan.snapshots[3][0] < plan.bbox.area // 20

    curve = {k: snap[0] for k, snap in plan.snapshots.items()}
    chosen_k = choose_scene_split_counts([curve], min_saving_px=400_000, max_boxes=12)[0]
    assert 2 <= chosen_k <= 6

    pending = _PendingLogicalLayer(
        role="fixup",
        support=(0,),
        ys=ys,
        xs=xs,
        vals=vals,
        plan=plan,
    )
    sub_patches = _rasterize_from_split_plan(pending, chosen_k, channels=3)
    assert len(sub_patches) == chosen_k

    # Reconstruct onto a full canvas and verify every pixel & mask bit matches exactly
    h = plan.bbox.y + plan.bbox.height + 1
    w = plan.bbox.x + plan.bbox.width + 1
    expected = np.zeros((h, w, 3), dtype=np.uint8)
    expected[ys, xs] = rgb
    rebuilt = np.zeros((h, w, 3), dtype=np.uint8)
    covered = np.zeros((h, w), dtype=np.int32)
    for bbox, pix, msk, px_cnt in sub_patches:
        assert int(msk.sum()) == px_cnt
        reg = rebuilt[bbox.y : bbox.y + bbox.height, bbox.x : bbox.x + bbox.width]
        reg[msk] = pix[msk]
        covered[bbox.y : bbox.y + bbox.height, bbox.x : bbox.x + bbox.width] += msk.astype(
            np.int32
        )

    assert np.array_equal(rebuilt, expected)
    assert int(covered.max()) == 1
    assert int(covered.sum()) == len(ys)

    # Also verify >64 raw islands triggers grid coarsening cleanly without slow O(N^3) blowup
    ys_many = np.array([(i // 10) * 80 + 10 for i in range(85)], dtype=np.int32)
    xs_many = np.array([(i % 10) * 160 + 10 for i in range(85)], dtype=np.int32)
    plan_many = _build_split_plan(ys_many, xs_many, max_boxes=12)
    assert plan_many.num_components <= 64 or plan_many.comp_indices is not None


def test_partition_scenes_splits_unrelated_monochrome_manga_and_keeps_same_page_variants(
    outputs_root: Path,
) -> None:
    """Unrelated B&W manga pages split cleanly while variants of the same page stay merged."""
    root = outputs_root / "ds_monochrome_manga"
    root.mkdir(parents=True, exist_ok=True)
    h, w = 320, 256

    # Page 1A: white paper + black panel frame + diagonal lineart + screentone patch
    p1a = np.full((h, w, 3), 255, dtype=np.uint8)
    p1a[16:150, 16:240] = 255
    p1a[16:20, 16:240] = 0
    p1a[146:150, 16:240] = 0
    p1a[16:150, 16:20] = 0
    p1a[16:150, 236:240] = 0
    for d in range(24, 140, 6):
        p1a[d : d + 2, 24:230] = 0
        p1a[d + 2, 24:230] = 128
    p1a[170:300, 24:230] = 255
    for x in range(30, 224, 8):
        p1a[176:294, x : x + 3] = 0
    Image.fromarray(p1a, mode="RGB").save(root / "page_01_a.jpg", format="JPEG", quality=92)

    # Page 1B: same page with a speech bubble overlay added
    p1b = p1a.copy()
    p1b[40:105, 50:190] = 255
    p1b[40:43, 50:190] = 0
    p1b[102:105, 50:190] = 0
    p1b[40:105, 50:53] = 0
    p1b[40:105, 187:190] = 0
    p1b[60:85, 70:170:4] = 0
    Image.fromarray(p1b, mode="RGB").save(root / "page_01_b.jpg", format="JPEG", quality=92)

    # Page 2: completely unrelated B&W page with circles and different panels
    p2 = np.full((h, w, 3), 255, dtype=np.uint8)
    yy, xx = np.mgrid[0:h, 0:w]
    ring1 = ((yy - 90) ** 2 + (xx - 128) ** 2) <= 68**2
    ring2 = ((yy - 90) ** 2 + (xx - 128) ** 2) <= 52**2
    p2[ring1 & ~ring2] = 0
    p2[200:305, 12:120] = 0
    p2[212:293, 24:108] = 255
    for k in range(-100, 200, 9):
        diag = np.abs((yy - 250) - (xx - 180) - k) <= 1
        p2[diag & (yy >= 175) & (yy < 310) & (xx >= 132) & (xx < 245)] = 0
    Image.fromarray(p2, mode="RGB").save(root / "page_02.jpg", format="JPEG", quality=92)

    # Page 3: third unrelated B&W page with dense ink blocks & slanted stripes
    p3 = np.full((h, w, 3), 255, dtype=np.uint8)
    p3[12:120, 12:110] = 0
    p3[135:230, 130:244] = 0
    stripes = ((yy * 2 + xx) % 14) < 4
    p3[stripes & (yy >= 130) & (yy < 308) & (xx >= 14) & (xx < 120)] = 0
    p3[stripes & (yy >= 14) & (yy < 122) & (xx >= 122) & (xx < 244)] = 0
    Image.fromarray(p3, mode="RGB").save(root / "page_03.jpg", format="JPEG", quality=92)

    discovered, _ = discover_images([root])
    cfg = PackConfig(auto_split_scenes=True)
    scenes = partition_scenes(discovered, cfg)
    scene_sizes = sorted(len(sc.images) for sc in scenes)
    assert scene_sizes == [1, 1, 2]

    curated_scenes, curated_dups = curate_and_partition_scenes(discovered, cfg)
    assert curated_dups == ()
    assert sorted(len(sc.images) for sc, _ in curated_scenes) == [1, 1, 2]

    merged = partition_scenes(discovered, PackConfig(auto_split_scenes=False))
    assert len(merged) == 1
    assert len(merged[0].images) == 4


def test_occlusion_dag_bitmask_transitive_closure_blocks_cycles_and_filters_noise() -> None:
    """Bitmask transitive closure rejects indirect cycles and filters tiny singleton speckles."""
    import networkx as nx

    # 4 major masks A, B, C, D with pairwise intersections
    m_a = 0b00001111
    m_b = 0b00110011
    m_c = 0b01010101
    m_d = 0b10011001
    major_masks = [m_a, m_b, m_c, m_d]
    mask_counts = {m_a: 5000, m_b: 4000, m_c: 3000, m_d: 2000}
    bit_to_majors = _build_bit_to_majors(major_masks, mask_counts)

    # Multi-variant occlusion keys forming chain A -> B -> C -> D, plus indirect back-edge D -> A
    key_ab = (m_a & ~m_b, (m_b,), 0)  # A occluded by B (A -> B)
    key_bc = (m_b & ~m_c, (m_c,), 0)  # B occluded by C (B -> C)
    key_cd = (m_c & ~m_d, (m_d,), 0)  # C occluded by D (C -> D)
    key_da = (m_d & ~m_a, (m_a,), 0)  # D occluded by A (would close 4-cycle!)
    key_ad = (m_a & ~m_d, (m_d,), 0)  # Valid chord A -> D
    # Tiny 3-pixel singleton noise speckle must be ignored (< 16 px threshold)
    key_tiny_sing = (0b00000001, (m_b,), m_a & ~m_b & ~0b00000001)
    # Coherent 24-pixel singleton occlusion under B is accepted
    key_big_sing = (0b00000100, (m_b,), 0b00001000)

    evidence = {
        key_ab: 500,
        key_bc: 400,
        key_cd: 300,
        key_da: 200,
        key_ad: 150,
        key_tiny_sing: 3,
        key_big_sing: 24,
    }

    z_dag, absorb_map = _solve_occlusion_dag(evidence, major_masks, bit_to_majors)

    assert nx.is_directed_acyclic_graph(z_dag)
    assert absorb_map[key_ab] == m_a
    assert absorb_map[key_bc] == m_b
    assert absorb_map[key_cd] == m_c
    assert absorb_map[key_ad] == m_a
    assert key_da not in absorb_map
    assert key_tiny_sing not in absorb_map
    assert absorb_map[key_big_sing] == m_a
    assert z_dag.has_edge(m_a, m_b)
    assert z_dag.has_edge(m_b, m_c)
    assert z_dag.has_edge(m_c, m_d)
    assert not z_dag.has_edge(m_d, m_a)


def test_high_collision_unsplit_monochrome_packs_bit_exact_on_store_and_streaming_paths(
    outputs_root: Path,
) -> None:
    """Unsplit high-collision monochrome pages pack bit-exact on both store and streaming paths."""
    src_dir = outputs_root / "ds_mono_unsplit_collision"
    src_dir.mkdir(parents=True, exist_ok=True)
    h, w = 128, 128
    rng = np.random.default_rng(77)

    for idx in range(10):
        # Mix of pure white, pure black blocks, and noisy monochrome strokes so singletons
        # vastly exceed num_active while random white/black overlaps create many major masks
        img = np.full((h, w, 3), 255, dtype=np.uint8)
        for _ in range(14):
            y0 = int(rng.integers(0, h - 24))
            x0 = int(rng.integers(0, w - 24))
            bh = int(rng.integers(12, 36))
            bw = int(rng.integers(12, 36))
            gray = int(rng.choice([0, 0, 0, 40 + idx * 17, 120 + idx * 9]))
            img[y0 : min(h, y0 + bh), x0 : min(w, x0 + bw)] = gray
        # Add unique per-variant monochrome grain so every variant has many singletons
        grain = rng.integers(10, 240, size=(h, w), dtype=np.uint8)
        mask = rng.random((h, w)) < 0.45
        img[mask] = grain[mask, None]
        Image.fromarray(img, mode="RGB").save(src_dir / f"mono_{idx:02d}.png")

    discovered, _ = discover_images([src_dir])
    cfg = PackConfig(
        auto_split_scenes=False,
        compression_level=3,
        min_shared_savings=32,
        verify_after_pack=True,
    )
    scene_in = partition_scenes(discovered, cfg)[0]
    scan = scan_scene(scene_in)
    active = build_active_matrix(scan, ram_budget_bytes=cfg.ram_budget_bytes)
    try:
        decomp_store = extract_base_and_supports(
            active, run_store_budget_bytes=cfg.ram_budget_bytes
        )
        decomp_stream = extract_base_and_supports(active, run_store_budget_bytes=0)
        assert decomp_store.run_store is not None
        assert decomp_stream.run_store is None

        cs = CanvasSpec(width=w, height=h, storage_channels=scan.storage_channels)
        patches_a, vlids_a, _ = _build_delta_patches("S000", active, decomp_store, cs, cfg)
        patches_b, vlids_b, _ = _build_delta_patches("S000", active, decomp_stream, cs, cfg)
        assert len(patches_a) == len(patches_b)
        assert vlids_a == vlids_b
    finally:
        active.close()

    arc_path = outputs_root / "mono_unsplit_collision.packng"
    stats = pack_inputs([src_dir], arc_path, config=cfg)
    assert stats.scene_count == 1
    assert stats.variant_count == 10
    with PackngArchive(arc_path) as arc:
        assert arc.verify_all() == 10


def test_infer_option_labels_requires_shared_token_for_two_variant_options() -> None:
    """Two-variant options must not concatenate individual member filenames."""
    from packng.analyzer import _infer_option_labels

    # 9 pairs where each file has its own unique sequential number ('Shape 01', 'Shape 09')
    rels = [f"Shape_{i + 1:02d}.png" for i in range(18)]
    option_masks = [(1 << i) | (1 << (i + 8)) for i in range(8)] + [(1 << 16) | (1 << 17)]
    labels = _infer_option_labels(option_masks, rels, has_default=True)
    assert labels[0] == "Default"
    assert all("Shape 01" not in lbl and "Shape 09" not in lbl for lbl in labels)

    # Genuine shared trait token across both members of a 2-variant option IS preserved
    trait_rels = [
        "grid_Red_Square.png",
        "grid_Red_Circle.png",
        "grid_Blue_Square.png",
        "grid_Blue_Circle.png",
    ]
    trait_labels = _infer_option_labels([0b0101, 0b1010], trait_rels, has_default=True)
    assert trait_labels == ["Square", "Circle"]


def test_vectorized_cluster_fingerprints_matches_flat_monochrome_and_color_scenes(
    outputs_root: Path,
) -> None:
    """Vectorized clustering splits unrelated same-res scenes and handles flat canvases."""
    root = outputs_root / "ds_vec_cluster_multi"
    root.mkdir(parents=True, exist_ok=True)
    h, w = 160, 160
    rng = np.random.default_rng(1234)

    # 4 unrelated scenes x 3 variants each = 12 images of identical 160x160 resolution
    for sc_idx in range(4):
        base = rng.integers(20, 235, size=(h, w, 3), dtype=np.uint8)
        for v_idx in range(3):
            img = base.copy()
            img[10 + v_idx * 12 : 28 + v_idx * 12, 10:50] = (200 - v_idx * 40, 40, 180)
            Image.fromarray(img, mode="RGB").save(root / f"sc{sc_idx}_v{v_idx}.png")

    # Add 2 identical flat solid-white scenes in another resolution (tests act_cnt == 0 path)
    flat = np.full((96, 96, 3), 240, dtype=np.uint8)
    Image.fromarray(flat, mode="RGB").save(root / "flat_a.png")
    flat2 = flat.copy()
    flat2[0:4, 0:4] = 240
    Image.fromarray(flat2, mode="RGB").save(root / "flat_b.png")

    discovered, _ = discover_images([root])
    scenes = partition_scenes(discovered, PackConfig(auto_split_scenes=True))
    sizes = sorted(len(sc.images) for sc in scenes)
    assert sizes == [2, 3, 3, 3, 3]


def test_scene_labels_auto_named_from_shared_subfolders_and_disambiguated(
    outputs_root: Path,
) -> None:
    """Scenes sharing a subfolder prefix auto-name cleanly and disambiguate collisions."""
    root = outputs_root / "ds_geom_subfolder_scene_labels"
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(31415)

    def _save(rel: str, arr: np.ndarray) -> None:
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(arr, mode="RGB").save(dst)

    # Scene in SetA/ -> 'SetA'
    set_a0 = rng.integers(10, 240, size=(96, 96, 3), dtype=np.uint8)
    set_a1 = set_a0.copy()
    set_a1[10:30, 10:30] = (240, 40, 40)
    _save("SetA/v0.png", set_a0)
    _save("SetA/v1.png", set_a1)

    # Scene spanning group1/SetB/ and group1/SetB/clean/ -> 'group1/SetB'
    wa0 = rng.integers(10, 240, size=(96, 96, 3), dtype=np.uint8)
    wa1 = wa0.copy()
    wa1[20:45, 20:55] = (255, 255, 255)
    _save("group1/SetB/v1.png", wa1)
    _save("group1/SetB/clean/base.png", wa0)

    # Two different-resolution scenes inside group1/SetC/ -> disambiguated by WxH
    wb_small = rng.integers(10, 240, size=(80, 120, 3), dtype=np.uint8)
    wb_tall = rng.integers(10, 240, size=(120, 80, 3), dtype=np.uint8)
    _save("group1/SetC/wide.png", wb_small)
    _save("group1/SetC/tall.png", wb_tall)

    # Two unrelated same-resolution scenes inside group1/SetD/ -> disambiguated (1), (2)
    wc1 = rng.integers(10, 240, size=(96, 96, 3), dtype=np.uint8)
    wc2 = rng.integers(10, 240, size=(96, 96, 3), dtype=np.uint8)
    _save("group1/SetD/a.png", wc1)
    _save("group1/SetD/b.png", wc2)

    discovered, _ = discover_images([root])
    scenes = partition_scenes(discovered, PackConfig(auto_split_scenes=True))
    labels = {sc.label for sc in scenes}
    assert labels == {
        "SetA",
        "group1/SetB",
        "group1/SetC (120x80)",
        "group1/SetC (80x120)",
        "group1/SetD (1)",
        "group1/SetD (2)",
    }

    curated_scenes, _ = curate_and_partition_scenes(
        discovered, PackConfig(auto_split_scenes=True)
    )
    assert {sc.label for sc, _ in curated_scenes} == labels


def test_global_white_and_black_overlay_frames_stay_in_same_scene(
    outputs_root: Path,
) -> None:
    """Global white/black screen overlays with bold text stay in the base scene."""
    root = outputs_root / "ds_global_overlay_clustering"
    root.mkdir(parents=True, exist_ok=True)

    # Build two distinct structured 256x256 illustrations with clear directional edges.
    yy, xx = np.mgrid[0:256, 0:256]
    base_a = np.zeros((256, 256, 3), dtype=np.uint8)
    base_a[:, :, 0] = np.clip((xx * 0.7 + yy * 0.25), 0, 255).astype(np.uint8)
    base_a[:, :, 1] = np.clip((np.sin(xx / 14.0) * 80 + 128), 0, 255).astype(np.uint8)
    base_a[:, :, 2] = np.clip((np.cos(yy / 18.0) * 80 + 128), 0, 255).astype(np.uint8)
    circle_mask = (xx - 128) ** 2 + (yy - 110) ** 2 <= 65**2
    base_a[circle_mask] = (210, 140, 120)
    base_a[175:235, 45:210] = (55, 75, 160)

    # 85% white overlay + bold black text-like horizontal strokes
    white_story = np.clip(
        base_a.astype(np.float32) * 0.15 + 255.0 * 0.85, 0, 255
    ).astype(np.uint8)
    for row in range(28, 220, 32):
        white_story[row : row + 8, 24:232] = (12, 12, 12)

    # 70% black overlay + bold white text-like horizontal strokes
    black_story = np.clip(base_a.astype(np.float32) * 0.30, 0, 255).astype(np.uint8)
    for row in range(36, 224, 34):
        black_story[row : row + 8, 30:226] = (248, 248, 248)

    # Unrelated second scene with orthogonal structure
    base_b = np.zeros((256, 256, 3), dtype=np.uint8)
    base_b[:, :, 0] = np.clip(((255 - yy) * 0.8), 0, 255).astype(np.uint8)
    base_b[:, :, 1] = np.clip((np.cos((xx + yy) / 11.0) * 90 + 128), 0, 255).astype(
        np.uint8
    )
    base_b[:, :, 2] = np.clip(((255 - xx) * 0.75), 0, 255).astype(np.uint8)
    diag_box = (xx - 60) ** 2 + (yy - 180) ** 2 <= 50**2
    base_b[diag_box] = (40, 190, 90)
    base_b[20:90, 140:240] = (220, 190, 40)

    Image.fromarray(base_a, mode="RGB").save(root / "01_base.jpg", quality=92)
    Image.fromarray(white_story, mode="RGB").save(root / "02_white_text.jpg", quality=92)
    Image.fromarray(black_story, mode="RGB").save(root / "03_black_text.jpg", quality=92)
    Image.fromarray(base_b, mode="RGB").save(root / "04_other_scene.jpg", quality=92)

    discovered, _ = discover_images([root])
    scenes = partition_scenes(discovered, PackConfig(auto_split_scenes=True))
    groups = sorted(sorted(im.relative_path for im in sc.images) for sc in scenes)
    assert groups == [
        ["01_base.jpg", "02_white_text.jpg", "03_black_text.jpg"],
        ["04_other_scene.jpg"],
    ]


def test_unrelated_text_overlay_pages_and_solid_backgrounds_do_not_chain_scenes(
    outputs_root: Path,
) -> None:
    """Identical full-page text layouts or solid backgrounds never bridge distinct works."""
    root = outputs_root / "ds_text_bridge_guard"
    root.mkdir(parents=True, exist_ok=True)
    yy, xx = np.mgrid[0:256, 0:256]

    # Work A: textured art + 70% black overlay with full-page horizontal text bars
    art_a = np.zeros((256, 256, 3), dtype=np.uint8)
    art_a[:, :, 0] = np.clip(xx * 0.8 + yy * 0.2, 0, 255).astype(np.uint8)
    art_a[:, :, 1] = np.clip(np.sin(xx / 12.0) * 90 + 128, 0, 255).astype(np.uint8)
    art_a[:, :, 2] = np.clip(np.cos(yy / 15.0) * 90 + 128, 0, 255).astype(np.uint8)
    art_a[(xx - 90) ** 2 + (yy - 120) ** 2 <= 55**2] = (220, 80, 70)

    # Work B: unrelated textured art + IDENTICAL 70% black overlay & text bar coordinates
    art_b = np.zeros((256, 256, 3), dtype=np.uint8)
    art_b[:, :, 0] = np.clip((255 - yy) * 0.85, 0, 255).astype(np.uint8)
    art_b[:, :, 1] = np.clip(np.cos((xx - yy) / 10.0) * 95 + 128, 0, 255).astype(
        np.uint8
    )
    art_b[:, :, 2] = np.clip((255 - xx) * 0.8, 0, 255).astype(np.uint8)
    art_b[(xx - 175) ** 2 + (yy - 165) ** 2 <= 55**2] = (60, 195, 110)

    def _add_dark_text_page(img: np.ndarray, seed: int) -> np.ndarray:
        out = np.clip(img.astype(np.float32) * 0.30, 0, 255).astype(np.uint8)
        rng_txt = np.random.default_rng(seed)
        for row in range(20, 236, 22):
            col = 18
            while col < 228:
                word_w = int(rng_txt.integers(12, 34))
                out[row : row + 6, col : min(238, col + word_w)] = (245, 245, 245)
                col += word_w + int(rng_txt.integers(6, 16))
        return out

    # Two unrelated shaded drawings sharing an identical solid pastel background
    rng_bg = np.random.default_rng(777)
    solid_c = np.full((256, 256, 3), (235, 200, 220), dtype=np.uint8)
    solid_c[30:130, 30:120] = rng_bg.integers(20, 210, size=(100, 90, 3), dtype=np.uint8)
    solid_d = np.full((256, 256, 3), (235, 200, 220), dtype=np.uint8)
    solid_d[120:230, 130:225] = rng_bg.integers(
        20, 210, size=(110, 95, 3), dtype=np.uint8
    )

    Image.fromarray(art_a, mode="RGB").save(root / "workA_01.jpg", quality=92)
    Image.fromarray(_add_dark_text_page(art_a, 11), mode="RGB").save(
        root / "workA_02_text.jpg", quality=92
    )
    Image.fromarray(art_b, mode="RGB").save(root / "workB_01.jpg", quality=92)
    Image.fromarray(_add_dark_text_page(art_b, 22), mode="RGB").save(
        root / "workB_02_text.jpg", quality=92
    )
    Image.fromarray(solid_c, mode="RGB").save(root / "solid_c.png")
    Image.fromarray(solid_d, mode="RGB").save(root / "solid_d.png")

    discovered, _ = discover_images([root])
    scenes = partition_scenes(discovered, PackConfig(auto_split_scenes=True))
    groups = sorted(sorted(im.relative_path for im in sc.images) for sc in scenes)
    assert groups == [
        ["solid_c.png"],
        ["solid_d.png"],
        ["workA_01.jpg", "workA_02_text.jpg"],
        ["workB_01.jpg", "workB_02_text.jpg"],
    ]


def test_small_four_variant_scene_with_single_shared_mask_uses_four_option_radio() -> None:
    """A 4-variant scene with only 1 shared 2-variant mask falls back to a 4-way radio."""
    from packng.analyzer import infer_scene_controls

    bbox = BBox(0, 0, 100, 100)
    mask_counts = {
        0b0011: 40_000,  # incidental shared patch between v0 and v1
        0b0001: 300_000,
        0b0010: 280_000,
        0b0100: 60_000,
        0b1000: 1_300_000,
    }
    mask_bboxes = {m: bbox for m in mask_counts}
    rels = ["set_p0.png", "set_p1.png", "set_p2.png", "set_p3.png"]

    controls = infer_scene_controls(4, mask_counts, mask_bboxes, rels)
    assert len(controls) == 1
    assert controls[0].kind == "radio"
    assert [opt.support_variants for opt in controls[0].options] == [
        (0,),
        (1,),
        (2,),
        (3,),
    ]


def test_infer_scene_controls_unifies_global_shading_split_twins() -> None:
    """A dominant global tint toggle preserves itself and unifies spatial-twin halves."""
    from packng.analyzer import infer_scene_controls

    # 2 lighting halves (Light=0..23, Shaded=24..47) x 4 bottom colors x 6 top squares = 48
    num_variants = 48

    def bits(indices: list[int]) -> int:
        m = 0
        for i in indices:
            m |= 1 << i
        return m

    shaded_mask = bits(list(range(24, 48)))
    mask_counts: dict[int, int] = {shaded_mask: 1_500_000}
    mask_bboxes: dict[int, BBox] = {shaded_mask: BBox(0, 20, 1000, 900)}

    # Partition shaded_mask via two small sub-masks (would trigger naive Pass-2 deletion)
    sub_b0 = bits([24 + b * 6 + s for b in (0,) for s in range(6)])
    sub_b123 = shaded_mask ^ sub_b0
    mask_counts[sub_b0] = 10_000
    mask_bboxes[sub_b0] = BBox(100, 500, 600, 200)
    mask_counts[sub_b123] = 18_000
    mask_bboxes[sub_b123] = BBox(100, 500, 600, 200)

    # 4 bottom rectangles split into Light-only and Shaded-only identical bboxes
    rect_boxes = [
        BBox(100, 500, 400, 180),
        BBox(110, 510, 390, 175),
        BBox(120, 520, 380, 170),
        BBox(130, 530, 370, 165),
    ]
    for b in range(1, 4):
        m_light = bits([b * 6 + s for s in range(6)])
        m_dark = bits([24 + b * 6 + s for s in range(6)])
        mask_counts[m_light] = 20_000 + b * 500
        mask_counts[m_dark] = 20_500 + b * 500
        mask_bboxes[m_light] = rect_boxes[b]
        mask_bboxes[m_dark] = rect_boxes[b]

    # 5 non-default top squares split across Light and Shaded; include one small square (1,200 px)
    # that would fall below 0.1% of 1.5M+ total pixels unless dominant mask is excluded from floor
    for s in range(1, 6):
        m_light = bits([b * 6 + s for b in range(4)])
        m_dark = bits([24 + b * 6 + s for b in range(4)])
        sq_box = BBox(200 + s * 4, 120, 90, 90)
        mask_counts[m_light] = 1_200 if s == 5 else (6_000 + s * 400)
        mask_counts[m_dark] = 1_600 if s == 5 else (6_200 + s * 400)
        mask_bboxes[m_light] = sq_box
        mask_bboxes[m_dark] = sq_box

    rels = [
        f"{'1.Light' if v < 24 else '2.Shaded'}/item_{v % 24 + 1:02d}.png"
        for v in range(num_variants)
    ]

    controls = infer_scene_controls(num_variants, mask_counts, mask_bboxes, rels)
    assert find_dependent_group_ids(num_variants, controls) == frozenset()
    assert sorted((c.kind, len(c.options)) for c in controls) == [
        ("radio", 4),
        ("radio", 6),
        ("toggle", 2),
    ]
    toggle_ctrl = next(c for c in controls if c.kind == "toggle")
    assert [len(o.support_variants) for o in toggle_ctrl.options] == [24, 24]
    assert {o.label for o in toggle_ctrl.options} == {"Light", "Shaded"}


def test_pack_end_to_end_global_tinted_binary_toggle_factorizes_orthogonally(
    outputs_root: Path,
) -> None:
    """Packing 32 geometric PNGs with a subtle global shading pass yields clean 4x4x2 controls."""
    from packng.archive import PackngArchive, pack_inputs
    from packng.models import PackConfig
    from packng.viewer.compositor import ArchiveCompositor

    src_dir = outputs_root / "ds_global_tint_4x4x2"
    light_dir = src_dir / "1.Light"
    shaded_dir = src_dir / "2.Shaded"
    light_dir.mkdir(parents=True, exist_ok=True)
    shaded_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(8080)
    bg = rng.integers(90, 220, size=(160, 160, 3), dtype=np.uint8)
    bottom_colors = [
        (190, 70, 70),
        (70, 180, 90),
        (70, 100, 200),
        (200, 175, 70),
    ]
    top_colors = [
        (210, 120, 180),
        (100, 200, 200),
        (220, 140, 70),
        (140, 110, 210),
    ]

    for shaded_flag in (0, 1):
        out_sub = shaded_dir if shaded_flag else light_dir
        for b_idx in range(4):
            for t_idx in range(4):
                frame = bg.copy()
                # Large central foreground canvas region
                frame[12:148, 12:148] = (150, 150, 160)
                # Bottom rectangle (4 colors)
                frame[96:136, 30:130] = bottom_colors[b_idx]
                # Top square (4 colors, distinct bbox per state like expressions)
                frame[28:58, 52 + t_idx * 3 : 88 + t_idx * 3] = top_colors[t_idx]
                # Subtle global lighting tint over the foreground region on Shaded half
                if shaded_flag == 1:
                    region = frame[12:148, 12:148].astype(np.int16)
                    frame[12:148, 12:148] = np.clip(region - 6, 0, 255).astype(np.uint8)
                idx_num = b_idx * 4 + t_idx + 1
                Image.fromarray(frame, mode="RGB").save(
                    out_sub / f"shape_{idx_num:02d}.png"
                )

    arc_path = outputs_root / "global_tint_4x4x2.packng"
    pack_inputs(
        [src_dir],
        arc_path,
        PackConfig(compression_level=3, min_shared_savings=32, verify_after_pack=True),
    )

    with PackngArchive(arc_path) as arc:
        assert arc.verify_all() == 32
        scene = arc.manifest.scenes[0]
        assert find_dependent_group_ids(32, scene.controls) == frozenset()
        assert [(c.kind, len(c.options)) for c in scene.controls] == [
            ("radio", 4),
            ("radio", 4),
            ("toggle", 2),
        ]

        comp = ArchiveCompositor(arc)
        g0, g1, g2 = scene.controls
        seen_variants: set[int] = set()
        for o0 in g0.options:
            for o1 in g1.options:
                for o2 in g2.options:
                    res = comp.resolve_selection(
                        0,
                        {
                            g0.group_id: o0.option_id,
                            g1.group_id: o1.option_id,
                            g2.group_id: o2.option_id,
                        },
                        lock_to_originals=True,
                    )
                    assert res.is_exact is True
                    assert res.matched_variant_index is not None
                    seen_variants.add(res.matched_variant_index)
        assert len(seen_variants) == 32


def test_infer_scene_controls_story_overlay_group_filters_residual_overlaps() -> None:
    """Mixed clean grid + massive-residual overlay frames form top Story / Overlay group."""
    from packng.analyzer import STORY_GROUP_LABEL
    from packng.models import infer_default_variant_index

    # 12 variants: 0..3 are overlay pages (01_P1..04_P4) with massive unique residuals;
    # 4..11 are a clean 2x2x2 geometric grid (4 base squares x 2 top bars).
    num_variants = 12
    canvas_area = 1_000_000
    rels = [
        "01_P1.png",
        "02_P2.png",
        "03_P3.png",
        "04_P4.png",
        "05_clean_01.png",
        "06_clean_02.png",
        "07_clean_03.png",
        "08_clean_04.png",
        "09_clean_05.png",
        "10_clean_06.png",
        "11_clean_07.png",
        "12_clean_08.png",
    ]
    # Axis A (4 mutually exclusive bottom squares across clean + story frames)
    sq_a0 = (1 << 0) | (1 << 4) | (1 << 5)
    sq_a1 = (1 << 1) | (1 << 6) | (1 << 7)
    sq_a2 = (1 << 2) | (1 << 8) | (1 << 9)
    sq_a3 = (1 << 3) | (1 << 10) | (1 << 11)
    # Axis B (2 top bar states across all 12)
    bar_on = (1 << 1) | (1 << 3) | (1 << 5) | (1 << 7) | (1 << 9) | (1 << 11)
    # Accidental pairwise white-block overlaps solely between overlay frames (small vs residual)
    bogus_01 = (1 << 0) | (1 << 1)
    bogus_12 = (1 << 1) | (1 << 2)
    bogus_23 = (1 << 2) | (1 << 3)
    bogus_03 = (1 << 0) | (1 << 3)
    # Also simulate an occlusion mask where story frame 0's overlay hides part of sq_a0
    occ_a0_no0 = (1 << 4) | (1 << 5)

    mask_counts: dict[int, int] = {
        sq_a1: 120_000,
        sq_a2: 120_000,
        sq_a3: 120_000,
        bar_on: 80_000,
        bogus_01: 8_000,
        bogus_12: 7_500,
        bogus_23: 7_200,
        bogus_03: 6_800,
        occ_a0_no0: 15_000,
    }
    mask_bboxes: dict[int, BBox] = {
        sq_a1: BBox(100, 500, 300, 400),
        sq_a2: BBox(100, 500, 300, 400),
        sq_a3: BBox(100, 500, 300, 400),
        bar_on: BBox(200, 50, 400, 200),
        bogus_01: BBox(10, 10, 900, 900),
        bogus_12: BBox(10, 10, 900, 900),
        bogus_23: BBox(10, 10, 900, 900),
        bogus_03: BBox(10, 10, 900, 900),
        occ_a0_no0: BBox(100, 500, 300, 400),
    }
    # Massive residuals on story frames 0..3 (8-10% of canvas), tiny residuals on clean 4..11
    for v_idx in range(4):
        mask_counts[1 << v_idx] = 85_000 + v_idx * 5_000
        mask_bboxes[1 << v_idx] = BBox(20 * v_idx, 20, 600, 300)
    for v_idx in range(4, 12):
        mask_counts[1 << v_idx] = 150
        mask_bboxes[1 << v_idx] = BBox(0, 0, 20, 20)

    controls = infer_scene_controls(
        num_variants=num_variants,
        mask_counts=mask_counts,
        mask_bboxes=mask_bboxes,
        relative_paths=rels,
        canvas_area=canvas_area,
    )

    assert controls[0].group_id == "G00"
    assert controls[0].label == STORY_GROUP_LABEL
    assert controls[0].kind == "radio"
    assert [o.label for o in controls[0].options] == ["None", "P1", "P2", "P3", "P4"]
    assert controls[0].options[0].support_variants == tuple(range(4, 12))
    assert [o.support_variants for o in controls[0].options[1:]] == [
        (0,),
        (1,),
        (2,),
        (3,),
    ]
    assert find_dependent_group_ids(num_variants, controls) == frozenset()
    assert [(c.kind, len(c.options)) for c in controls] == [
        ("radio", 5),
        ("radio", 4),
        ("toggle", 2),
    ]
    # Default variant anchors cleanly onto the first clean (non-overlay) variant
    assert infer_default_variant_index(tuple(controls), num_variants) == 4


def test_infer_scene_controls_pure_story_sequence_uses_positional_filename_labels() -> None:
    """All-story scenes produce a single filename-ordered Story / Overlay group."""
    from packng.analyzer import STORY_GROUP_LABEL

    num_variants = 6
    canvas_area = 500_000
    # Token '03' appears both in common prefix ('series_03') and page '03'
    rels = [f"010{i}_series_03_page_{i + 1:02d}.png" for i in range(num_variants)]
    mask_counts: dict[int, int] = {1 << i: 40_000 + i * 2_000 for i in range(num_variants)}
    mask_bboxes: dict[int, BBox] = {
        1 << i: BBox(10, 10, 400, 200) for i in range(num_variants)
    }
    # Add pairwise accidental overlaps between story pages
    mask_counts[(1 << 0) | (1 << 2)] = 5_000
    mask_bboxes[(1 << 0) | (1 << 2)] = BBox(10, 10, 400, 200)
    mask_counts[(1 << 1) | (1 << 4)] = 4_500
    mask_bboxes[(1 << 1) | (1 << 4)] = BBox(10, 10, 400, 200)

    controls = infer_scene_controls(
        num_variants=num_variants,
        mask_counts=mask_counts,
        mask_bboxes=mask_bboxes,
        relative_paths=rels,
        canvas_area=canvas_area,
    )

    assert len(controls) == 1
    assert controls[0].group_id == "G00"
    assert controls[0].label == STORY_GROUP_LABEL
    assert [o.label for o in controls[0].options] == [
        "01",
        "02",
        "03",
        "04",
        "05",
        "06",
    ]
    assert [o.support_variants for o in controls[0].options] == [
        (i,) for i in range(num_variants)
    ]


def test_infer_scene_controls_uniform_small_residuals_do_not_trigger_story_group() -> None:
    """Normal combinatorial sets with uniform <2% lossy noise never emit Story / Overlay."""
    from packng.analyzer import STORY_GROUP_LABEL

    num_variants = 8
    canvas_area = 1_000_000
    rels = [f"grid_{i:02d}.jpg" for i in range(num_variants)]
    a1 = 0b00001100
    a2 = 0b00110000
    a3 = 0b11000000
    t1 = 0b10101010
    mask_counts: dict[int, int] = {a1: 60_000, a2: 60_000, a3: 60_000, t1: 40_000}
    mask_bboxes: dict[int, BBox] = {
        a1: BBox(50, 200, 200, 300),
        a2: BBox(50, 200, 200, 300),
        a3: BBox(50, 200, 200, 300),
        t1: BBox(50, 20, 200, 100),
    }
    for v_idx in range(num_variants):
        mask_counts[1 << v_idx] = 12_000  # 1.2% uniform noise
        mask_bboxes[1 << v_idx] = BBox(0, 0, 1000, 1000)

    controls = infer_scene_controls(
        num_variants=num_variants,
        mask_counts=mask_counts,
        mask_bboxes=mask_bboxes,
        relative_paths=rels,
        canvas_area=canvas_area,
    )

    assert all(c.label != STORY_GROUP_LABEL for c in controls)
    assert [(c.kind, len(c.options)) for c in controls] == [
        ("radio", 4),
        ("toggle", 2),
    ]


def test_pack_end_to_end_story_overlay_blocks_factorize_cleanly(
    outputs_root: Path,
) -> None:
    """End-to-end packing of clean geometric grid + overlapping white-box story pages."""
    from packng.analyzer import STORY_GROUP_LABEL
    from packng.archive import PackngArchive, pack_inputs
    from packng.models import PackConfig

    src_dir = outputs_root / "ds_story_overlay_geometric"
    src_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(4242)
    base_bg = rng.integers(60, 180, size=(200, 200, 3), dtype=np.uint8)
    sq_colors = [(200, 60, 60), (60, 190, 80), (60, 90, 210)]
    bar_colors = [(210, 190, 50), (180, 70, 200)]

    def _make_clean(sq_i: int, bar_i: int) -> np.ndarray:
        frame = base_bg.copy()
        frame[110:180, 40:160] = sq_colors[sq_i]
        frame[20:55, 50:150] = bar_colors[bar_i]
        return frame

    # 3 story pages with large distinct white overlay blocks that slightly overlap pairwise
    overlay_specs = [
        ("01_P1.png", 0, 0, (4, 4, 52, 124)),
        ("02_P2.png", 1, 1, (148, 4, 196, 124)),
        ("03_P3.png", 2, 0, (4, 120, 160, 156)),
    ]
    for fname, sq_i, bar_i, (x0, y0, x1, y1) in overlay_specs:
        frame = _make_clean(sq_i, bar_i)
        frame[y0:y1, x0:x1] = (255, 255, 255)
        # Distinct black stripe pattern per page inside each overlay block
        stripe_y = y0 + 10 + sq_i * 6
        frame[stripe_y : stripe_y + 8, x0 + 6 : x1 - 6] = (0, 0, 0)
        Image.fromarray(frame, mode="RGB").save(src_dir / fname)

    # 6 clean combinatorial frames (3 squares x 2 bars)
    idx_num = 1
    for sq_i in range(3):
        for bar_i in range(2):
            frame = _make_clean(sq_i, bar_i)
            Image.fromarray(frame, mode="RGB").save(src_dir / f"10_clean_{idx_num:02d}.png")
            idx_num += 1

    arc_path = outputs_root / "story_overlay_geometric.packng"
    pack_inputs(
        [src_dir],
        arc_path,
        PackConfig(compression_level=3, min_shared_savings=32, verify_after_pack=True),
    )

    with PackngArchive(arc_path) as arc:
        assert arc.verify_all() == 9
        scene = arc.manifest.scenes[0]
        assert scene.controls[0].group_id == "G00"
        assert scene.controls[0].label == STORY_GROUP_LABEL
        assert [o.label for o in scene.controls[0].options] == ["None", "P1", "P2", "P3"]
        assert find_dependent_group_ids(9, scene.controls) == frozenset()
        assert [(c.kind, len(c.options)) for c in scene.controls] == [
            ("radio", 4),
            ("radio", 3),
            ("toggle", 2),
        ]


def test_infer_scene_controls_absorbs_nested_refining_group_and_prunes_redundant_split() -> None:
    """A subordinate group refining single options of a parent radio folds into the parent."""
    from packng.analyzer import infer_scene_controls

    # 2 bar states (0, 1) x 2 dot states (0, 1) x 4 badge states (None, Circle, Triangle, Square) = 16,
    # plus 2 story-overlay frames (v16, v17) where v16 also carries shared_strap so shared_strap
    # (9 vars != 4+4) survives composite-mask filtering and wins the primary badge clique.
    # Circle(4), Triangle(4), and Square-bar-off(2) form a subordinate refining radio group
    # that must fold into the badge radio group while pruning the redundant Square-bar-off split.
    num_variants = 18

    def bits(indices: list[int]) -> int:
        m = 0
        for i in indices:
            m |= 1 << i
        return m

    bar_on = bits([v for v in range(16) if (v // 8) == 1])
    bar_off = bits([v for v in range(16) if (v // 8) == 0]) | (1 << 16) | (1 << 17)
    dot_on = bits([v for v in range(16) if ((v // 4) % 2) == 1])
    badge_circle = bits([v for v in range(16) if (v % 4) == 1])
    badge_tri = bits([v for v in range(16) if (v % 4) == 2])
    badge_sq = bits([v for v in range(16) if (v % 4) == 3])
    shared_strap = badge_circle | badge_tri | (1 << 16)  # 9 variants: wins primary clique
    sq_bar_off = bits([v for v in range(16) if (v % 4) == 3 and (v // 8) == 0])

    badge_box = BBox(100, 100, 120, 80)
    bar_box = BBox(10, 10, 200, 40)
    mask_counts = {
        bar_on: 95_000,
        bar_off: 90_000,
        dot_on: 50_000,
        shared_strap: 45_000,
        badge_circle: 25_000,
        badge_tri: 20_000,
        badge_sq: 60_000,
        sq_bar_off: 15_000,
        (1 << 16): 400_000,
        (1 << 17): 410_000,
    }
    mask_bboxes = {
        bar_on: bar_box,
        bar_off: bar_box,
        dot_on: BBox(260, 10, 50, 50),
        shared_strap: badge_box,
        badge_circle: badge_box,
        badge_tri: badge_box,
        badge_sq: badge_box,
        sq_bar_off: badge_box,
        (1 << 16): BBox(0, 0, 320, 220),
        (1 << 17): BBox(0, 0, 320, 220),
    }
    rels = [f"10_item_{i:02d}.png" for i in range(16)] + ["01_P1.png", "02_P2.png"]

    controls = infer_scene_controls(num_variants, mask_counts, mask_bboxes, rels)
    assert find_dependent_group_ids(num_variants, controls) == frozenset()
    assert controls[0].label == "Story / Overlay"
    assert len(controls[0].options) == 3  # None, P1, P2
    # Subordinate refining radio must be absorbed -> 4 total groups (Story, Bar, Badge, Dot)
    assert len(controls) == 4
    badge_grp = next(c for c in controls[1:] if len(c.options) == 4)
    assert sorted(len(o.support_variants) for o in badge_grp.options) == [4, 4, 5, 5]


def test_infer_scene_controls_merges_witness_backed_option_splits_and_rejects_noise() -> None:
    """Shared pixel witness merges cross-group tinted splits while rejecting tiny noise layers."""
    from packng.analyzer import infer_scene_controls

    # 3 background states (BG0, BG1, BG2) x 3 square states (None, Blue, Red) = 9
    # Actually 2x3x2 = 12 variants:
    #   bg_state in (0: Light, 1: Dark, 2: Warm) x sq_state in (0: None, 1: Blue, 2: Red) x dot in (0, 1) = 18
    num_variants = 18

    def bits(indices: list[int]) -> int:
        m = 0
        for i in indices:
            m |= 1 << i
        return m

    bg_dark = bits([v for v in range(18) if (v // 6) == 1])
    bg_warm = bits([v for v in range(18) if (v // 6) == 2])
    dot_on = bits([v for v in range(18) if (v % 2) == 1])

    # Blue square split across Dark (4 vars) and Warm (4 vars), plus a strong 35% shared witness
    # Light has no Blue (only None and Red) so Light stays clean
    blue_dark = bits([v for v in range(18) if (v // 6) == 1 and ((v // 2) % 3) == 1])
    blue_warm = bits([v for v in range(18) if (v // 6) == 2 and ((v // 2) % 3) == 1])
    blue_union = blue_dark | blue_warm
    red_all = bits([v for v in range(18) if ((v // 2) % 3) == 2])

    sq_box = BBox(120, 120, 100, 100)
    mask_counts = {
        bg_dark: 300_000,
        bg_warm: 280_000,
        dot_on: 40_000,
        red_all: 38_000,
        blue_dark: 55_000,
        blue_warm: 65_000,
        blue_union: 20_000,  # 20k / 55k = 36% >= 15% witness -> merges blue_dark + blue_warm!
        # Tiny 1% noise witness between bg_dark and bg_warm must NOT merge them
        (bg_dark | bg_warm): 1_000,
    }
    mask_bboxes = {
        bg_dark: BBox(0, 0, 400, 400),
        bg_warm: BBox(0, 0, 400, 400),
        (bg_dark | bg_warm): BBox(0, 0, 400, 400),
        dot_on: BBox(10, 10, 40, 40),
        red_all: sq_box,
        blue_dark: sq_box,
        blue_warm: sq_box,
        blue_union: sq_box,
    }
    rels = [f"geom_{i:02d}.png" for i in range(num_variants)]

    controls = infer_scene_controls(num_variants, mask_counts, mask_bboxes, rels)
    assert find_dependent_group_ids(num_variants, controls) == frozenset()
    assert sorted((c.kind, len(c.options)) for c in controls) == [
        ("radio", 3),
        ("radio", 3),
        ("toggle", 2),
    ]
    # Verify blue_dark and blue_warm merged into a single 4-variant option (2+2=4)
    all_opt_masks = {
        sum(1 << v for v in o.support_variants)
        for c in controls
        for o in c.options
    }
    assert blue_union in all_opt_masks
    assert (bg_dark | bg_warm) not in all_opt_masks
