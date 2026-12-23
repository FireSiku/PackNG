"""Unit tests for control option reordering and placeholder label transitions."""

from __future__ import annotations

import pytest

from packng.models import (
    ArchiveManifest,
    BBox,
    CanvasSpec,
    ControlGroup,
    LayerSpec,
    MetadataRef,
    SceneSpec,
    TraitOption,
    VariantSpec,
    group_essential_controls,
    invert_toggle_group,
    merge_singleton_scene_into_manifest,
    move_control_section,
    move_toggle_within_section,
    reorder_control_options,
    suggest_moved_option_label,
)


def test_reorder_generic_option_back_to_slot_zero_restores_default_label() -> None:
    """Moving a generic Option N back to slot 0 renames it to Default while preserving custom labels."""
    bbox = BBox(0, 0, 16, 16)
    group = ControlGroup(
        group_id="G00",
        label="Shape Color",
        kind="radio",
        options=(
            TraitOption("O00", "Default", (0, 1), bbox),
            TraitOption("O01", "Crimson", (2, 3), bbox),
            TraitOption("O02", "Option 3", (4, 5), bbox),
        ),
    )

    # Moving Default off slot 0 renames it to Option 2 while keeping Crimson custom
    shifted = reorder_control_options(group, [1, 0, 2])
    assert [opt.label for opt in shifted.options] == ["Crimson", "Option 2", "Option 3"]
    assert shifted.options[1].support_variants == (0, 1)

    # Moving Option 2 back to slot 0 restores its label to Default
    restored = reorder_control_options(shifted, [1, 0, 2])
    assert [opt.label for opt in restored.options] == ["Default", "Crimson", "Option 3"]
    assert restored.options[0].support_variants == (0, 1)

    # Moving Option 3 directly into slot 0 also renames it to Default
    promoted = reorder_control_options(shifted, [2, 0, 1])
    assert [opt.label for opt in promoted.options] == ["Default", "Crimson", "Option 3"]
    assert promoted.options[0].support_variants == (4, 5)


def test_reorder_custom_options_never_overwritten_with_default() -> None:
    """Custom option names remain unchanged regardless of which slot they move into."""
    bbox = BBox(0, 0, 16, 16)
    group = ControlGroup(
        group_id="G00",
        label="Corner Shape",
        kind="radio",
        options=(
            TraitOption("O00", "Blue Square", (0,), bbox),
            TraitOption("O01", "Red Triangle", (1,), bbox),
            TraitOption("O02", "Option 3", (2,), bbox),
        ),
    )

    moved_custom = reorder_control_options(group, [1, 0, 2])
    assert [opt.label for opt in moved_custom.options] == [
        "Red Triangle",
        "Blue Square",
        "Option 3",
    ]

    moved_generic = reorder_control_options(moved_custom, [2, 0, 1])
    assert [opt.label for opt in moved_generic.options] == [
        "Default",
        "Red Triangle",
        "Blue Square",
    ]


def test_group_move_and_invert_on_off_toggles_section() -> None:
    """All 2-state toggles consolidate into one section with independent invert and row moves."""
    bbox = BBox(0, 0, 16, 16)
    radio = ControlGroup(
        group_id="G00",
        label="Shape",
        kind="radio",
        options=(
            TraitOption("O00", "Default", (0, 1, 2, 3), bbox),
            TraitOption("O01", "Circle", (4, 5, 6, 7), bbox),
            TraitOption("O02", "Triangle", (8, 9, 10, 11), bbox),
        ),
    )
    t1 = ControlGroup(
        group_id="G01",
        label="Red Bar",
        kind="toggle",
        options=(
            TraitOption("O00", "Default", (0, 2, 4, 6, 8, 10), bbox),
            TraitOption("O01", "Red Bar", (1, 3, 5, 7, 9, 11), bbox),
        ),
    )
    t2 = ControlGroup(
        group_id="G02",
        label="Blue Dot",
        kind="toggle",
        options=(
            TraitOption("O00", "Default", (0, 1, 4, 5, 8, 9), bbox),
            TraitOption("O01", "Blue Dot", (2, 3, 6, 7, 10, 11), bbox),
        ),
    )
    t3 = ControlGroup(
        group_id="G03",
        label="Green Stripe",
        kind="toggle",
        options=(
            TraitOption("O00", "Default", (0, 1, 2, 3, 4, 5), bbox),
            TraitOption("O01", "Green Stripe", (6, 7, 8, 9, 10, 11), bbox),
        ),
    )

    sections = group_essential_controls((radio, t1, t2, t3))
    assert len(sections) == 2
    assert sections[0].kind == "radio"
    assert sections[1].kind == "toggles"
    assert [g.group_id for g in sections[1].groups] == ["G01", "G02", "G03"]

    # Moving the On/Off Toggles section up moves all 3 toggles ahead of the radio group
    moved_sec = move_control_section((radio, t1, t2, t3), 1, -1)
    assert [g.group_id for g in moved_sec] == ["G01", "G02", "G03", "G00"]

    # Moving one toggle within the section swaps only adjacent toggle rows
    moved_row = move_toggle_within_section((radio, t1, t2, t3), "G02", -1)
    assert [g.group_id for g in moved_row] == ["G00", "G02", "G01", "G03"]

    # Inverting a toggle with generic Default OFF keeps Default on O00 and active name on O01
    inverted = invert_toggle_group(t2)
    assert inverted.options[0].label == "Default"
    assert inverted.options[1].label == "Blue Dot"
    assert inverted.options[0].support_variants == t2.options[1].support_variants
    assert inverted.options[1].support_variants == t2.options[0].support_variants


def _make_stub_scene(
    scene_id: str,
    width: int,
    height: int,
    rel_paths: list[str],
    controls: tuple[ControlGroup, ...] = (),
    channels: int = 3,
) -> SceneSpec:
    bbox = BBox(0, 0, width, height)
    base_layer = LayerSpec(
        layer_id=f"{scene_id}_base",
        layer_type="copy",
        role="base",
        codec="zstd-filtered",
        mode="opaque",
        path=f"layers/{scene_id}_base.zstf",
        mask_path=None,
        bbox=bbox,
        z_order=-1,
        pixel_count=width * height,
        compressed_bytes=128,
        support_variants=tuple(range(len(rel_paths))),
    )
    variants = tuple(
        VariantSpec(
            variant_id=idx,
            relative_path=rel,
            source_format="PNG",
            export_mode="RGB" if channels == 3 else "RGBA",
            mtime_ns=0,
            pixel_sha256=f"{scene_id}_{idx:064d}"[-64:],
            layer_ids=(),
            metadata=MetadataRef(),
            source_bytes=256,
        )
        for idx, rel in enumerate(rel_paths)
    )
    return SceneSpec(
        scene_id=scene_id,
        label=scene_id,
        canvas=CanvasSpec(width=width, height=height, storage_channels=channels),
        base_layer=base_layer,
        layers=(),
        variants=variants,
        controls=controls,
    )


def test_merge_singleton_scene_into_existing_radio_group_and_new_toggle() -> None:
    """Singleton scene merge inserts into a radio group in natural order or creates a top toggle."""
    assert suggest_moved_option_label("12_P12.png") == "P12"
    assert suggest_moved_option_label("cutin_panel.png") == "cutin_panel"

    bbox = BBox(0, 0, 64, 64)
    story_grp = ControlGroup(
        group_id="G00",
        label="Story / Overlay",
        kind="radio",
        options=(
            TraitOption("O00", "None", (2, 3), None),
            TraitOption("O01", "P1", (0,), bbox),
            TraitOption("O02", "P3", (1,), bbox),
        ),
    )
    shape_grp = ControlGroup(
        group_id="G01",
        label="Shape",
        kind="radio",
        options=(
            TraitOption("O00", "Default", (0, 2), bbox),
            TraitOption("O01", "Square", (1, 3), bbox),
        ),
    )
    sc_target = _make_stub_scene(
        "S000",
        64,
        64,
        ["01_P1.png", "03_P3.png", "10_clean_1.png", "11_clean_2.png"],
        controls=(story_grp, shape_grp),
    )
    sc_cutin = _make_stub_scene("S001", 64, 64, ["02_P2.png"], channels=4)
    sc_other_res = _make_stub_scene("S002", 32, 32, ["small.png"])
    manifest = ArchiveManifest(
        format_version=1,
        created_utc="2026-01-01T00:00:00Z",
        generator="packng/test",
        scenes=(sc_target, sc_cutin, sc_other_res),
    )

    # 1. Merge S001 into S000's Story / Overlay radio group (natural order puts P2 between P1 and P3)
    merged_radio, new_t_idx, new_v_idx = merge_singleton_scene_into_manifest(
        manifest,
        source_scene_idx=1,
        target_scene_idx=0,
        target_group_id="G00",
        option_label="P2",
    )
    assert len(merged_radio.scenes) == 2
    assert new_t_idx == 0
    assert new_v_idx == 4
    dst = merged_radio.scenes[0]
    assert dst.canvas.storage_channels == 4
    assert len(dst.variants) == 5
    assert dst.variants[4].layer_ids == (dst.layers[-1].layer_id,)
    assert dst.layers[-1].path == "layers/S001_base.zstf"
    assert dst.layers[-1].mode == "opaque"
    assert [o.label for o in dst.controls[0].options] == ["None", "P1", "P2", "P3"]
    assert dst.controls[0].options[2].support_variants == (4,)
    assert 4 in dst.controls[1].options[0].support_variants

    # 2. Merge S001 into S000 as a new top-level On/Off toggle
    merged_toggle, new_t_idx2, new_v_idx2 = merge_singleton_scene_into_manifest(
        manifest,
        source_scene_idx=1,
        target_scene_idx=0,
        target_group_id=None,
        option_label="Cut-In",
    )
    assert new_t_idx2 == 0
    assert new_v_idx2 == 4
    dst2 = merged_toggle.scenes[0]
    assert dst2.controls[0].kind == "toggle"
    assert dst2.controls[0].label == "Cut-In"
    assert dst2.controls[0].options[0].support_variants == (0, 1, 2, 3)
    assert dst2.controls[0].options[1].support_variants == (4,)
    assert 4 in dst2.controls[1].options[0].support_variants
    assert 4 in dst2.controls[2].options[0].support_variants

    # 3. Validation guards reject mismatched dimensions and multi-variant source scenes
    with pytest.raises(ValueError, match="Canvas dimensions must match"):
        merge_singleton_scene_into_manifest(manifest, 2, 0)
    with pytest.raises(ValueError, match="Only 1-variant scenes"):
        merge_singleton_scene_into_manifest(manifest, 0, 1)
