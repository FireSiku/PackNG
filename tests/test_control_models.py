"""Unit tests for control option reordering and placeholder label transitions."""

from __future__ import annotations

from packng.models import (
    BBox,
    ControlGroup,
    TraitOption,
    group_essential_controls,
    invert_toggle_group,
    move_control_section,
    move_toggle_within_section,
    reorder_control_options,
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
