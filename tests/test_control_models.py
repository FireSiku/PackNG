"""Unit tests for control option reordering and placeholder label transitions."""

from __future__ import annotations

from packng.models import BBox, ControlGroup, TraitOption, reorder_control_options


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
