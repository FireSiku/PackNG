"""Unit and headless Qt tests for In-Viewer Packing, progress, and Control Review."""

from __future__ import annotations

import os
import threading
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")
from PySide6.QtCore import QMimeData, QPoint, QSettings, Qt, QUrl  # noqa: E402
from PySide6.QtGui import QDragEnterEvent  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from packng.archive import PackngArchive, pack_inputs, update_manifest  # noqa: E402
from packng.models import (  # noqa: E402
    BBox,
    ControlGroup,
    PackCancelledError,
    PackConfig,
    PackProgress,
    ProgressMonitor,
    TraitOption,
    apply_default_variant_to_controls,
    infer_default_variant_index,
    reorder_control_options,
)
from packng.viewer.app import PackngViewerWindow  # noqa: E402
from packng.viewer.compositor import ArchiveCompositor  # noqa: E402
from packng.viewer.packer_ui import (  # noqa: E402
    ControlReviewDialog,
    PackFolderDialog,
    PackProgressDialog,
    _to_native_path,
)


def _ensure_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        return QApplication([])
    assert isinstance(app, QApplication)
    return app


def test_reorder_control_options_and_apply_default_variant() -> None:
    """Option reordering and default-variant anchoring update IDs and placeholders cleanly."""
    bbox = BBox(0, 0, 16, 16)
    radio = ControlGroup(
        group_id="G00",
        label="Group 1",
        kind="radio",
        options=(
            TraitOption("O00", "Default", (0, 1), bbox),
            TraitOption("O01", "Option 2", (2, 3), bbox),
            TraitOption("O02", "Option 3", (4, 5), bbox),
        ),
    )
    named_radio = ControlGroup(
        group_id="G01",
        label="Bottom Rect",
        kind="radio",
        options=(
            TraitOption("O00", "Red", (0, 2, 4), bbox),
            TraitOption("O01", "Blue", (1, 3, 5), bbox),
        ),
    )
    toggle = ControlGroup(
        group_id="G02",
        label="Yellow Bar",
        kind="toggle",
        options=(
            TraitOption("O00", "Default", (0, 2, 4), bbox),
            TraitOption("O01", "Yellow", (1, 3, 5), bbox),
        ),
    )

    # Generic radio reorder refreshes placeholder labels while renumbering O00..O02
    moved = reorder_control_options(radio, [2, 0, 1])
    assert [opt.option_id for opt in moved.options] == ["O00", "O01", "O02"]
    assert [opt.label for opt in moved.options] == ["Default", "Option 2", "Option 3"]
    assert moved.options[0].support_variants == (4, 5)

    # Named radio reorder preserves custom names verbatim
    moved_named = reorder_control_options(named_radio, [1, 0])
    assert [opt.label for opt in moved_named.options] == ["Blue", "Red"]

    with pytest.raises(ValueError, match="permutation"):
        reorder_control_options(radio, [0, 0, 1])

    # Anchoring default variant 5 sets every group's slot 0 to contain variant 5
    anchored = apply_default_variant_to_controls((radio, named_radio, toggle), 5)
    assert infer_default_variant_index(anchored, 6) == 5
    assert 5 in anchored[0].options[0].support_variants
    assert anchored[1].options[0].label == "Blue"
    assert 5 in anchored[2].options[0].support_variants
    assert anchored[2].options[0].option_id == "O00"


def test_pack_inputs_emits_dual_progress_and_supports_cancellation(
    combinatorial_dataset: Path, outputs_root: Path
) -> None:
    """pack_inputs emits monotonic dual-bar progress and honors cooperative cancel."""
    events: list[PackProgress] = []
    out_ok = outputs_root / "progress_verified.packng"
    monitor = ProgressMonitor(on_progress=events.append)

    stats = pack_inputs(
        [combinatorial_dataset],
        out_ok,
        PackConfig(compression_level=3, verify_after_pack=True),
        monitor=monitor,
    )
    assert stats.variant_count == 12
    assert len(events) >= 5
    overall_vals = [ev.overall_done for ev in events]
    assert overall_vals == sorted(overall_vals)
    assert overall_vals[-1] == 1000
    phases = {ev.phase for ev in events}
    assert "Discovering Images" in phases
    assert "Encoding Scenes" in phases
    assert "Verifying SHA-256 Integrity" in phases

    # Cooperative cancellation cleans up temporary archive cleanly
    cancel_evt = threading.Event()
    out_cancel = outputs_root / "progress_cancelled.packng"

    def _cancel_midway(ev: PackProgress) -> None:
        if ev.overall_done >= 30:
            cancel_evt.set()

    with pytest.raises(PackCancelledError):
        pack_inputs(
            [combinatorial_dataset],
            out_cancel,
            PackConfig(compression_level=3),
            monitor=ProgressMonitor(
                on_progress=_cancel_midway, cancel_event=cancel_evt
            ),
        )
    assert not out_cancel.exists()
    assert not out_cancel.with_suffix(".packng.tmp").exists()


def test_pack_folder_dialog_cli_parity_and_codec_switching(
    combinatorial_dataset: Path, outputs_root: Path
) -> None:
    """PackFolderDialog exposes CLI options, auto-fills output path, and switches codecs."""
    _ensure_qapp()
    ini_path = outputs_root / "pack_dialog_settings.ini"
    settings = QSettings(str(ini_path), QSettings.Format.IniFormat)
    dlg = PackFolderDialog(
        initial_folder=combinatorial_dataset, settings=settings
    )
    try:
        assert dlg.input_folder == combinatorial_dataset.resolve()
        assert dlg.output_archive_path.name == f"{combinatorial_dataset.name}.packng"
        assert dlg.open_review_after is True
        assert "&&" in dlg._review_after_chk.text()
        assert "/" not in dlg._input_edit.text() or os.sep == "/"
        assert "/" not in dlg._output_edit.text() or os.sep == "/"
        assert _to_native_path("F:/Projects/PackNG/test.packng") == (
            "F:\\Projects\\PackNG\\test.packng"
            if os.sep == "\\"
            else "F:/Projects/PackNG/test.packng"
        )

        # Advanced section starts collapsed; Layer Codec is visible above the fold
        # while Compression Level remains inside Advanced Settings.
        assert dlg._advanced_panel.isHidden() is True
        assert dlg._codec_combo.isHidden() is False
        assert dlg._advanced_panel.isAncestorOf(dlg._codec_combo) is False
        assert dlg._advanced_panel.isAncestorOf(dlg._level_spin) is True
        assert dlg._split_subfolders_chk.text() == (
            "Force input subfolders into separate packages"
        )
        assert dlg._advanced_toggle_btn.text().startswith(">")
        dlg._advanced_toggle_btn.setChecked(True)
        assert dlg._advanced_panel.isHidden() is False
        assert dlg._advanced_toggle_btn.text().startswith("v")

        # RAM budget steps by 256 MiB (including Left/Right keys) and snaps typed values
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QKeyEvent

        assert dlg._ram_spin.singleStep() == 256
        assert dlg._ram_spin.minimum() == 256
        dlg._ram_spin.setValue(1000)
        dlg._ram_spin.editingFinished.emit()
        assert dlg._ram_spin.value() == 1024

        dlg._ram_spin.setValue(383)
        dlg._ram_spin.snap_value()
        assert dlg._ram_spin.value() == 256

        dlg._ram_spin.setValue(384)
        dlg._ram_spin.snap_value()
        assert dlg._ram_spin.value() == 512

        dlg._ram_spin.setValue(4096)
        dlg._ram_spin.keyPressEvent(
            QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Left, Qt.KeyboardModifier.NoModifier)
        )
        assert dlg._ram_spin.value() == 3840
        dlg._ram_spin.keyPressEvent(
            QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Right, Qt.KeyboardModifier.NoModifier)
        )
        assert dlg._ram_spin.value() == 4096

        # Typed unsnapped value still snaps inside build_config()
        dlg._ram_spin.setValue(4000)
        assert dlg.build_config().ram_budget_bytes == 4096 * 1024 * 1024
        dlg._ram_spin.setValue(4096)

        default_cfg = dlg.build_config()
        assert default_cfg.codec == "zstd-filtered"
        assert default_cfg.compression_level == 16
        assert default_cfg.ram_budget_bytes == 4096 * 1024 * 1024
        assert default_cfg.dedupe_exact is True
        assert default_cfg.dedupe_lower_res is True
        assert default_cfg.dedupe_lossy_reencodes is True
        assert default_cfg.auto_split_scenes is True
        assert default_cfg.split_subfolders is False
        assert default_cfg.split_packages is False
        assert default_cfg.scene_diff_threshold == pytest.approx(0.95)
        assert default_cfg.scene_edge_threshold == pytest.approx(0.45)

        # Switching to PNG adjusts level range and default cleanly
        dlg._codec_combo.setCurrentIndex(1)
        assert dlg._level_spin.maximum() == 9
        assert dlg._level_spin.value() == 6

        # Switching to JPEG XL Lossless adjusts level range and default cleanly
        dlg._codec_combo.setCurrentIndex(2)
        assert dlg._level_spin.minimum() == 1
        assert dlg._level_spin.maximum() == 9
        assert dlg._level_spin.value() == 7
        assert dlg.build_config().codec == "jxl-lossless"
        assert dlg.build_config().compression_level == 7

        # Switch back to PNG for custom config check
        dlg._codec_combo.setCurrentIndex(1)

        # Disabling auto-split disables threshold spinboxes
        dlg._auto_split_chk.setChecked(False)
        assert dlg._diff_thr_spin.isEnabled() is False
        assert dlg._edge_thr_spin.isEnabled() is False

        dlg._split_subfolders_chk.setChecked(True)
        dlg._split_packages_chk.setChecked(True)
        dlg._dedupe_lower_res_chk.setChecked(False)
        dlg._ram_spin.setValue(256)
        dlg._temp_dir_edit.setText(str(outputs_root))

        custom_cfg = dlg.build_config()
        assert custom_cfg.codec == "png"
        assert custom_cfg.compression_level == 6
        assert custom_cfg.auto_split_scenes is False
        assert custom_cfg.split_subfolders is True
        assert custom_cfg.split_packages is True
        assert custom_cfg.dedupe_lower_res is False
        assert custom_cfg.ram_budget_bytes == 256 * 1024 * 1024
        assert custom_cfg.temp_dir == str(outputs_root)
    finally:
        dlg.close()


def test_pack_progress_dialog_runs_worker_and_updates_dual_bars(
    combinatorial_dataset: Path, outputs_root: Path
) -> None:
    """PackProgressDialog drives PackWorker and updates overall and step bars."""
    app = _ensure_qapp()
    out_arc = outputs_root / "viewer_packed_combo.packng"
    cfg = PackConfig(compression_level=3, min_shared_savings=64)

    dlg = PackProgressDialog(combinatorial_dataset, out_arc, cfg)
    try:
        # Pump Qt events until the background QThread signals completion
        while dlg._worker.isRunning():
            app.processEvents()
            dlg._worker.wait(20)
        app.processEvents()

        assert dlg.was_cancelled is False
        assert dlg.error_message is None
        assert dlg.stats is not None
        assert dlg.stats.variant_count == 12
        assert dlg._overall_bar.value() == 1000
        assert out_arc.is_file()
    finally:
        dlg.close()


def test_control_review_dialog_starts_on_groups_rename_reorder_and_discard(
    combinatorial_dataset: Path, outputs_root: Path
) -> None:
    """ControlReviewDialog opens directly on group 1, renames/reorders options, and supports discard."""
    _ensure_qapp()
    arc_path = outputs_root / "review_wizard_combo.packng"
    pack_inputs(
        [combinatorial_dataset],
        arc_path,
        PackConfig(compression_level=3, min_shared_savings=64),
    )

    with PackngArchive(arc_path) as arc:
        comp = ArchiveCompositor(arc, composite_cache_mb=32)
        orig_manifest = comp.manifest
        dlg = ControlReviewDialog(comp, initial_scene_idx=0)
        try:
            # Opens directly on the first essential control group (no Set Default page)
            assert dlg.current_step_index == 0
            assert dlg._group_name_edit is not None
            assert len(dlg._option_edits) >= 2
            dlg._group_name_edit.setText("Renamed Trait Axis")
            dlg._option_edits[0].setText("Primary State")
            dlg._reorder_current_option(0, 1)

            ess, _ = comp.ordered_controls(0)
            assert dlg.modified is True
            assert ess[0].label == "Renamed Trait Axis"
            assert ess[0].options[1].label == "Primary State"

            # Stepping forward advances directly to group 2
            dlg._on_next()
            assert dlg.current_step_index == 1

            # Discarding restores the exact original manifest
            dlg._on_discard_and_close()
            assert dlg.modified is False
            assert comp.manifest == orig_manifest
        finally:
            dlg.close()

        # Re-open, rename, and save via Skip Remaining & Save
        dlg2 = ControlReviewDialog(comp, initial_scene_idx=0)
        try:
            assert dlg2.current_step_index == 0
            assert dlg2._group_name_edit is not None
            dlg2._group_name_edit.setText("Saved Group Name")
            dlg2._on_save_and_close()
            assert dlg2.modified is True
            ess2, _ = comp.ordered_controls(0)
            assert ess2[0].label == "Saved Group Name"
        finally:
            dlg2.close()


def test_review_preview_tooltips_are_explicitly_styled_and_scoped(
    combinatorial_dataset: Path, outputs_root: Path
) -> None:
    """Preview card stylesheets are scoped by objectName so QToolTip renders cleanly."""
    from PySide6.QtWidgets import QFrame, QLabel

    from packng.viewer.app import _DARK_STYLESHEET

    _ensure_qapp()
    assert "QToolTip" in _DARK_STYLESHEET
    assert "color:" in _DARK_STYLESHEET.split("QToolTip", 1)[1].split("}", 1)[0]

    arc_path = outputs_root / "review_tooltip_check.packng"
    pack_inputs(
        [combinatorial_dataset],
        arc_path,
        PackConfig(compression_level=3, min_shared_savings=64),
    )
    with PackngArchive(arc_path) as arc:
        comp = ArchiveCompositor(arc, composite_cache_mb=32)
        dlg = ControlReviewDialog(comp, initial_scene_idx=0)
        try:
            cards = dlg.findChildren(QFrame, "reviewCard")
            thumbs = dlg.findChildren(QLabel, "reviewThumb")
            assert len(cards) >= 2
            assert len(thumbs) >= 2
            for card in cards:
                assert "QFrame#reviewCard" in card.styleSheet()
            for thumb in thumbs:
                assert "QLabel#reviewThumb" in thumb.styleSheet()
                assert thumb.toolTip() == "Click to inspect a larger preview of this option"
        finally:
            dlg.close()


def test_control_review_scene_names_page_and_zero_group_filtering(
    outputs_root: Path,
) -> None:
    """Multi-scene wizard shows one Scene Names page with previews and filters 0-group scenes."""
    import numpy as np
    from PIL import Image
    from PySide6.QtWidgets import QLabel

    _ensure_qapp()
    src_dir = outputs_root / "ds_review_scene_names"
    src_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(777)

    # Scene A (single image, 0 groups)
    solo = rng.integers(0, 256, size=(80, 96, 3), dtype=np.uint8)
    Image.fromarray(solo, mode="RGB").save(src_dir / "solo_frame.png")

    # Scene B (4 combinatorial variants, >= 1 control group)
    base_b = rng.integers(0, 256, size=(96, 96, 3), dtype=np.uint8)
    for v_idx in range(4):
        frame = base_b.copy()
        if v_idx & 1:
            frame[8:28, 8:28] = (220, 20, 20)
        if v_idx & 2:
            frame[56:80, 56:80] = (20, 20, 220)
        Image.fromarray(frame, mode="RGB").save(src_dir / f"combo_v{v_idx}.png")

    arc_path = outputs_root / "review_scene_names.packng"
    pack_inputs(
        [src_dir],
        arc_path,
        PackConfig(compression_level=3, min_shared_savings=64),
    )

    with PackngArchive(arc_path) as arc:
        comp = ArchiveCompositor(arc, composite_cache_mb=32)
        assert comp.scene_count() == 2
        reviewable = [
            i for i in range(comp.scene_count()) if comp.ordered_controls(i)[0]
        ]
        zero_grp = [
            i for i in range(comp.scene_count()) if not comp.ordered_controls(i)[0]
        ]
        assert len(reviewable) == 1
        assert len(zero_grp) == 1

        dlg = ControlReviewDialog(comp, initial_scene_idx=0)
        try:
            # Multi-scene archive opens on the single Scene Names overview page
            assert dlg.on_scene_names_page is True
            assert len(dlg._scene_name_edits) == 2
            thumbs = dlg.findChildren(QLabel, "reviewThumb")
            assert len(thumbs) == 2

            # Dropdown includes Scene Names + ONLY scenes that have control groups
            combo_datas = [
                dlg._scene_combo.itemData(i) for i in range(dlg._scene_combo.count())
            ]
            assert combo_datas == [-1, reviewable[0]]
            assert zero_grp[0] not in combo_datas

            # Rename both scenes on the Scene Names page and click Next >
            for sc_idx, edit in dlg._scene_name_edits:
                edit.setText(f"Renamed Scene {sc_idx}")
            dlg._on_next()

            assert dlg.on_scene_names_page is False
            assert dlg.current_scene_index == reviewable[0]
            assert dlg.modified is True
            assert comp.get_scene(zero_grp[0]).label == f"Renamed Scene {zero_grp[0]}"
            assert comp.get_scene(reviewable[0]).label == f"Renamed Scene {reviewable[0]}"

            # Clicking Back from group 0 of the first reviewable scene returns to Scene Names
            dlg._on_back()
            assert dlg.on_scene_names_page is True
        finally:
            dlg.close()


def test_control_review_consolidates_three_toggles_into_paired_3x2_grid(
    outputs_root: Path,
) -> None:
    """Three binary toggles render on one On/Off Toggles page with independent Swap and row Up/Down."""
    import numpy as np
    from PIL import Image
    from PySide6.QtWidgets import QFrame, QLabel

    _ensure_qapp()
    src_dir = outputs_root / "ds_review_three_toggles"
    src_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    base = rng.integers(0, 256, size=(96, 96, 3), dtype=np.uint8)

    # 2 x 2 x 2 = 8 variants -> 3 independent binary toggles
    for mask in range(8):
        frame = base.copy()
        if mask & 1:
            frame[4:24, 4:24] = (230, 30, 30)
        if mask & 2:
            frame[4:24, 68:88] = (30, 220, 30)
        if mask & 4:
            frame[68:88, 36:56] = (30, 30, 230)
        Image.fromarray(frame, mode="RGB").save(src_dir / f"t_{mask:02d}.png")

    arc_path = outputs_root / "review_three_toggles.packng"
    pack_inputs(
        [src_dir],
        arc_path,
        PackConfig(compression_level=3, min_shared_savings=64),
    )

    with PackngArchive(arc_path) as arc:
        comp = ArchiveCompositor(arc, composite_cache_mb=32)
        ess_before, _ = comp.ordered_controls(0)
        assert len(ess_before) == 3
        assert all(g.kind == "toggle" for g in ess_before)

        dlg = ControlReviewDialog(comp, initial_scene_idx=0)
        try:
            assert dlg.on_scene_names_page is False
            assert dlg.current_step_index == 0
            assert "On/Off Toggles" in dlg._step_header_label.text()

            # 3 paired rows, each with exactly 2 preview thumbnails (3x2 grid)
            rows = dlg.findChildren(QFrame, "reviewToggleRow")
            assert len(rows) == 3
            for row in rows:
                assert len(row.findChildren(QLabel, "reviewThumb")) == 2

            assert len(dlg._toggle_row_edits) == 3
            gid0, gid1, gid2 = (gid for gid, _ in dlg._toggle_row_edits)
            dlg._toggle_row_edits[0][1].setText("Red Corner")
            dlg._toggle_row_edits[1][1].setText("Green Corner")
            dlg._toggle_row_edits[2][1].setText("Blue Bottom")

            # Swapping OFF/ON on toggle #2 affects ONLY toggle #2
            before_map = {g.group_id: g for g in comp.ordered_controls(0)[0]}
            dlg._invert_toggle_by_id(gid1)
            after_inv = {g.group_id: g for g in comp.ordered_controls(0)[0]}
            assert (
                after_inv[gid1].options[0].support_variants
                == before_map[gid1].options[1].support_variants
            )
            assert (
                after_inv[gid0].options[0].support_variants
                == before_map[gid0].options[0].support_variants
            )
            assert (
                after_inv[gid2].options[0].support_variants
                == before_map[gid2].options[0].support_variants
            )
            assert after_inv[gid1].options[1].label == "Green Corner"

            # Moving toggle #2 Up moves its entire paired row to row 0
            dlg._move_toggle_row(gid1, -1)
            ess_moved, _ = comp.ordered_controls(0)
            assert [g.group_id for g in ess_moved] == [gid1, gid0, gid2]
            assert [gid for gid, _ in dlg._toggle_row_edits] == [gid1, gid0, gid2]
        finally:
            dlg.close()


def test_viewer_window_exposes_pack_actions_and_accepts_folder_drag(
    combinatorial_dataset: Path, outputs_root: Path
) -> None:
    """PackngViewerWindow enables Review Labels after load and accepts dropped folders."""
    _ensure_qapp()
    arc_path = outputs_root / "viewer_drag_folder_check.packng"
    pack_inputs([combinatorial_dataset], arc_path, PackConfig(compression_level=3))

    win = PackngViewerWindow(initial_archive=None, prompt_association=False)
    try:
        assert win._review_labels_btn.isEnabled() is False
        assert win._act_review_controls.isEnabled() is False

        # Verify dragging a directory is accepted by dragEnterEvent
        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(combinatorial_dataset))])
        ev = QDragEnterEvent(
            QPoint(10, 10),
            Qt.DropAction.CopyAction,
            mime,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        win.dragEnterEvent(ev)
        assert ev.isAccepted() is True

        # Opening an archive enables Review Labels
        win.open_archive(arc_path, use_async=False)
        assert win._review_labels_btn.isEnabled() is True
        assert win._act_review_controls.isEnabled() is True
    finally:
        win.close()


def test_viewer_opens_directly_on_anchored_default_variant(
    combinatorial_dataset: Path, outputs_root: Path
) -> None:
    """Reopening an archive after anchoring a default variant displays that variant."""
    _ensure_qapp()
    arc_path = outputs_root / "viewer_anchored_default.packng"
    pack_inputs(
        [combinatorial_dataset],
        arc_path,
        PackConfig(compression_level=3, min_shared_savings=64),
    )

    with PackngArchive(arc_path) as arc:
        comp = ArchiveCompositor(arc, composite_cache_mb=32)
        anchored = apply_default_variant_to_controls(comp.get_scene(0).controls, 7)
        updated_manifest = comp.update_scene_labels(0, anchored)
    update_manifest(arc_path, updated_manifest)

    win = PackngViewerWindow(initial_archive=arc_path, prompt_association=False)
    try:
        assert win._variant_idx == 7
        assert win._last_state is not None
        assert win._last_state.variant_index == 7
    finally:
        win.close()


def test_progress_messages_unified_and_determinate_during_factorization(
    combinatorial_dataset: Path, outputs_root: Path
) -> None:
    """Factorizing and encoding use unified Scene prefixes and determinate step bars."""
    _ensure_qapp()
    events: list[PackProgress] = []
    out_arc = outputs_root / "progress_unified_format.packng"
    pack_inputs(
        [combinatorial_dataset],
        out_arc,
        PackConfig(compression_level=3, verify_after_pack=True),
        monitor=ProgressMonitor(on_progress=events.append),
    )

    # Overall progress is strictly non-decreasing and finishes at 1000
    overall_vals = [ev.overall_done for ev in events]
    assert overall_vals == sorted(overall_vals)
    assert overall_vals[-1] == 1000

    # No indeterminate marquee bars after initial Discovering Images
    post_discover = [ev for ev in events if ev.phase != "Discovering Images"]
    assert post_discover
    assert all(ev.step_total > 0 for ev in post_discover)

    fact_events = [
        ev for ev in events if ": Factorizing " in ev.message and ev.phase == "Encoding Scenes"
    ]
    enc_events = [
        ev for ev in events if ": Encoding layer " in ev.message and ev.phase == "Encoding Scenes"
    ]
    assert len(fact_events) >= 2
    assert len(enc_events) >= 2
    assert all(ev.message.startswith("Scene 1/1 (") for ev in fact_events)
    assert all(ev.message.startswith("Scene 1/1 (") for ev in enc_events)
    assert all(ev.step_is_percent is True and ev.step_total == 100 for ev in fact_events)
    assert [ev.step_done for ev in fact_events] == sorted(
        ev.step_done for ev in fact_events
    )
    assert all(ev.step_is_percent is False for ev in enc_events)

    # Verify PackProgressDialog switches step bar format cleanly based on step_is_percent
    dlg = PackProgressDialog.__new__(PackProgressDialog)
    from PySide6.QtWidgets import QLabel, QProgressBar

    QDialog_init = PackProgressDialog.__mro__[1].__init__
    QDialog_init(dlg)
    dlg._overall_bar = QProgressBar(dlg)
    dlg._step_phase_label = QLabel(dlg)
    dlg._step_detail_label = QLabel(dlg)
    dlg._step_bar = QProgressBar(dlg)
    try:
        dlg.apply_progress(fact_events[0])
        assert dlg._step_bar.format() == "%p%"
        assert dlg._step_bar.maximum() == 100
        dlg.apply_progress(enc_events[0])
        assert dlg._step_bar.format() == "%v / %m (%p%)"
    finally:
        dlg.close()


def test_multi_scene_progress_smooth_scanning_clustering_and_small_scenes(
    outputs_root: Path,
) -> None:
    """Multi-scene packing reports per-image scan/cluster and per-scene small-scene progress."""
    import numpy as np
    from PIL import Image

    src_dir = outputs_root / "ds_progress_multiscene"
    src_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(12345)

    # Create 4 distinct 2-image small scenes + 1 distinct 4-image large scene (12 images, 1 res)
    for sc in range(4):
        base = rng.integers(0, 256, size=(96, 96, 3), dtype=np.uint8)
        Image.fromarray(base, mode="RGB").save(src_dir / f"small_{sc:02d}_a.png")
        alt = base.copy()
        alt[10:26, 10:26] = (sc * 60 + 20) % 256
        Image.fromarray(alt, mode="RGB").save(src_dir / f"small_{sc:02d}_b.png")

    large_base = rng.integers(0, 256, size=(96, 96, 3), dtype=np.uint8)
    for v_idx in range(4):
        frame = large_base.copy()
        if v_idx & 1:
            frame[8:28, 8:28] = (200, 30, 30)
        if v_idx & 2:
            frame[60:84, 60:84] = (30, 30, 200)
        Image.fromarray(frame, mode="RGB").save(src_dir / f"large_00_v{v_idx}.png")

    for label, dedupe_on in (("dedupe_on", True), ("dedupe_off", False)):
        events: list[PackProgress] = []
        out_arc = outputs_root / f"progress_multiscene_{label}.packng"
        cfg = PackConfig(
            compression_level=3,
            verify_after_pack=True,
            max_workers=4,
            dedupe_exact=dedupe_on,
            dedupe_lower_res=dedupe_on,
            dedupe_lossy_reencodes=dedupe_on,
        )
        stats = pack_inputs(
            [src_dir],
            out_arc,
            cfg,
            monitor=ProgressMonitor(on_progress=events.append),
        )
        assert stats.scene_count == 5
        assert stats.variant_count == 12

        overall_vals = [ev.overall_done for ev in events]
        assert overall_vals == sorted(overall_vals)
        assert overall_vals[-1] == 1000

        post_discover = [ev for ev in events if ev.phase != "Discovering Images"]
        assert all(ev.step_total > 0 for ev in post_discover)

        # Clustering is measured in images (12), not resolution buckets (1)
        cluster_evs = [ev for ev in events if ev.phase == "Partitioning Scenes"]
        assert cluster_evs
        assert all(ev.step_total == 12 for ev in cluster_evs)

        # Split scenes report Preparing Scenes progress
        prep_evs = [ev for ev in events if ev.phase == "Preparing Scenes"]
        assert len(prep_evs) >= 2

        # Parallel small scenes tick one by one (1, 2, 3, 4) rather than batch-jumping
        small_done_vals = [
            ev.step_done
            for ev in events
            if ev.phase == "Encoding Scenes" and "Small scene (" in ev.message
        ]
        assert small_done_vals == [1, 2, 3, 4]

        # Large scene uses unified prefix for both factorizing and encoding
        assert any(
            ev.message.startswith("Scene 5/5 (") and ": Factorizing 4 variants" in ev.message
            for ev in events
        )
        assert any(
            ev.message.startswith("Scene 5/5 (") and ": Encoding layer " in ev.message
            for ev in events
        )


def test_pack_progress_dialog_split_packages_creates_named_archives(
    outputs_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PackProgressDialog with split_packages=True writes separate verified archives."""
    import numpy as np
    from PIL import Image

    from packng import archive as archive_mod

    monkeypatch.setattr(archive_mod, "notify_file_updated", lambda _p: None)
    app = _ensure_qapp()

    src_dir = outputs_root / "ds_ui_split_packages"
    out_dir = outputs_root / "ui_split_packages_out"
    src_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7711)

    for rel_a, rel_b, size in (
        ("FolderBlue/01.png", "FolderBlue/02.png", (64, 64)),
        ("artist_green_01.png", "artist_green_02.png", (72, 64)),
        ("01.png", "02.png", (80, 64)),
    ):
        w, h = size
        base = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        alt = base.copy()
        alt[8:24, 8:24] = (20, 220, 90)
        for rel, arr in ((rel_a, base), (rel_b, alt)):
            dst = src_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(arr, mode="RGB").save(dst)

    cfg = PackConfig(
        compression_level=3,
        split_packages=True,
        verify_after_pack=True,
    )
    dlg = PackProgressDialog(src_dir, out_dir / "MyBundle.packng", cfg)
    try:
        while dlg._worker.isRunning():
            app.processEvents()
            dlg._worker.wait(20)
        app.processEvents()

        assert dlg.was_cancelled is False
        assert dlg.error_message is None
        assert dlg.stats is not None
        assert dlg._overall_bar.value() == 1000
        names = sorted(Path(p).name for p in dlg.stats.output_paths)
        assert names == ["FolderBlue.packng", "MyBundle.packng", "artist_green.packng"]
        for pkg_str in dlg.stats.output_paths:
            pkg = Path(pkg_str)
            assert pkg.is_file()
            assert pkg.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
            with PackngArchive(pkg) as arc:
                assert arc.verify_all() == 2
    finally:
        dlg.close()
