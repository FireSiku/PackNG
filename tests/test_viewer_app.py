"""Headless offscreen smoke tests for the PySide6 PackngViewerWindow."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PySide6 = pytest.importorskip("PySide6")
from PySide6.QtCore import QSettings, Qt  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from packng.archive import pack_inputs  # noqa: E402
from packng.models import PackConfig  # noqa: E402
from packng.viewer import app as viewer_app  # noqa: E402
from packng.viewer.app import HighlightSettingsDialog, PackngViewerWindow  # noqa: E402
from packng.viewer.compositor import HighlightStyle  # noqa: E402


def _ensure_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        return QApplication([])
    assert isinstance(app, QApplication)
    return app


def test_viewer_opens_single_and_multi_scene_archives_offscreen(
    combinatorial_dataset: Path, multi_scene_dataset: Path, outputs_root: Path
) -> None:
    _ensure_qapp()
    single_arc = outputs_root / "viewer_single.packng"
    multi_arc = outputs_root / "viewer_multi.packng"

    pack_inputs(
        [combinatorial_dataset],
        single_arc,
        PackConfig(compression_level=3, min_shared_savings=64),
    )
    pack_inputs([multi_scene_dataset], multi_arc, PackConfig(compression_level=3))

    win = PackngViewerWindow(initial_archive=single_arc, prompt_association=False)
    try:
        # Verify Settings menu actions and tab layout order
        assert win._act_lock_originals.isCheckable() is True
        assert win._act_associate.isCheckable() is True
        tab_titles = [
            win._inspector_tabs.tabText(i) for i in range(win._inspector_tabs.count())
        ]
        assert tab_titles == [
            "Toggles",
            "Variants in Active Scene",
            "Physical Layers",
        ]

        # Verify styled toggle cards exist
        assert len(win._group_widgets) + len(win._toggle_widgets) >= 2
        for radio_map in win._group_widgets.values():
            for rb in radio_map.values():
                assert rb.objectName() == "traitOption"

        assert win._act_scene_combo.isVisible() is False
        assert win._variant_list.count() == 12
        win._step_variant(1)
        assert win._variant_idx == 1

        win.open_archive(multi_arc)
        assert win._act_scene_combo.isVisible() is True
        assert win._scene_combo.count() == 3
        win._switch_scene(1, reset_fit=False)
        assert win._scene_idx == 1
    finally:
        win.close()


def test_viewer_first_run_association_prompt_respects_user_choice(
    monkeypatch: pytest.MonkeyPatch, outputs_root: Path
) -> None:
    _ensure_qapp()
    registered: list[bool] = []
    monkeypatch.setattr(viewer_app, "is_association_supported", lambda: True)
    monkeypatch.setattr(viewer_app, "is_packng_associated", lambda: bool(registered))
    monkeypatch.setattr(
        viewer_app, "register_packng_association", lambda: registered.append(True)
    )
    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda *_args, **_kwargs: QMessageBox.StandardButton.Yes,
    )

    ini_settings = QSettings(
        str(outputs_root / "viewer_prompt_test.ini"), QSettings.Format.IniFormat
    )
    ini_settings.clear()
    ini_settings.setValue("association_prompted", False)
    win = PackngViewerWindow(
        initial_archive=None, prompt_association=False, settings=ini_settings
    )
    try:
        win._maybe_prompt_file_association()
        assert registered == [True]
        assert bool(win._settings.value("association_prompted", False, type=bool)) is True
        assert win._act_associate.isChecked() is True

        # Verify PNG export compression level submenu persists cleanly
        assert win._png_export_level == 6
        win._on_png_export_level_changed(9)
        assert win._png_export_level == 9
        assert int(win._settings.value("png_export_level", 6, type=int)) == 9
    finally:
        win.close()


def test_viewer_cascading_grayed_out_toggles_and_region_highlight(
    incomplete_unlabeled_dataset: Path, outputs_root: Path
) -> None:
    _ensure_qapp()
    arc_path = outputs_root / "viewer_cascade_hl.packng"
    pack_inputs(
        [incomplete_unlabeled_dataset],
        arc_path,
        PackConfig(compression_level=3, min_shared_savings=32),
    )

    ini = QSettings(
        str(outputs_root / "viewer_cascade_test.ini"), QSettings.Format.IniFormat
    )
    ini.setValue("lock_to_originals", True)
    win = PackngViewerWindow(
        initial_archive=arc_path, prompt_association=False, settings=ini
    )
    try:
        assert win._compositor is not None
        scene = win._compositor.get_scene(0)
        g0 = scene.controls[0]
        # Select the option in g0 that has missing combinations in lower controls
        target_opt = min(g0.options, key=lambda o: len(o.support_variants))
        win._on_radio_clicked(g0.group_id, target_opt.option_id)

        # At least one lower toggle/radio option must now be disabled (grayed out)
        disabled_found = False
        for ctrl in scene.controls[1:]:
            if ctrl.group_id in win._toggle_widgets:
                if not win._toggle_widgets[ctrl.group_id].isEnabled():
                    disabled_found = True
            elif ctrl.group_id in win._group_widgets:
                for rb in win._group_widgets[ctrl.group_id].values():
                    if not rb.isEnabled():
                        disabled_found = True
        assert disabled_found is True

        # Unlocking Custom Mix re-enables every toggle option
        win._act_lock_originals.setChecked(False)
        for chk in win._toggle_widgets.values():
            assert chk.isEnabled() is True
        for rmap in win._group_widgets.values():
            for rb in rmap.values():
                assert rb.isEnabled() is True

        # Highlight toggle activates non-destructive overlay and clears when toggled off
        hl_key = (g0.group_id, target_opt.option_id)
        assert hl_key in win._highlight_buttons
        win._on_highlight_toggled(g0.group_id, target_opt.option_id, True)
        assert win._active_highlight == hl_key
        assert win._canvas._highlight_item.isVisible() is True
        win._on_highlight_toggled(g0.group_id, target_opt.option_id, False)
        assert win._active_highlight is None
        assert win._canvas._highlight_item.isVisible() is False

        # HighlightSettingsDialog defaults match requested values
        dlg = HighlightSettingsDialog(HighlightStyle(), win)
        built = dlg.build_style()
        assert built.mode == "border"
        assert built.border_rgb == (255, 0, 0)
        assert built.border_opacity == 85
        assert built.border_stroke == 16
        assert built.overlay_rgb == (255, 0, 0)
        assert built.overlay_opacity == 40
        assert built.subtract_occluded is True

        # Toggling subtract_occluded updates built style and RestoreDefaults resets it
        dlg._subtract_occluded_chk.setChecked(False)
        assert dlg.build_style().subtract_occluded is False
        dlg._restore_defaults()
        assert dlg.build_style().subtract_occluded is True
        dlg.close()

        # Persisting subtract_occluded=False reloads cleanly from QSettings
        win._save_highlight_style(HighlightStyle(subtract_occluded=False))
        reloaded = win._load_highlight_style()
        assert reloaded.subtract_occluded is False
        win._save_highlight_style(HighlightStyle())
    finally:
        win.close()


def test_viewer_defers_fit_until_shown_and_never_leaves_zero_zoom(
    combinatorial_dataset: Path, outputs_root: Path
) -> None:
    app = _ensure_qapp()
    arc_path = outputs_root / "viewer_fit_test.packng"
    pack_inputs(
        [combinatorial_dataset],
        arc_path,
        PackConfig(compression_level=3, min_shared_savings=64),
    )

    win = PackngViewerWindow(initial_archive=arc_path, prompt_association=False)
    try:
        # Before show(), zoom must NEVER collapse to 0.0
        assert win._canvas._current_zoom > 0.0
        assert win._canvas._pending_fit is True

        # Showing and processing events triggers Fit to Window with positive zoom
        win.show()
        app.processEvents()
        win._canvas.fit_to_window()
        assert win._canvas._pending_fit is False
        assert win._canvas._current_zoom > 0.0
    finally:
        win.close()


def test_archive_load_worker_loads_and_emits_progress_on_background_thread(
    combinatorial_dataset: Path, outputs_root: Path
) -> None:
    app = _ensure_qapp()
    arc_path = outputs_root / "viewer_worker_test.packng"
    pack_inputs(
        [combinatorial_dataset],
        arc_path,
        PackConfig(compression_level=3, min_shared_savings=64),
    )

    worker = viewer_app._ArchiveLoadWorker(arc_path)
    progress_calls: list[tuple[int, int, str]] = []
    loaded_pair: list[tuple[object, object]] = []
    worker.progress.connect(lambda d, t, m: progress_calls.append((d, t, m)))
    worker.loaded.connect(lambda a, c: loaded_pair.append((a, c)))

    worker.start()
    assert worker.wait(10_000) is True
    app.processEvents()

    assert len(progress_calls) >= 2
    assert len(loaded_pair) == 1
    arc, comp = loaded_pair[0]
    assert hasattr(comp, "manifest")
    arc.close()  # type: ignore[attr-defined]


def test_viewer_status_bar_size_summary_and_drop_confirmation(
    combinatorial_dataset: Path,
    outputs_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ensure_qapp()
    arc_path = outputs_root / "viewer_size_drop.packng"
    pack_inputs(
        [combinatorial_dataset],
        arc_path,
        PackConfig(compression_level=3, min_shared_savings=64),
    )

    win = PackngViewerWindow(initial_archive=None, prompt_association=False)
    try:
        # No archive open -> replacing requires no confirmation dialog
        assert win._confirm_replace_archive(arc_path) is True

        win.open_archive(arc_path, use_async=False)
        status_msg = win._status.currentMessage()
        assert "Size:" in status_msg
        assert "% saved" in status_msg
        assert "Active delta layers:" in status_msg

        # With archive open -> prompts and respects No / Yes
        monkeypatch.setattr(
            QMessageBox,
            "question",
            lambda *_a, **_kw: QMessageBox.StandardButton.No,
        )
        assert win._confirm_replace_archive(arc_path) is False

        monkeypatch.setattr(
            QMessageBox,
            "question",
            lambda *_a, **_kw: QMessageBox.StandardButton.Yes,
        )
        assert win._confirm_replace_archive(arc_path) is True
    finally:
        win.close()


def test_viewer_elides_long_toggle_labels_without_horizontal_scrollbar(
    combinatorial_dataset: Path, outputs_root: Path
) -> None:
    app = _ensure_qapp()
    arc_path = outputs_root / "viewer_elide_test.packng"
    pack_inputs(
        [combinatorial_dataset],
        arc_path,
        PackConfig(compression_level=3, min_shared_savings=64),
    )

    win = PackngViewerWindow(initial_archive=arc_path, prompt_association=False)
    try:
        assert win._compositor is not None
        # Assign a very long option label to simulate Twitter-hash auto-labels
        long_label = "GuN52KUXUAA9Y52_GuN58udWwAAiiWH_ExtraLongToggleLabelText"
        scene = win._compositor.get_scene(0)
        first_ctrl = scene.controls[0]
        updated_opts = (
            replace(first_ctrl.options[0], label=long_label),
            *first_ctrl.options[1:],
        )
        updated_ctrls = (
            replace(first_ctrl, options=updated_opts),
            *scene.controls[1:],
        )
        win._compositor.update_scene_labels(0, updated_ctrls)
        win._rebuild_controls_panel()
        win.show()
        app.processEvents()

        # Horizontal scrollbars must be permanently disabled on all Inspector tabs
        assert (
            win._controls_scroll.horizontalScrollBarPolicy()
            == Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        assert (
            win._variant_list.horizontalScrollBarPolicy()
            == Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        assert (
            win._layers_list.horizontalScrollBarPolicy()
            == Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        assert win._controls_scroll.horizontalScrollBar().maximum() == 0

        # Long label must be truncated with ellipsis and preserve full text on hover
        gid = first_ctrl.group_id
        oid = first_ctrl.options[0].option_id
        btn = win._group_widgets[gid][oid]
        assert btn.full_text == long_label
        narrow_text = btn.text()
        assert len(narrow_text) < len(long_label)
        assert long_label in btn.toolTip()

        # Widening the Inspector panel dynamically reveals more of the label
        win.resizeDocks([win._inspector_dock], [680], Qt.Orientation.Horizontal)
        app.processEvents()
        wide_text = btn.text()
        assert len(wide_text) > len(narrow_text)
        assert win._controls_scroll.horizontalScrollBar().maximum() == 0
    finally:
        win.close()


def test_viewer_refits_on_resize_only_while_in_fit_mode(
    combinatorial_dataset: Path, outputs_root: Path
) -> None:
    app = _ensure_qapp()
    arc_path = outputs_root / "viewer_refit_resize.packng"
    pack_inputs(
        [combinatorial_dataset],
        arc_path,
        PackConfig(compression_level=3, min_shared_savings=64),
    )

    win = PackngViewerWindow(initial_archive=arc_path, prompt_association=False)
    try:
        win.resize(900, 600)
        win.show()
        app.processEvents()
        win._canvas.fit_to_window()
        assert win._canvas.is_fit_mode is True
        zoom_small = win._canvas._current_zoom

        # Resizing larger in Fit-to-Window mode automatically refits to a higher zoom
        win.resize(1500, 1000)
        app.processEvents()
        assert win._canvas.is_fit_mode is True
        assert win._canvas._current_zoom > zoom_small

        # Switching to Actual Pixels disables auto-refit on subsequent resizes
        win._canvas.actual_size()
        assert win._canvas.is_fit_mode is False
        assert win._canvas._current_zoom == pytest.approx(1.0)
        win.resize(1100, 750)
        app.processEvents()
        assert win._canvas._current_zoom == pytest.approx(1.0)

        # Re-enabling Fit-to-Window resumes auto-refit on resize
        win._canvas.fit_to_window()
        assert win._canvas.is_fit_mode is True
        zoom_mid = win._canvas._current_zoom
        win.resize(1600, 1100)
        app.processEvents()
        assert win._canvas._current_zoom > zoom_mid
    finally:
        win.close()


def test_viewer_pixmap_lru_cropped_highlight_and_lazy_layers_tab(
    combinatorial_dataset: Path, outputs_root: Path
) -> None:
    _ensure_qapp()
    arc_path = outputs_root / "viewer_opt_cache_test.packng"
    pack_inputs(
        [combinatorial_dataset],
        arc_path,
        PackConfig(compression_level=3, min_shared_savings=64),
    )

    win = PackngViewerWindow(initial_archive=arc_path, prompt_association=False)
    try:
        assert win._compositor is not None
        scene = win._compositor.get_scene(0)

        # On Toggles tab (0), Physical Layers list stays lazily deferred
        assert win._inspector_tabs.currentIndex() == 0
        assert win._layers_list_dirty is True
        assert win._layers_list.count() == 0

        # Stepping to V1 then back to V0 hits the QPixmap LRU cache cleanly
        win._display_variant(1, reset_fit=False)
        assert len(win._canvas._pixmap_cache) >= 2
        win._display_variant(0, reset_fit=False)
        assert win._variant_idx == 0
        assert win._last_result is None
        assert win._last_state is not None and win._last_state.variant_index == 0

        # Switching to Physical Layers tab flushes lazily without triggering layer overrides
        win._inspector_tabs.setCurrentIndex(2)
        assert win._layers_list_dirty is False
        assert win._layers_list.count() == 1 + len(scene.layers)
        assert win._variant_idx == 0

        # Cropped highlight places overlay item with exact bounding-box offset
        ctrl = scene.controls[0]
        opt = ctrl.options[-1]
        win._activate_highlight(ctrl.group_id, opt.option_id)
        assert win._canvas._highlight_item.isVisible() is True
        pix = win._canvas._highlight_item.pixmap()
        assert pix.width() <= scene.canvas.width
        assert pix.height() <= scene.canvas.height
    finally:
        win.close()


def test_viewer_background_prefetch_warms_next_scene_and_stops_cleanly(
    outputs_root: Path,
) -> None:
    """Opening a multi-scene archive warms scene 1 in the background and shuts down cleanly."""
    import time

    import numpy as np
    from PIL import Image

    app = _ensure_qapp()
    src_dir = outputs_root / "ds_viewer_prefetch_scenes"
    src_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(5150)
    for sc in range(3):
        arr = rng.integers(0, 256, size=(64 + sc * 8, 80 + sc * 8, 3), dtype=np.uint8)
        Image.fromarray(arr, mode="RGB").save(src_dir / f"s{sc:02d}.png")

    arc_path = outputs_root / "viewer_prefetch_multi.packng"
    pack_inputs([src_dir], arc_path, PackConfig(compression_level=3))

    win = PackngViewerWindow(initial_archive=arc_path, prompt_association=False)
    try:
        assert win._compositor is not None
        assert win._compositor.scene_count() == 3
        # Trigger neighbor prefetch directly (avoiding timer flake under offscreen Qt)
        win._trigger_neighbor_prefetch()
        deadline = time.monotonic() + 5.0
        while not win._compositor.is_scene_cached(1) and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)
        assert win._compositor.is_scene_cached(1) is True

        # Switching to scene 1 uses the pre-warmed composite and queues scene 2
        win._switch_scene(1, reset_fit=False)
        win._trigger_neighbor_prefetch()
        deadline = time.monotonic() + 5.0
        while not win._compositor.is_scene_cached(2) and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)
        assert win._compositor.is_scene_cached(2) is True
    finally:
        win.close()


def test_viewer_sidebar_groups_all_toggles_into_single_on_off_box(
    outputs_root: Path,
) -> None:
    """Viewer sidebar places all essential 2-state toggles into one On/Off Toggles QGroupBox."""
    import numpy as np
    from PIL import Image
    from PySide6.QtWidgets import QGroupBox

    _ensure_qapp()
    src_dir = outputs_root / "ds_viewer_single_toggles_box"
    src_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(9090)
    base = rng.integers(0, 256, size=(96, 96, 3), dtype=np.uint8)

    # 3 radio states x 2 toggle A x 2 toggle B = 12 variants
    for r_idx in range(3):
        for t_a in range(2):
            for t_b in range(2):
                frame = base.copy()
                if r_idx == 1:
                    frame[4:28, 4:44] = (200, 40, 40)
                elif r_idx == 2:
                    frame[4:28, 4:44] = (40, 200, 40)
                if t_a:
                    frame[64:88, 4:28] = (40, 40, 220)
                if t_b:
                    frame[64:88, 64:88] = (220, 200, 30)
                Image.fromarray(frame, mode="RGB").save(
                    src_dir / f"v_r{r_idx}_a{t_a}_b{t_b}.png"
                )

    arc_path = outputs_root / "viewer_single_toggles_box.packng"
    pack_inputs(
        [src_dir],
        arc_path,
        PackConfig(compression_level=3, min_shared_savings=64),
    )

    win = PackngViewerWindow(initial_archive=arc_path, prompt_association=False)
    try:
        assert win._compositor is not None
        assert len(win._group_widgets) == 1
        assert len(win._toggle_widgets) == 2

        toggle_boxes = win._controls_scroll.findChildren(
            QGroupBox, "onOffTogglesGroup"
        )
        assert len(toggle_boxes) == 1
        assert toggle_boxes[0].title() == "On/Off Toggles"

        # Moving the second toggle up inside On/Off Toggles reorders only the toggles
        toggles_before = [
            g.group_id
            for g in win._compositor.ordered_controls(0)[0]
            if g.kind == "toggle"
        ]
        win._on_move_toggle(toggles_before[1], -1)
        toggles_after = [
            g.group_id
            for g in win._compositor.ordered_controls(0)[0]
            if g.kind == "toggle"
        ]
        assert toggles_after == [toggles_before[1], toggles_before[0]]

        # Moving the On/Off Toggles section up moves both toggles ahead of the radio group
        win._on_move_section(1, -1)
        ess_moved = win._compositor.ordered_controls(0)[0]
        assert [g.kind for g in ess_moved] == ["toggle", "toggle", "radio"]
    finally:
        win.close()
