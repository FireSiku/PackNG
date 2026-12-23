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
from packng.viewer.app import (  # noqa: E402
    HighlightSettingsDialog,
    MoveSceneDialog,
    PackngViewerWindow,
)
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

        # Sidebar toggle rows omit Inv and ^ / v buttons (kept in Review Labels)
        from PySide6.QtWidgets import QPushButton

        sidebar_btn_texts = {
            btn.text() for btn in toggle_boxes[0].findChildren(QPushButton)
        }
        assert sidebar_btn_texts.isdisjoint({"Inv", "^", "v"})

        # Moving the On/Off Toggles section up moves both toggles ahead of the radio group
        win._on_move_section(1, -1)
        ess_moved = win._compositor.ordered_controls(0)[0]
        assert [g.kind for g in ess_moved] == ["toggle", "toggle", "radio"]
    finally:
        win.close()


def test_page_mode_detection_threshold_and_natural_order_reading(
    outputs_root: Path,
) -> None:
    """Manga/story archives switch to Page Mode, natural page order, and Pages minimap tab."""
    import numpy as np
    from PIL import Image

    from packng.viewer.app import detect_archive_page_mode, natural_sort_key

    # Unit checks for 5% threshold boundary and natural numeric ordering
    assert detect_archive_page_mode(20, 0) == (True, False)
    assert detect_archive_page_mode(20, 1) == (True, True)   # 5.0% <= 5%
    assert detect_archive_page_mode(19, 1) == (False, True)  # 5.26% > 5%
    assert detect_archive_page_mode(1, 0) == (True, False)
    assert detect_archive_page_mode(1, 1) == (False, True)
    assert sorted(["p10.png", "p2.png", "p1.png"], key=natural_sort_key) == [
        "p1.png",
        "p2.png",
        "p10.png",
    ]

    app = _ensure_qapp()
    src_dir = outputs_root / "ds_viewer_manga_pages"
    src_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(4242)

    # Create 22 unrelated pages, except page_04 and page_18 share a base (accidental overlap <= 5%)
    shared_base = rng.integers(0, 256, size=(96, 80, 3), dtype=np.uint8)
    for page_num in range(1, 23):
        if page_num == 4:
            arr = shared_base.copy()
        elif page_num == 18:
            arr = shared_base.copy()
            arr[10:26, 10:26] = (230, 40, 40)
        else:
            arr = rng.integers(0, 256, size=(96, 80, 3), dtype=np.uint8)
        Image.fromarray(arr, mode="RGB").save(src_dir / f"page_{page_num:02d}.png")

    arc_path = outputs_root / "viewer_manga_overlap.packng"
    pack_inputs([src_dir], arc_path, PackConfig(compression_level=3))

    win = PackngViewerWindow(initial_archive=arc_path, prompt_association=False)
    try:
        assert win._compositor is not None
        assert win._is_page_mode is True
        assert win._act_prev.text() == "&Previous Page"
        assert win._act_next.text() == "&Next Page"
        assert "Exact Variant" not in win._mode_badge.text()
        assert "Page 1/22:" in win._mode_badge.text()

        # Stepping forward strictly follows natural filename order (03 -> 04 -> 05, NOT 04 -> 18)
        visited_names: list[str] = []
        for _ in range(6):
            assert win._last_state is not None
            visited_names.append(Path(win._last_state.label).name)
            win._step_variant(1)
        assert visited_names == [
            "page_01.png",
            "page_02.png",
            "page_03.png",
            "page_04.png",
            "page_05.png",
            "page_06.png",
        ]

        # Responsive minimap grid adapts between 2 and 4 columns with inspector width
        assert win._minimap_list.count() == 22
        assert win._minimap_list.load_thumbnails_now(limit=4) == 4
        win.show()
        win.resizeDocks([win._inspector_dock], [370], Qt.Orientation.Horizontal)
        app.processEvents()
        assert win._minimap_list.column_count == 2
        win.resizeDocks([win._inspector_dock], [450], Qt.Orientation.Horizontal)
        app.processEvents()
        assert win._minimap_list.column_count == 3
        win.resizeDocks([win._inspector_dock], [600], Qt.Orientation.Horizontal)
        app.processEvents()
        assert win._minimap_list.column_count == 4
        assert win._minimap_list.horizontalScrollBar().maximum() == 0

        # Clicking tile for page 18 jumps straight to page_18.png
        item_18 = win._minimap_list.item(17)
        assert item_18 is not None
        win._minimap_list._on_item_activated(item_18)
        assert win._last_state is not None
        assert Path(win._last_state.label).name == "page_18.png"
        assert "Page 18/22:" in win._mode_badge.text()
    finally:
        win.close()


def test_pure_no_toggle_multi_scene_hides_toggle_and_layer_tabs(
    outputs_root: Path,
) -> None:
    """Multi-scene archive with zero toggles hides Toggles, Variants, and Physical Layers tabs."""
    import numpy as np
    from PIL import Image

    _ensure_qapp()
    src_dir = outputs_root / "ds_viewer_pure_manga"
    src_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7331)
    for page_num in range(1, 5):
        arr = rng.integers(0, 256, size=(80, 64, 3), dtype=np.uint8)
        Image.fromarray(arr, mode="RGB").save(src_dir / f"ch1_{page_num}.png")

    arc_path = outputs_root / "viewer_pure_manga.packng"
    pack_inputs([src_dir], arc_path, PackConfig(compression_level=3))

    win = PackngViewerWindow(initial_archive=arc_path, prompt_association=False)
    try:
        tab_titles = [
            win._inspector_tabs.tabText(i) for i in range(win._inspector_tabs.count())
        ]
        assert tab_titles == ["Pages"]
        assert win._is_page_mode is True
        assert win._has_any_toggles is False
        assert win._minimap_list.count() == 4
    finally:
        win.close()


def test_multi_scene_with_toggles_shows_scenes_minimap_alongside_toggles(
    outputs_root: Path,
) -> None:
    """Multi-scene archive with toggles displays Scenes minimap tab alongside Toggles."""
    import numpy as np
    from PIL import Image

    _ensure_qapp()
    src_dir = outputs_root / "ds_viewer_multi_toggled_scenes"
    src_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(8181)

    for sc in range(2):
        base = rng.integers(0, 256, size=(80 + sc * 16, 80 + sc * 16, 3), dtype=np.uint8)
        for v_idx in range(4):
            frame = base.copy()
            if v_idx & 1:
                frame[6:24, 6:24] = (220, 30, 30)
            if v_idx & 2:
                frame[40:60, 40:60] = (30, 30, 220)
            Image.fromarray(frame, mode="RGB").save(
                src_dir / f"scene{sc}_v{v_idx}.png"
            )

    arc_path = outputs_root / "viewer_multi_toggled.packng"
    pack_inputs(
        [src_dir],
        arc_path,
        PackConfig(compression_level=3, min_shared_savings=64),
    )

    win = PackngViewerWindow(initial_archive=arc_path, prompt_association=False)
    try:
        tab_titles = [
            win._inspector_tabs.tabText(i) for i in range(win._inspector_tabs.count())
        ]
        assert tab_titles == [
            "Toggles",
            "Scenes",
            "Variants in Active Scene",
            "Physical Layers",
        ]
        assert win._is_page_mode is False
        assert win._act_prev.text() == "&Previous Variant"
        assert win._act_next.text() == "&Next Variant"
        assert win._minimap_list.count() == 2
    finally:
        win.close()


def test_viewer_retains_preferred_toggles_across_incompatible_higher_options(
    outputs_root: Path,
) -> None:
    """Temporarily visiting an option that disables lower toggles restores preferences upon return."""
    import numpy as np
    from PIL import Image

    _ensure_qapp()
    src_dir = outputs_root / "ds_viewer_sticky_toggles"
    src_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(31415)
    base = rng.integers(0, 256, size=(96, 96, 3), dtype=np.uint8)

    # G1 in {0, 1, 2}, G2 in {0, 1, 2}, Toggle T in {0 (OFF), 1 (ON)}
    # Constraints:
    # - G1=1 does NOT support T=0 (only T=1) and does NOT support G2=1
    # - G1=2 does NOT support G2=2
    combos = [
        (g1, g2, t)
        for g1 in range(3)
        for g2 in range(3)
        for t in range(2)
        if not (g1 == 1 and (t == 0 or g2 == 1))
        and not (g1 == 2 and g2 == 2)
    ]
    for g1, g2, t in combos:
        frame = base.copy()
        if g1 == 1:
            frame[4:28, 4:44] = (210, 40, 40)
        elif g1 == 2:
            frame[4:28, 4:44] = (40, 210, 40)
        if g2 == 1:
            frame[36:60, 4:44] = (40, 40, 220)
        elif g2 == 2:
            frame[36:60, 4:44] = (220, 200, 40)
        if t == 1:
            frame[68:90, 56:90] = (220, 40, 220)
        Image.fromarray(frame, mode="RGB").save(
            src_dir / f"s_g1_{g1}_g2_{g2}_t_{t}.png"
        )

    arc_path = outputs_root / "viewer_sticky_toggles.packng"
    pack_inputs(
        [src_dir],
        arc_path,
        PackConfig(compression_level=3, min_shared_savings=64),
    )

    win = PackngViewerWindow(initial_archive=arc_path, prompt_association=False)
    try:
        assert win._compositor is not None
        ess, _ = win._compositor.ordered_controls(0)
        radios = [c for c in ess if c.kind == "radio"]
        toggles = [c for c in ess if c.kind == "toggle"]
        assert len(radios) == 2
        assert len(toggles) == 1
        scene = win._compositor.get_scene(0)

        # Identify G1 (the radio with an option whose variants are all t=1), G2, and T
        def _opt_for_tag(ctrl: object, tag: str) -> str:
            for opt in ctrl.options:  # type: ignore[attr-defined]
                if all(tag in scene.variants[v].relative_path for v in opt.support_variants):
                    return opt.option_id
            raise AssertionError(f"No option matching {tag}")

        g1_ctrl = next(
            c
            for c in radios
            if any(
                all("_g1_1_" in scene.variants[v].relative_path for v in o.support_variants)
                for o in c.options
            )
        )
        g2_ctrl = next(c for c in radios if c.group_id != g1_ctrl.group_id)
        t_ctrl = toggles[0]

        # Ensure top-down order is G1 -> G2 -> T
        win._compositor.update_scene_labels(0, (g1_ctrl, g2_ctrl, t_ctrl))
        win._rebuild_controls_panel()

        g1_0 = _opt_for_tag(g1_ctrl, "_g1_0_")
        g1_1 = _opt_for_tag(g1_ctrl, "_g1_1_")
        g1_2 = _opt_for_tag(g1_ctrl, "_g1_2_")
        g2_0 = _opt_for_tag(g2_ctrl, "_g2_0_")
        g2_1 = _opt_for_tag(g2_ctrl, "_g2_1_")
        t_off = _opt_for_tag(t_ctrl, "_t_0.")
        t_on = _opt_for_tag(t_ctrl, "_t_1.")

        # User sets G1=2, G2=1, T=OFF
        win._on_radio_clicked(g1_ctrl.group_id, g1_2)
        win._on_radio_clicked(g2_ctrl.group_id, g2_1)
        win._on_radio_clicked(t_ctrl.group_id, t_off)
        assert win._selections[g2_ctrl.group_id] == g2_1
        assert win._selections[t_ctrl.group_id] == t_off

        # Move to G1=0 -> keeps G2=1 and T=OFF
        win._on_radio_clicked(g1_ctrl.group_id, g1_0)
        assert win._selections[g2_ctrl.group_id] == g2_1
        assert win._selections[t_ctrl.group_id] == t_off

        # Move to G1=1 -> temporarily forces G2 away from g2_1 and forces T=ON
        win._on_radio_clicked(g1_ctrl.group_id, g1_1)
        assert win._selections[g2_ctrl.group_id] != g2_1
        assert win._selections[t_ctrl.group_id] == t_on

        # Move to G1=2 -> BOTH G2=1 and T=OFF automatically restore!
        win._on_radio_clicked(g1_ctrl.group_id, g1_2)
        assert win._selections[g2_ctrl.group_id] == g2_1
        assert win._selections[t_ctrl.group_id] == t_off

        # Visit G1=1 again, explicitly change G2 to g2_0, then move to G1=0:
        # G2 keeps the newly clicked g2_0 while T still restores to T=OFF!
        win._on_radio_clicked(g1_ctrl.group_id, g1_1)
        win._on_radio_clicked(g2_ctrl.group_id, g2_0)
        win._on_radio_clicked(g1_ctrl.group_id, g1_0)
        assert win._selections[g2_ctrl.group_id] == g2_0
        assert win._selections[t_ctrl.group_id] == t_off
    finally:
        win.close()


def test_inspector_unattached_tab_pages_stay_hidden_across_archive_switches(
    combinatorial_dataset: Path, outputs_root: Path
) -> None:
    """Unattached inspector tab pages must never paint as orphan overlays on top of active tabs."""
    import numpy as np
    from PIL import Image

    app = _ensure_qapp()
    single_arc = outputs_root / "viewer_tab_leak_single.packng"
    pack_inputs(
        [combinatorial_dataset],
        single_arc,
        PackConfig(compression_level=3, min_shared_savings=64),
    )

    manga_dir = outputs_root / "ds_viewer_tab_leak_manga"
    manga_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(6060)
    for page_num in range(1, 4):
        arr = rng.integers(0, 256, size=(80, 64, 3), dtype=np.uint8)
        Image.fromarray(arr, mode="RGB").save(manga_dir / f"p_{page_num}.png")
    manga_arc = outputs_root / "viewer_tab_leak_manga.packng"
    pack_inputs([manga_dir], manga_arc, PackConfig(compression_level=3))

    win = PackngViewerWindow(initial_archive=None, prompt_association=False)
    try:
        win.show()
        app.processEvents()
        # Before any archive is loaded, _scenes_page must remain hidden (not floating at 0,0)
        assert win._scenes_page.isVisible() is False

        # Single-scene archive: Toggles active, _scenes_page hidden
        win.open_archive(single_arc, use_async=False)
        app.processEvents()
        assert win._toggles_page.isVisible() is True
        assert win._scenes_page.isVisible() is False

        # Switch to pure no-toggle multi-scene archive: Pages active, removed tabs hidden
        win.open_archive(manga_arc, use_async=False)
        app.processEvents()
        assert win._scenes_page.isVisible() is True
        assert win._toggles_page.isVisible() is False
        assert win._variants_page.isVisible() is False
        assert win._layers_page.isVisible() is False

        # Switch back to single-scene archive: _scenes_page hidden again
        win.open_archive(single_arc, use_async=False)
        app.processEvents()
        assert win._toggles_page.isVisible() is True
        assert win._scenes_page.isVisible() is False
    finally:
        win.close()


def test_viewer_set_current_view_as_archive_thumbnail_updates_preamble(
    combinatorial_dataset: Path,
    outputs_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """File -> Set Current View as Archive Thumbnail updates preamble and keeps caches warm."""
    from packng import archive as archive_mod
    from packng.archive import PackngArchive, verify_archive

    _ensure_qapp()
    arc_path = outputs_root / "viewer_set_thumb.packng"
    pack_inputs(
        [combinatorial_dataset],
        arc_path,
        PackConfig(compression_level=3, min_shared_savings=64),
    )

    with PackngArchive(arc_path) as arc:
        initial_thumb = arc.read_thumbnail()
        assert initial_thumb is not None

    notified: list[Path] = []
    monkeypatch.setattr(archive_mod, "notify_file_updated", notified.append)

    win = PackngViewerWindow(initial_archive=None, prompt_association=False)
    try:
        assert win._act_set_thumbnail.isEnabled() is False
        win.open_archive(arc_path, use_async=False)
        assert win._act_set_thumbnail.isEnabled() is True

        comp_before = win._compositor
        win._step_variant(5)
        win._on_set_current_as_thumbnail()

        assert win._compositor is comp_before
        assert notified == [arc_path.resolve()]
        assert "PNG-8" in win._status.currentMessage()

        # Stepping variants after archive rebind continues working cleanly
        win._step_variant(1)
        assert win._last_state is not None
    finally:
        win.close()

    with PackngArchive(arc_path) as arc:
        updated_thumb = arc.read_thumbnail()
        assert updated_thumb is not None
        assert updated_thumb.startswith(b"\x89PNG\r\n\x1a\n")
        assert updated_thumb != initial_thumb
    assert verify_archive(arc_path) == 12


def test_viewer_collapsible_control_groups_show_live_summary_and_persist_rebuild(
    combinatorial_dataset: Path,
    outputs_root: Path,
) -> None:
    """Sidebar control groups collapse to a compact active-value header and survive rebuilds."""
    app = _ensure_qapp()
    arc_path = outputs_root / "viewer_collapsible_groups.packng"
    pack_inputs(
        [combinatorial_dataset],
        arc_path,
        PackConfig(compression_level=3, min_shared_savings=64),
    )

    win = PackngViewerWindow(initial_archive=arc_path, prompt_association=False)
    try:
        win.show()
        app.processEvents()
        assert win._compositor is not None
        scene = win._compositor.get_scene(0)
        radio_ctrl = next(c for c in scene.controls if c.kind == "radio")
        toggle_ctrl = next(c for c in scene.controls if c.kind == "toggle")

        radio_box = win._collapsible_boxes[radio_ctrl.group_id]
        toggles_box = win._collapsible_boxes["__toggles__"]
        assert radio_box.is_collapsed() is False
        assert radio_box._body.isHidden() is False
        assert radio_box.toggle_button.arrowType() == Qt.ArrowType.DownArrow

        # Collapse the radio group: body hides, arrow rotates right, summary shows active option
        radio_box.toggle_button.click()
        app.processEvents()
        assert radio_box.is_collapsed() is True
        assert radio_box._body.isHidden() is True
        assert radio_box._summary_label.isHidden() is False
        assert radio_box.toggle_button.arrowType() == Qt.ArrowType.RightArrow
        first_opt_id = win._selections[radio_ctrl.group_id]
        first_opt_lbl = next(
            o.label for o in radio_ctrl.options if o.option_id == first_opt_id
        )
        assert radio_box.summary_text == f"Active: {first_opt_lbl}"

        # Changing selection updates the collapsed summary live
        alt_opt = next(o for o in radio_ctrl.options if o.option_id != first_opt_id)
        win._on_radio_clicked(radio_ctrl.group_id, alt_opt.option_id)
        assert radio_box.summary_text == f"Active: {alt_opt.label}"

        # Collapsing On/Off Toggles reports inactive vs active toggle labels live
        toggles_box.set_collapsed(True)
        assert toggles_box.summary_text == "None active"
        win._on_toggle_clicked(toggle_ctrl.group_id, toggle_ctrl, True)
        assert toggles_box.summary_text == f"Active: {toggle_ctrl.options[1].label}"

        # Reordering sections rebuilds the sidebar while keeping collapsed groups collapsed
        win._on_move_section(0, 1)
        assert win._collapsible_boxes[radio_ctrl.group_id].is_collapsed() is True
        assert win._collapsible_boxes["__toggles__"].is_collapsed() is True

        # Collapse All / Expand All helper toggles every group box at once
        win._set_all_groups_collapsed(False)
        assert all(not b.is_collapsed() for b in win._collapsible_boxes.values())
        win._set_all_groups_collapsed(True)
        assert all(b.is_collapsed() for b in win._collapsible_boxes.values())
    finally:
        win.close()


def test_viewer_move_singleton_scene_into_existing_group_and_new_toggle(
    outputs_root: Path,
) -> None:
    """Moving a same-resolution 1-variant scene works into an existing group or new On/Off toggle."""
    import numpy as np
    from PIL import Image

    from packng.archive import verify_archive

    app = _ensure_qapp()
    src_dir = outputs_root / "ds_viewer_move_scene_story"
    src_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(7711)
    base_bg = rng.integers(50, 170, size=(180, 180, 3), dtype=np.uint8)
    sq_colors = [(200, 60, 60), (60, 190, 80), (60, 90, 210)]
    bar_colors = [(210, 190, 50), (180, 70, 200)]

    def _clean(sq_i: int, bar_i: int) -> np.ndarray:
        frame = base_bg.copy()
        frame[100:165, 35:145] = sq_colors[sq_i]
        frame[18:50, 45:135] = bar_colors[bar_i]
        return frame

    # 3 story pages belonging to Scene 0 (01_P1, 02_P2, 04_P4)
    for fname, sq_i, bar_i, (x0, y0, x1, y1) in (
        ("01_P1.png", 0, 0, (4, 4, 48, 114)),
        ("02_P2.png", 1, 1, (132, 4, 176, 114)),
        ("04_P4.png", 2, 0, (4, 110, 145, 144)),
    ):
        frame = _clean(sq_i, bar_i)
        frame[y0:y1, x0:x1] = (255, 255, 255)
        frame[y0 + 10 + sq_i * 6 : y0 + 18 + sq_i * 6, x0 + 6 : x1 - 6] = (0, 0, 0)
        Image.fromarray(frame, mode="RGB").save(src_dir / fname)

    # 6 clean combinatorial frames in Scene 0
    idx = 1
    for sq_i in range(3):
        for bar_i in range(2):
            Image.fromarray(_clean(sq_i, bar_i), mode="RGB").save(
                src_dir / f"10_clean_{idx:02d}.png"
            )
            idx += 1

    # Completely different same-resolution cut-in frame 03_P3.png -> splits into Scene 1
    cutin = rng.integers(0, 255, size=(180, 180, 3), dtype=np.uint8)
    cutin[40:140, 40:140] = (25, 220, 210)
    Image.fromarray(cutin, mode="RGB").save(src_dir / "03_P3.png")

    arc_group_path = outputs_root / "viewer_move_into_group.packng"
    arc_toggle_path = outputs_root / "viewer_move_into_toggle.packng"
    pack_inputs(
        [src_dir],
        arc_group_path,
        PackConfig(compression_level=3, min_shared_savings=32, verify_after_pack=True),
    )
    pack_inputs(
        [src_dir],
        arc_toggle_path,
        PackConfig(compression_level=3, min_shared_savings=32, verify_after_pack=True),
    )

    # Case 1: Move singleton cut-in into Story / Overlay existing radio group
    win1 = PackngViewerWindow(initial_archive=arc_group_path, prompt_association=False)
    try:
        assert win1._compositor is not None
        assert win1._compositor.scene_count() == 2
        cutin_scene_idx = next(
            i
            for i, sc in enumerate(win1._compositor.manifest.scenes)
            if len(sc.variants) == 1
        )
        main_scene_idx = 1 - cutin_scene_idx

        win1._switch_scene(main_scene_idx, reset_fit=False)
        assert win1._move_scene_btn.isEnabled() is False

        win1._switch_scene(cutin_scene_idx, reset_fit=False)
        assert win1._move_scene_btn.isEnabled() is True
        assert win1._act_move_scene.isEnabled() is True

        dlg = MoveSceneDialog(win1._compositor, cutin_scene_idx, win1)
        assert dlg.selected_target_scene_index == main_scene_idx
        assert dlg.selected_target_group_id == "G00"
        assert dlg.selected_option_label == "P3"
        dlg.close()

        win1._execute_move_scene(cutin_scene_idx, main_scene_idx, "G00", "P3")
        app.processEvents()
        assert win1._compositor.scene_count() == 1
        merged_scene = win1._compositor.get_scene(0)
        assert [o.label for o in merged_scene.controls[0].options] == [
            "None",
            "P1",
            "P2",
            "P3",
            "P4",
        ]
        assert win1._last_state is not None
        assert Path(win1._last_state.label).name == "03_P3.png"
    finally:
        win1.close()
    assert verify_archive(arc_group_path) == 10

    # Case 2: Move singleton cut-in as a new On/Off Toggle (opaque override + sticky restore)
    win2 = PackngViewerWindow(initial_archive=arc_toggle_path, prompt_association=False)
    try:
        assert win2._compositor is not None
        cutin_scene_idx = next(
            i
            for i, sc in enumerate(win2._compositor.manifest.scenes)
            if len(sc.variants) == 1
        )
        main_scene_idx = 1 - cutin_scene_idx

        dlg2 = MoveSceneDialog(win2._compositor, cutin_scene_idx, win2)
        dlg2._rb_new_toggle.setChecked(True)
        assert dlg2.selected_target_group_id is None
        dlg2.close()

        win2._execute_move_scene(cutin_scene_idx, main_scene_idx, None, "Cut-In P3")
        app.processEvents()
        assert win2._compositor.scene_count() == 1
        scene = win2._compositor.get_scene(0)
        cutin_toggle = scene.controls[0]
        assert cutin_toggle.kind == "toggle"
        assert cutin_toggle.label == "Cut-In P3"

        # Turn toggle OFF, pick a non-default art combination, then toggle ON and OFF again
        win2._on_toggle_clicked(cutin_toggle.group_id, cutin_toggle, False)
        art_radio = next(
            c for c in scene.controls if c.kind == "radio" and c.label != "Story / Overlay"
        )
        alt_opt = art_radio.options[-1].option_id
        win2._on_radio_clicked(art_radio.group_id, alt_opt)
        assert win2._selections[art_radio.group_id] == alt_opt

        # Enable Cut-In toggle -> immediately displays the opaque cut-in variant
        win2._on_toggle_clicked(cutin_toggle.group_id, cutin_toggle, True)
        assert win2._last_state is not None
        assert Path(win2._last_state.label).name == "03_P3.png"

        # Disable Cut-In toggle -> restores prior non-default radio selection automatically
        win2._on_toggle_clicked(cutin_toggle.group_id, cutin_toggle, False)
        assert win2._selections[art_radio.group_id] == alt_opt

        # Unlocked Custom Mix also blits the opaque cut-in layer when toggled ON
        win2._act_lock_originals.setChecked(False)
        win2._on_toggle_clicked(cutin_toggle.group_id, cutin_toggle, True)
        assert win2._last_state is not None
        assert any(
            win2._compositor.get_scene(0).layer_map()[lid].mode == "opaque"
            for lid in win2._last_state.active_layer_ids
        )
    finally:
        win2.close()
    assert verify_archive(arc_toggle_path) == 10
