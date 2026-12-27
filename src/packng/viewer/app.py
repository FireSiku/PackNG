"""PySide6 (Qt 6) interactive desktop viewer for PackNG (.packng) archives."""

from __future__ import annotations

import os
import re
import sys
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from PySide6.QtCore import QEvent, QPoint, QSettings, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import (
    QAction,
    QActionGroup,
    QBrush,
    QColor,
    QDragEnterEvent,
    QDropEvent,
    QFontMetrics,
    QIcon,
    QImage,
    QKeySequence,
    QMouseEvent,
    QPainter,
    QPen,
    QPixmap,
    QResizeEvent,
    QShowEvent,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDockWidget,
    QFileDialog,
    QFormLayout,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsView,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplashScreen,
    QStatusBar,
    QStyle,
    QStyleOptionButton,
    QTabWidget,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from packng.archive import (
    PackngArchive,
    export_ora,
    unpack_archive,
    update_archive_thumbnail,
    update_manifest,
)
from packng.cache import ByteLRU
from packng.io_image import (
    compute_pixel_sha256,
    convert_canvas_to_export_mode,
    remap_output_path,
    save_variant_image,
)
from packng.models import (
    ControlGroup,
    MetadataRef,
    SceneSpec,
    UnpackConfig,
    VariantSpec,
    group_essential_controls,
    infer_default_variant_index,
    move_control_section,
    suggest_moved_option_label,
)
from packng.platform_assoc import (
    is_association_supported,
    is_packng_associated,
    register_packng_association,
    unregister_packng_association,
)
from packng.viewer.compositor import (
    ArchiveCompositor,
    CompositeResult,
    HighlightMode,
    HighlightStyle,
)
from packng.viewer.packer_ui import (
    ControlReviewDialog,
    PackFolderDialog,
    PackProgressDialog,
)

_DARK_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #1e1f22;
    color: #e6e8ec;
    font-size: 13px;
}
QToolTip {
    background-color: #2b2d33;
    color: #e6e8ec;
    border: 1px solid #4a4f5c;
    padding: 4px 6px;
    border-radius: 3px;
}
QMenuBar {
    background-color: #26282d;
    border-bottom: 1px solid #363940;
}
QMenuBar::item:selected, QMenu::item:selected {
    background-color: #2c4a70;
    color: #ffffff;
}
QMenu {
    background-color: #26282d;
    border: 1px solid #3a3d45;
}
QToolBar, QStatusBar {
    background-color: #26282d;
    border-color: #363940;
}
QGroupBox {
    border: 1px solid #3a3d45;
    border-radius: 6px;
    margin-top: 10px;
    padding-top: 8px;
    font-weight: 600;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
}
QGroupBox#overlapGroup {
    border: 1px dashed #3d4350;
    color: #96a0b2;
}
QToolButton#collapseBtn {
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 4px;
    padding: 0px;
}
QToolButton#collapseBtn:hover {
    background-color: #353842;
    border-color: #464b58;
}
QLabel#collapsedSummary {
    color: #9bb4d8;
    font-weight: 500;
}
QPushButton, QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox {
    background-color: #2b2d33;
    border: 1px solid #40444f;
    border-radius: 4px;
    padding: 4px 8px;
}
QPushButton:disabled, QComboBox:disabled, QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {
    background-color: #1b1c20;
    border-color: #2c2f37;
    color: #636875;
}
QRadioButton, QCheckBox {
    spacing: 8px;
    color: #e6e8ec;
}
QRadioButton:disabled, QCheckBox:disabled {
    color: #636875;
}
QRadioButton::indicator {
    width: 14px;
    height: 14px;
    border-radius: 9px;
    border: 2px solid #7c8496;
    background-color: #1b1d22;
}
QRadioButton::indicator:hover {
    border-color: #9cb0d1;
}
QRadioButton::indicator:checked {
    border: 2px solid #4da3ff;
    background-color: qradialgradient(
        cx:0.5, cy:0.5, radius:0.5, fx:0.5, fy:0.5,
        stop:0 #ffffff, stop:0.42 #ffffff, stop:0.48 #4da3ff, stop:1 #4da3ff
    );
}
QRadioButton::indicator:disabled {
    border: 2px solid #3a3e48;
    background-color: #18191d;
}
QRadioButton::indicator:disabled:checked {
    border: 2px solid #4d739e;
    background-color: qradialgradient(
        cx:0.5, cy:0.5, radius:0.5, fx:0.5, fy:0.5,
        stop:0 #c8d9ee, stop:0.42 #c8d9ee, stop:0.48 #4d739e, stop:1 #4d739e
    );
}
QCheckBox::indicator {
    width: 14px;
    height: 14px;
    border-radius: 3px;
    border: 2px solid #7c8496;
    background-color: #1b1d22;
}
QCheckBox::indicator:hover {
    border-color: #9cb0d1;
}
QCheckBox::indicator:checked {
    border: 2px solid #7fc0ff;
    background-color: #4da3ff;
}
QCheckBox::indicator:disabled {
    border: 2px solid #3a3e48;
    background-color: #18191d;
}
QCheckBox::indicator:disabled:checked {
    border: 2px solid #5f86b5;
    background-color: #4a78ad;
}
QProgressBar {
    background-color: #25272c;
    border: 1px solid #3a3d45;
    border-radius: 4px;
    text-align: center;
    min-height: 18px;
}
QProgressBar::chunk {
    background-color: #2d6cb5;
    border-radius: 3px;
}
QPushButton:hover {
    background-color: #353842;
}
QPushButton#highlightBtn {
    padding: 3px 6px;
}
QPushButton#highlightBtn:checked {
    background-color: #5c2328;
    border: 1px solid #ff5c66;
}
QPushButton#editOptBtn {
    padding: 2px 6px;
    font-size: 12px;
}
QListWidget {
    background-color: #25272c;
    border: 1px solid #3a3d45;
    border-radius: 4px;
}
QListWidget::item {
    padding: 4px 6px;
}
QListWidget::item:selected {
    background-color: #1f3d63;
    color: #ffffff;
}
QListWidget#sceneMinimap {
    background-color: #202227;
    border: 1px solid #3a3d45;
    border-radius: 4px;
    padding: 4px;
}
QListWidget#sceneMinimap::item {
    border: 1px solid #32353d;
    border-radius: 6px;
    background-color: #26282e;
    padding: 4px;
    margin: 2px;
}
QListWidget#sceneMinimap::item:hover {
    border: 1px solid #5e6880;
    background-color: #2f333e;
}
QListWidget#sceneMinimap::item:selected {
    border: 2px solid #4da3ff;
    background-color: #1d3a5c;
    color: #ffffff;
}
QTabWidget::pane {
    border: 1px solid #3a3d45;
    border-radius: 4px;
}
QTabBar::tab {
    background-color: #26282d;
    border: 1px solid #3a3d45;
    padding: 6px 10px;
    margin-right: 2px;
    border-top-left-radius: 4px;
    border-top-right-radius: 4px;
}
QTabBar::tab:selected {
    background-color: #1f3d63;
    color: #ffffff;
    font-weight: 600;
}
QRadioButton#traitOption, QCheckBox#traitOption {
    background-color: #26282e;
    border: 1px solid #383b44;
    border-radius: 6px;
    padding: 6px 8px;
    spacing: 8px;
    color: #d8dce3;
}
QRadioButton#traitOption:hover, QCheckBox#traitOption:hover {
    background-color: #303440;
    border: 1px solid #5e6880;
    color: #ffffff;
}
QRadioButton#traitOption:pressed, QCheckBox#traitOption:pressed {
    background-color: #223650;
    border: 2px solid #6ab2ff;
}
QRadioButton#traitOption:checked, QCheckBox#traitOption:checked {
    background-color: #1d3a5c;
    border: 2px solid #4da3ff;
    color: #ffffff;
    font-weight: 600;
}
QRadioButton#traitOption:disabled, QCheckBox#traitOption:disabled {
    background-color: #1b1c20;
    border: 1px dashed #2d3038;
    color: #5a5f6c;
    font-weight: normal;
}
QRadioButton#traitOption:disabled:checked, QCheckBox#traitOption:disabled:checked {
    background-color: #213042;
    border: 2px solid #486b94;
    color: #9bb4d1;
    font-weight: 600;
}
QRadioButton#traitOption::indicator {
    width: 14px;
    height: 14px;
    border-radius: 8px;
    border: 2px solid #6f7787;
    background-color: #1b1d22;
}
QRadioButton#traitOption::indicator:checked {
    border: 2px solid #7fc0ff;
    background-color: #4da3ff;
}
QRadioButton#traitOption::indicator:disabled {
    border: 2px solid #363942;
    background-color: #18191d;
}
QRadioButton#traitOption::indicator:disabled:checked {
    border: 2px solid #5f86b5;
    background-color: #4a78ad;
}
QCheckBox#traitOption::indicator {
    width: 14px;
    height: 14px;
    border-radius: 3px;
    border: 2px solid #6f7787;
    background-color: #1b1d22;
}
QCheckBox#traitOption::indicator:checked {
    border: 2px solid #7fc0ff;
    background-color: #4da3ff;
}
QCheckBox#traitOption::indicator:disabled {
    border: 2px solid #363942;
    background-color: #18191d;
}
QCheckBox#traitOption::indicator:disabled:checked {
    border: 2px solid #5f86b5;
    background-color: #4a78ad;
}
"""


def _elide_button_text(
    btn: QRadioButton | QCheckBox, full_text: str, sub_elem: QStyle.SubElement
) -> str:
    """Truncate button label with right ellipsis to fit remaining widget width."""
    if not full_text:
        return ""
    opt = QStyleOptionButton()
    btn.initStyleOption(opt)
    contents_w = btn.style().subElementRect(sub_elem, opt, btn).width()
    if contents_w <= 0:
        contents_w = btn.width() - 36
    icon_w = (btn.iconSize().width() + 12) if not btn.icon().isNull() else 0
    avail_w = max(12, contents_w - icon_w - 20)
    fm = QFontMetrics(btn.font())
    return fm.elidedText(full_text, Qt.TextElideMode.ElideRight, avail_w)


def _compose_option_tooltip(
    full_text: str, displayed_text: str, status_tooltip: str
) -> str:
    """Combine full label (when truncated) and status hint into a clean tooltip."""
    parts: list[str] = []
    if displayed_text != full_text and full_text:
        parts.append(full_text)
    if status_tooltip:
        parts.append(status_tooltip)
    return "\n".join(parts)


class _ElidingOptionMixin:
    """Shared dynamic text-elision and compact sizing logic for option buttons."""

    _contents_sub_element: QStyle.SubElement

    def _init_eliding(self, text: str) -> None:
        self._full_text: str = text
        self._status_tooltip: str = ""
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)  # type: ignore[attr-defined]
        self.toggled.connect(lambda _checked: self._refresh_elided_text())  # type: ignore[attr-defined]

    @property
    def full_text(self) -> str:
        """Return the untruncated option label."""
        return self._full_text

    def set_status_tooltip(self, tooltip: str) -> None:
        """Set status tooltip while preserving full-label hover when elided."""
        self._status_tooltip = tooltip
        self.setToolTip(  # type: ignore[attr-defined]
            _compose_option_tooltip(
                self._full_text, self.text(), self._status_tooltip  # type: ignore[attr-defined]
            )
        )

    def minimumSizeHint(self) -> QSize:
        icon = self.icon()  # type: ignore[attr-defined]
        icon_size = self.iconSize()  # type: ignore[attr-defined]
        icon_w = icon_size.width() if not icon.isNull() else 0
        icon_h = icon_size.height() if not icon.isNull() else 0
        height = max(icon_h + 14, self.fontMetrics().height() + 18, 56)  # type: ignore[attr-defined]
        return QSize(icon_w + 56, height)

    def sizeHint(self) -> QSize:
        return self.minimumSizeHint()

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)  # type: ignore[misc]
        self._refresh_elided_text()

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)  # type: ignore[misc]
        self._refresh_elided_text()

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)  # type: ignore[misc]
        if event.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange):
            self._refresh_elided_text()

    def _refresh_elided_text(self) -> None:
        if self.width() <= 0:  # type: ignore[attr-defined]
            return
        elided = _elide_button_text(
            self, self._full_text, self._contents_sub_element  # type: ignore[arg-type]
        )
        if self.text() != elided:  # type: ignore[attr-defined]
            super().setText(elided)  # type: ignore[misc]
        self.setToolTip(  # type: ignore[attr-defined]
            _compose_option_tooltip(self._full_text, elided, self._status_tooltip)
        )


class _ElidingRadioButton(_ElidingOptionMixin, QRadioButton):
    """QRadioButton that dynamically elides long text instead of overflowing its panel."""

    _contents_sub_element = QStyle.SubElement.SE_RadioButtonContents

    def __init__(self, text: str, parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self._init_eliding(text)


class _ElidingCheckBox(_ElidingOptionMixin, QCheckBox):
    """QCheckBox that dynamically elides long text instead of overflowing its panel."""

    _contents_sub_element = QStyle.SubElement.SE_CheckBoxContents

    def __init__(self, text: str, parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self._init_eliding(text)


class _CollapsibleGroupBox(QGroupBox):
    """QGroupBox whose body collapses to a single compact header showing the active value."""

    toggled_collapse = Signal(bool)

    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        super().__init__(title, parent)
        self._collapsed: bool = False
        self._summary_full_text: str = ""

        outer = QVBoxLayout(self)
        outer.setSpacing(6)
        outer.setContentsMargins(8, 6, 8, 6)

        header_row = QHBoxLayout()
        header_row.setContentsMargins(0, 0, 0, 0)
        header_row.setSpacing(6)

        self._toggle_btn = QToolButton(self)
        self._toggle_btn.setObjectName("collapseBtn")
        self._toggle_btn.setArrowType(Qt.ArrowType.DownArrow)
        self._toggle_btn.setFixedSize(22, 22)
        self._toggle_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._toggle_btn.setToolTip("Collapse group")
        self._toggle_btn.clicked.connect(self.toggle_collapsed)
        header_row.addWidget(self._toggle_btn)

        self._summary_label = QLabel("", self)
        self._summary_label.setObjectName("collapsedSummary")
        self._summary_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        self._summary_label.setMinimumWidth(0)
        self._summary_label.setVisible(False)
        header_row.addWidget(self._summary_label, stretch=1)

        self._header_actions = QWidget(self)
        self._header_actions_layout = QHBoxLayout(self._header_actions)
        self._header_actions_layout.setContentsMargins(0, 0, 0, 0)
        self._header_actions_layout.setSpacing(6)
        self._header_actions.setVisible(False)
        header_row.addWidget(self._header_actions)

        self._header_stretch_spacer = QWidget(self)
        self._header_stretch_spacer.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
        )
        header_row.addWidget(self._header_stretch_spacer, stretch=1)

        outer.addLayout(header_row)

        self._body = QWidget(self)
        self._body_layout = QVBoxLayout(self._body)
        self._body_layout.setContentsMargins(0, 0, 0, 0)
        self._body_layout.setSpacing(6)
        outer.addWidget(self._body)

    @property
    def body_layout(self) -> QVBoxLayout:
        """Return the vertical layout inside the collapsible body container."""
        return self._body_layout

    @property
    def toggle_button(self) -> QToolButton:
        """Return the header collapse/expand arrow button."""
        return self._toggle_btn

    @property
    def summary_text(self) -> str:
        """Return the full active-selection summary shown when collapsed."""
        return self._summary_full_text

    def is_collapsed(self) -> bool:
        """Return True if the group body is currently collapsed."""
        return self._collapsed

    def add_header_widget(self, widget: QWidget) -> None:
        """Append an action widget (e.g. Rename, Up, Down) to the expanded header row."""
        self._header_actions_layout.addWidget(widget)
        self._header_actions.setVisible(not self._collapsed)

    def set_summary_text(self, text: str) -> None:
        """Update the active-selection summary text displayed while collapsed."""
        self._summary_full_text = text
        self._refresh_elided_summary()

    def set_collapsed(self, collapsed: bool, *, emit_signal: bool = True) -> None:
        """Set whether the group body is hidden and update header affordances."""
        if self._collapsed == collapsed:
            return
        self._collapsed = collapsed
        self._body.setVisible(not collapsed)
        self._summary_label.setVisible(collapsed)
        has_actions = self._header_actions_layout.count() > 0
        self._header_actions.setVisible(has_actions and not collapsed)
        self._header_stretch_spacer.setVisible(not collapsed)
        self._toggle_btn.setArrowType(
            Qt.ArrowType.RightArrow if collapsed else Qt.ArrowType.DownArrow
        )
        self._toggle_btn.setToolTip("Expand group" if collapsed else "Collapse group")
        if collapsed:
            self._refresh_elided_summary()
        if emit_signal:
            self.toggled_collapse.emit(collapsed)

    def toggle_collapsed(self) -> None:
        """Flip between collapsed and expanded states."""
        self.set_collapsed(not self._collapsed)

    def _refresh_elided_summary(self) -> None:
        avail = max(40, self._summary_label.width() - 4)
        fm = QFontMetrics(self._summary_label.font())
        elided = fm.elidedText(
            self._summary_full_text, Qt.TextElideMode.ElideRight, avail
        )
        self._summary_label.setText(elided)
        self._summary_label.setToolTip(
            self._summary_full_text if elided != self._summary_full_text else ""
        )

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        if self._collapsed:
            self._refresh_elided_summary()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if (
            event.button() == Qt.MouseButton.LeftButton
            and event.position().y() <= 22.0
        ):
            self.toggle_collapsed()
            event.accept()
            return
        super().mousePressEvent(event)


class MoveSceneDialog(QDialog):
    """Dialog for merging a 1-variant scene into a same-resolution target scene."""

    def __init__(
        self,
        compositor: ArchiveCompositor,
        source_scene_idx: int,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Move Scene into Another Scene")
        self.setMinimumWidth(460)
        self._compositor = compositor
        self._source_scene_idx = source_scene_idx

        src_scene = compositor.get_scene(source_scene_idx)
        src_name = Path(src_scene.variants[0].relative_path).name
        src_dims = (src_scene.canvas.width, src_scene.canvas.height)

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        intro = QLabel(
            f"Move \"{src_scene.label}\" ({src_name}, {src_dims[0]}x{src_dims[1]}) "
            "into another scene with matching dimensions:",
            self,
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        form = QFormLayout()
        self._target_scene_combo = QComboBox(self)
        for idx, sc in enumerate(compositor.manifest.scenes):
            if idx == source_scene_idx:
                continue
            if (sc.canvas.width, sc.canvas.height) != src_dims:
                continue
            self._target_scene_combo.addItem(
                f"{sc.label} ({len(sc.variants)} variants)", idx
            )
        self._target_scene_combo.currentIndexChanged.connect(
            self._refresh_target_groups
        )
        form.addRow("Target scene:", self._target_scene_combo)

        self._label_edit = QLineEdit(
            suggest_moved_option_label(src_scene.variants[0].relative_path), self
        )
        self._label_edit.textChanged.connect(self._sync_ok_button)
        form.addRow("Option / toggle label:", self._label_edit)
        layout.addLayout(form)

        placement_box = QGroupBox("Control Placement in Target Scene", self)
        placement_layout = QVBoxLayout(placement_box)
        placement_layout.setSpacing(6)

        self._placement_group = QButtonGroup(self)
        self._rb_existing_group = QRadioButton(
            "Add as an option in an existing radio group:", placement_box
        )
        self._rb_new_toggle = QRadioButton(
            "Create a new On/Off Toggle",
            placement_box,
        )
        self._placement_group.addButton(self._rb_existing_group)
        self._placement_group.addButton(self._rb_new_toggle)

        self._target_group_combo = QComboBox(placement_box)
        self._target_group_combo.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        self._rb_existing_group.toggled.connect(self._on_placement_mode_changed)
        self._rb_new_toggle.toggled.connect(self._on_placement_mode_changed)

        combo_row = QHBoxLayout()
        combo_row.setContentsMargins(26, 0, 0, 4)
        combo_row.addWidget(self._target_group_combo)

        toggle_hint = QLabel(
            "Overrides the view when enabled and restores your previous selection when off.",
            placement_box,
        )
        toggle_hint.setWordWrap(True)
        toggle_hint.setContentsMargins(26, 0, 0, 0)
        toggle_hint.setStyleSheet("color: #96a0b2; font-size: 11px;")

        placement_layout.addWidget(self._rb_existing_group)
        placement_layout.addLayout(combo_row)
        placement_layout.addWidget(self._rb_new_toggle)
        placement_layout.addWidget(toggle_hint)
        layout.addWidget(placement_box)

        note = QLabel(
            "Instant lossless merge (manifest only; no pixels are re-encoded). "
            "The source scene will be removed from the scene list.",
            self,
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: #96a0b2; font-size: 11px;")
        layout.addWidget(note)

        self._buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel,
            parent=self,
        )
        self._buttons.accepted.connect(self.accept)
        self._buttons.rejected.connect(self.reject)
        layout.addWidget(self._buttons)

        self._refresh_target_groups()

    @property
    def selected_target_scene_index(self) -> int:
        """Return the chosen destination scene index."""
        return int(self._target_scene_combo.currentData())

    @property
    def selected_target_group_id(self) -> str | None:
        """Return the chosen radio group_id, or None to create a new On/Off toggle."""
        if (
            self._rb_existing_group.isEnabled()
            and self._rb_existing_group.isChecked()
            and self._target_group_combo.count() > 0
        ):
            return str(self._target_group_combo.currentData())
        return None

    @property
    def selected_option_label(self) -> str:
        """Return the trimmed option/toggle label entered by the user."""
        return self._label_edit.text().strip()

    def _refresh_target_groups(self) -> None:
        self._target_group_combo.clear()
        if self._target_scene_combo.count() == 0:
            self._rb_existing_group.setEnabled(False)
            self._target_group_combo.setEnabled(False)
            self._rb_new_toggle.setChecked(True)
            self._sync_ok_button()
            return

        target_idx = int(self._target_scene_combo.currentData())
        essential, _ = self._compositor.ordered_controls(target_idx)
        radio_groups = [c for c in essential if c.kind == "radio"]
        preferred_pos = 0
        for pos, grp in enumerate(radio_groups):
            self._target_group_combo.addItem(
                f"{grp.label} ({len(grp.options)} options)", grp.group_id
            )
            if "story" in grp.label.lower() or "overlay" in grp.label.lower():
                preferred_pos = pos

        if radio_groups:
            self._rb_existing_group.setEnabled(True)
            self._target_group_combo.setCurrentIndex(preferred_pos)
            self._rb_existing_group.setChecked(True)
            self._target_group_combo.setEnabled(True)
        else:
            self._rb_existing_group.setEnabled(False)
            self._target_group_combo.setEnabled(False)
            self._rb_new_toggle.setChecked(True)
        self._sync_ok_button()

    def _on_placement_mode_changed(self) -> None:
        self._target_group_combo.setEnabled(
            self._rb_existing_group.isEnabled()
            and self._rb_existing_group.isChecked()
            and self._target_group_combo.count() > 0
        )

    def _sync_ok_button(self) -> None:
        ok_btn = self._buttons.button(QDialogButtonBox.StandardButton.Ok)
        if ok_btn is not None:
            ok_btn.setEnabled(
                self._target_scene_combo.count() > 0
                and bool(self._label_edit.text().strip())
            )


class HighlightSettingsDialog(QDialog):
    """Dialog for customizing region highlight mode, colors, opacities, and stroke."""

    def __init__(
        self, current: HighlightStyle, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Region Highlight Settings")
        self.setMinimumWidth(340)

        self._border_rgb: tuple[int, int, int] = current.border_rgb
        self._overlay_rgb: tuple[int, int, int] = current.overlay_rgb

        layout = QVBoxLayout(self)
        form = QFormLayout()

        self._mode_combo = QComboBox(self)
        self._mode_combo.addItem("Border (Outside Region)", "border")
        self._mode_combo.addItem("Overlay (Fill Region)", "overlay")
        self._mode_combo.addItem("Both (Border + Overlay)", "both")
        mode_idx = self._mode_combo.findData(current.mode)
        self._mode_combo.setCurrentIndex(max(0, mode_idx))
        form.addRow("Highlight Mode:", self._mode_combo)

        self._border_color_btn = QPushButton(self)
        self._border_color_btn.clicked.connect(self._pick_border_color)
        form.addRow("Border Color:", self._border_color_btn)

        self._border_opacity_spin = QSpinBox(self)
        self._border_opacity_spin.setRange(0, 100)
        self._border_opacity_spin.setSuffix("%")
        self._border_opacity_spin.setValue(current.border_opacity)
        form.addRow("Border Opacity:", self._border_opacity_spin)

        self._border_stroke_spin = QSpinBox(self)
        self._border_stroke_spin.setRange(1, 64)
        self._border_stroke_spin.setSuffix(" px")
        self._border_stroke_spin.setValue(current.border_stroke)
        form.addRow("Border Stroke Size:", self._border_stroke_spin)

        self._overlay_color_btn = QPushButton(self)
        self._overlay_color_btn.clicked.connect(self._pick_overlay_color)
        form.addRow("Overlay Color:", self._overlay_color_btn)

        self._overlay_opacity_spin = QSpinBox(self)
        self._overlay_opacity_spin.setRange(0, 100)
        self._overlay_opacity_spin.setSuffix("%")
        self._overlay_opacity_spin.setValue(current.overlay_opacity)
        form.addRow("Overlay Opacity:", self._overlay_opacity_spin)

        self._subtract_occluded_chk = QCheckBox(
            "Subtract occluded pixels (hide Z-absorbed overlap)", self
        )
        self._subtract_occluded_chk.setChecked(current.subtract_occluded)
        self._subtract_occluded_chk.setToolTip(
            "When enabled, subtracts pixels overwritten by higher-Z layers so only "
            "pixels visibly shared by this option are highlighted.\n"
            "Uncheck to view the full stored layer mask including Z-order absorbed pixels."
        )
        form.addRow("Occlusion:", self._subtract_occluded_chk)

        layout.addLayout(form)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
            | QDialogButtonBox.StandardButton.RestoreDefaults,
            self,
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        restore_btn = buttons.button(QDialogButtonBox.StandardButton.RestoreDefaults)
        if restore_btn is not None:
            restore_btn.clicked.connect(self._restore_defaults)
        layout.addWidget(buttons)

        self._refresh_color_buttons()

    def build_style(self) -> HighlightStyle:
        """Return the HighlightStyle configured in this dialog."""
        mode_val = str(self._mode_combo.currentData())
        mode: HighlightMode = (
            mode_val if mode_val in ("border", "overlay", "both") else "border"
        )  # type: ignore[assignment]
        return HighlightStyle(
            mode=mode,
            border_rgb=self._border_rgb,
            border_opacity=int(self._border_opacity_spin.value()),
            border_stroke=int(self._border_stroke_spin.value()),
            overlay_rgb=self._overlay_rgb,
            overlay_opacity=int(self._overlay_opacity_spin.value()),
            subtract_occluded=bool(self._subtract_occluded_chk.isChecked()),
        )

    def _pick_border_color(self) -> None:
        r, g, b = self._border_rgb
        chosen = QColorDialog.getColor(QColor(r, g, b), self, "Select Border Color")
        if chosen.isValid():
            self._border_rgb = (chosen.red(), chosen.green(), chosen.blue())
            self._refresh_color_buttons()

    def _pick_overlay_color(self) -> None:
        r, g, b = self._overlay_rgb
        chosen = QColorDialog.getColor(QColor(r, g, b), self, "Select Overlay Color")
        if chosen.isValid():
            self._overlay_rgb = (chosen.red(), chosen.green(), chosen.blue())
            self._refresh_color_buttons()

    def _restore_defaults(self) -> None:
        default = HighlightStyle()
        self._mode_combo.setCurrentIndex(self._mode_combo.findData(default.mode))
        self._border_rgb = default.border_rgb
        self._border_opacity_spin.setValue(default.border_opacity)
        self._border_stroke_spin.setValue(default.border_stroke)
        self._overlay_rgb = default.overlay_rgb
        self._overlay_opacity_spin.setValue(default.overlay_opacity)
        self._subtract_occluded_chk.setChecked(default.subtract_occluded)
        self._refresh_color_buttons()

    def _refresh_color_buttons(self) -> None:
        self._style_color_button(self._border_color_btn, self._border_rgb)
        self._style_color_button(self._overlay_color_btn, self._overlay_rgb)

    @staticmethod
    def _style_color_button(btn: QPushButton, rgb: tuple[int, int, int]) -> None:
        r, g, b = rgb
        luma = 0.299 * r + 0.587 * g + 0.114 * b
        fg = "#111111" if luma > 140 else "#ffffff"
        btn.setText(f"RGB ({r}, {g}, {b})")
        btn.setStyleSheet(
            f"background-color: rgb({r}, {g}, {b}); color: {fg}; "
            f"border: 1px solid #606570; border-radius: 4px; padding: 4px 8px;"
        )


class _ArchiveLoadWorker(QThread):
    """Background worker opening a .packng archive and pre-warming Scene 0."""

    progress = Signal(int, int, str)
    loaded = Signal(object, object)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, archive_path: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._path = archive_path

    def run(self) -> None:
        archive: PackngArchive | None = None
        try:
            self.progress.emit(0, 100, f"Opening {self._path.name}...")
            archive = PackngArchive(self._path)
            if self.isInterruptionRequested():
                archive.close()
                self.cancelled.emit()
                return

            compositor = ArchiveCompositor(archive, composite_cache_mb=128)

            def _on_progress(done: int, total: int, msg: str) -> bool:
                if self.isInterruptionRequested():
                    return False
                self.progress.emit(done, max(1, total), msg)
                return True

            completed = compositor.prewarm_scene(
                0, swatch_size=48, progress_cb=_on_progress
            )
            if not completed or self.isInterruptionRequested():
                archive.close()
                self.cancelled.emit()
                return

            self.loaded.emit(archive, compositor)
        except (FileNotFoundError, ValueError, OSError, RuntimeError) as exc:
            if archive is not None:
                archive.close()
            self.failed.emit(str(exc))


class ImageCanvasView(QGraphicsView):
    """Smooth pan/zoom canvas with checkerboard backdrop and non-destructive highlight layer."""

    zoom_changed = Signal(float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self._pixmap_item = QGraphicsPixmapItem()
        self._pixmap_item.setZValue(0)
        self._highlight_item = QGraphicsPixmapItem()
        self._highlight_item.setZValue(10)
        self._scene.addItem(self._pixmap_item)
        self._scene.addItem(self._highlight_item)

        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        self.setCacheMode(QGraphicsView.CacheModeFlag.CacheBackground)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.MinimalViewportUpdate)
        self.setBackgroundBrush(_make_checkerboard_brush())
        self._current_zoom = 1.0
        self._has_image = False
        self._pending_fit = False
        self._fit_mode = True
        self._pixmap_cache: ByteLRU[tuple[int, tuple[str, ...]], QPixmap] = ByteLRU(
            512 * 1024 * 1024
        )

    @property
    def is_fit_mode(self) -> bool:
        """Return True while the viewport auto-fits the image on resize/maximize."""
        return self._fit_mode

    def clear_pixmap_cache(self) -> None:
        """Release cached QPixmap entries (e.g., when opening a different archive)."""
        self._pixmap_cache.clear()

    def display_cached_pixmap(
        self, cache_key: tuple[int, tuple[str, ...]], reset_fit: bool = False
    ) -> bool:
        """Display an already-cached QPixmap without compositing or RGBA upload."""
        pixmap = self._pixmap_cache.get(cache_key)
        if pixmap is None:
            return False
        self._pixmap_item.setPixmap(pixmap)
        self._scene.setSceneRect(0, 0, pixmap.width(), pixmap.height())
        self._has_image = True
        if reset_fit:
            self.fit_to_window()
        return True

    def set_rgba_image(
        self,
        rgba: np.ndarray,
        reset_fit: bool = False,
        cache_key: tuple[int, tuple[str, ...]] | None = None,
    ) -> None:
        """Display a contiguous RGBA uint8 NumPy array on the canvas."""
        height, width, _ = rgba.shape
        pixmap = self._pixmap_cache.get(cache_key) if cache_key is not None else None
        if pixmap is None:
            qimg = QImage(
                rgba.data, width, height, width * 4, QImage.Format.Format_RGBA8888
            )
            pixmap = QPixmap.fromImage(qimg)
            if cache_key is not None:
                self._pixmap_cache.put(cache_key, pixmap, width * height * 4)

        self._pixmap_item.setPixmap(pixmap)
        self._scene.setSceneRect(0, 0, width, height)
        self._has_image = True
        if reset_fit:
            self.fit_to_window()

    def set_highlight_rgba(
        self, rgba: np.ndarray | None, offset: tuple[int, int] = (0, 0)
    ) -> None:
        """Show or clear the non-destructive region highlight overlay."""
        if rgba is None:
            self._highlight_item.setPixmap(QPixmap())
            self._highlight_item.setOffset(0.0, 0.0)
            self._highlight_item.setVisible(False)
            return
        height, width, _ = rgba.shape
        qimg = QImage(
            rgba.data, width, height, width * 4, QImage.Format.Format_RGBA8888
        )
        self._highlight_item.setPixmap(QPixmap.fromImage(qimg))
        self._highlight_item.setOffset(float(offset[0]), float(offset[1]))
        self._highlight_item.setVisible(True)
        self._update_filtering()

    def fit_to_window(self) -> None:
        """Scale image to fit inside the current viewport (defers until laid out)."""
        self._fit_mode = True
        if not self._has_image:
            return
        vp = self.viewport()
        if vp is None or vp.width() < 16 or vp.height() < 16 or not self.isVisible():
            self._pending_fit = True
            return
        self.resetTransform()
        self.fitInView(self._pixmap_item, Qt.AspectRatioMode.KeepAspectRatio)
        zoom = float(self.transform().m11())
        if zoom <= 0.0:
            self._pending_fit = True
            return
        self._current_zoom = zoom
        self._pending_fit = False
        self._update_filtering()
        self.zoom_changed.emit(self._current_zoom)

    def actual_size(self) -> None:
        """Reset zoom to 100% (1:1 actual pixels)."""
        self._fit_mode = False
        if not self._has_image:
            return
        self._pending_fit = False
        self.resetTransform()
        self._current_zoom = 1.0
        self._update_filtering()
        self.zoom_changed.emit(self._current_zoom)

    def showEvent(self, event: QShowEvent) -> None:
        """Apply deferred Fit-to-Window once the viewport becomes visible."""
        super().showEvent(event)
        if (self._pending_fit or self._fit_mode) and self._has_image:
            QTimer.singleShot(0, self.fit_to_window)

    def resizeEvent(self, event: QResizeEvent) -> None:
        """Keep Fit-to-Window synced when the viewport is resized or maximized."""
        super().resizeEvent(event)
        if not self._has_image or not (self._pending_fit or self._fit_mode):
            return
        if self.isVisible():
            self.fit_to_window()
        else:
            QTimer.singleShot(0, self.fit_to_window)

    def wheelEvent(self, event: QWheelEvent) -> None:
        """Zoom smoothly anchored under the mouse cursor."""
        if not self._has_image:
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        if self._current_zoom <= 0.0:
            self._current_zoom = max(0.05, float(self.transform().m11()) or 1.0)
        factor = 1.15 if delta > 0 else (1.0 / 1.15)
        new_zoom = self._current_zoom * factor
        if 0.05 <= new_zoom <= 32.0:
            self._fit_mode = False
            self._pending_fit = False
            self.scale(factor, factor)
            self._current_zoom = new_zoom
            self._update_filtering()
            self.zoom_changed.emit(self._current_zoom)

    def _update_filtering(self) -> None:
        mode = (
            Qt.TransformationMode.FastTransformation
            if self._current_zoom > 2.0
            else Qt.TransformationMode.SmoothTransformation
        )
        self._pixmap_item.setTransformationMode(mode)
        self._highlight_item.setTransformationMode(mode)


PAGE_MODE_TOGGLED_SCENE_THRESHOLD: float = 0.05
_NAT_SPLIT_RE = re.compile(r"(\d+)")
_MINIMAP_THUMB_MAX_PX: int = 180
_MINIMAP_BATCH_SIZE: int = 4
_MINIMAP_LOADED_ROLE: int = int(Qt.ItemDataRole.UserRole) + 1


def natural_sort_key(text: str) -> tuple[tuple[int, int | str], ...]:
    """Return a natural-order sort key comparing embedded numbers numerically."""
    parts = _NAT_SPLIT_RE.split(text.lower())
    return tuple(
        (0, int(part)) if part.isdigit() else (1, part)
        for part in parts
        if part
    )


def build_natural_page_sequence(
    scenes: tuple[SceneSpec, ...],
) -> list[tuple[int, int]]:
    """Order every variant across all scenes in natural filename reading order.

    Args:
        scenes: Archive scene specifications.

    Returns:
        List of ``(scene_index, variant_index)`` pairs sorted naturally by
        ``variant.relative_path``.
    """
    entries: list[tuple[tuple[tuple[int, int | str], ...], int, int]] = []
    for scene_idx, scene in enumerate(scenes):
        for var_idx, variant in enumerate(scene.variants):
            entries.append((natural_sort_key(variant.relative_path), scene_idx, var_idx))
    entries.sort(key=lambda item: (item[0], item[1], item[2]))
    return [(scene_idx, var_idx) for _key, scene_idx, var_idx in entries]


def detect_archive_page_mode(
    scene_count: int,
    toggled_scene_count: int,
) -> tuple[bool, bool]:
    """Classify whether an archive should open in Page/Story Reader mode.

    Args:
        scene_count: Total number of scenes in the archive.
        toggled_scene_count: Number of scenes with at least one essential control group.

    Returns:
        Tuple ``(is_page_mode, has_any_toggles)``. Multi-scene archives qualify
        for Page Mode when at most ``PAGE_MODE_TOGGLED_SCENE_THRESHOLD`` (5%)
        of scenes have toggles, preventing an accidental single-pair overlap
        from disrupting sequential manga/story navigation.
    """
    has_any_toggles = toggled_scene_count > 0
    if scene_count <= 0:
        return (False, False)
    if scene_count == 1:
        return (not has_any_toggles, has_any_toggles)
    ratio = toggled_scene_count / scene_count
    return (ratio <= PAGE_MODE_TOGGLED_SCENE_THRESHOLD, has_any_toggles)


def _make_placeholder_minimap_icon(width: int = 128, height: int = 160) -> QIcon:
    pix = QPixmap(width, height)
    pix.fill(QColor(24, 26, 31))
    painter = QPainter(pix)
    painter.setPen(QPen(QColor(58, 61, 69), 1))
    painter.drawRect(0, 0, width - 1, height - 1)
    painter.end()
    return QIcon(pix)


class _SceneMinimapList(QListWidget):
    """Responsive 2-4 column full-page minimap preview grid with lazy thumbnail loading."""

    target_activated = Signal(int, int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("sceneMinimap")
        self.setViewMode(QListWidget.ViewMode.IconMode)
        self.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.setMovement(QListWidget.Movement.Static)
        self.setFlow(QListWidget.Flow.LeftToRight)
        self.setWrapping(True)
        self.setUniformItemSizes(True)
        self.setWordWrap(True)
        self.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setSelectionMode(QListWidget.SelectionMode.SingleSelection)
        self.setSpacing(6)

        self._compositor: ArchiveCompositor | None = None
        self._column_count: int = 2
        self._placeholder_icon: QIcon = _make_placeholder_minimap_icon()
        self._entry_row_map: dict[tuple[int, int], int] = {}
        self._scene_row_map: dict[int, int] = {}
        self._page_mode: bool = False
        self._syncing: bool = False

        self._thumb_timer = QTimer(self)
        self._thumb_timer.setInterval(15)
        self._thumb_timer.timeout.connect(self._load_next_thumbnail_batch)

        self.itemClicked.connect(self._on_item_activated)
        self.itemActivated.connect(self._on_item_activated)
        self.verticalScrollBar().valueChanged.connect(
            lambda _v: self._ensure_timer_running()
        )
        self._recompute_grid_metrics()

    @property
    def column_count(self) -> int:
        """Return current responsive column count (between 2 and 4)."""
        return self._column_count

    def stop_loading(self) -> None:
        """Stop incremental thumbnail generation."""
        self._thumb_timer.stop()

    def populate(
        self,
        compositor: ArchiveCompositor,
        *,
        is_page_mode: bool,
        page_sequence: list[tuple[int, int]],
    ) -> None:
        """Populate minimap tiles for all pages (Page Mode) or all scenes.

        Args:
            compositor: Active ArchiveCompositor for thumbnail rendering.
            is_page_mode: True to list every page in natural order; False to list scenes.
            page_sequence: Natural-order ``(scene_idx, variant_idx)`` sequence.
        """
        self._thumb_timer.stop()
        self._compositor = compositor
        self._page_mode = is_page_mode
        self._entry_row_map = {}
        self._scene_row_map = {}
        self._syncing = True
        self.setUpdatesEnabled(False)
        try:
            self.clear()
            if is_page_mode:
                for page_idx, (sc_idx, v_idx) in enumerate(page_sequence):
                    scene = compositor.get_scene(sc_idx)
                    rel_name = Path(scene.variants[v_idx].relative_path).name
                    label = f"{page_idx + 1}. {rel_name}"
                    item = QListWidgetItem(self._placeholder_icon, label)
                    item.setToolTip(
                        f"Page {page_idx + 1}: {scene.variants[v_idx].relative_path}"
                    )
                    item.setData(Qt.ItemDataRole.UserRole, (sc_idx, v_idx))
                    item.setData(_MINIMAP_LOADED_ROLE, False)
                    item.setTextAlignment(Qt.AlignmentFlag.AlignHCenter)
                    row = self.count()
                    self._entry_row_map[(sc_idx, v_idx)] = row
                    self._scene_row_map.setdefault(sc_idx, row)
                    self.addItem(item)
            else:
                for sc_idx, scene in enumerate(compositor.manifest.scenes):
                    def_v = infer_default_variant_index(
                        scene.controls, len(scene.variants)
                    )
                    v_idx = def_v if def_v is not None else 0
                    label = f"{sc_idx + 1}. {scene.label}"
                    item = QListWidgetItem(self._placeholder_icon, label)
                    item.setToolTip(
                        f"Scene {sc_idx + 1}: {scene.label} "
                        f"({len(scene.variants)} variants)"
                    )
                    item.setData(Qt.ItemDataRole.UserRole, (sc_idx, v_idx))
                    item.setData(_MINIMAP_LOADED_ROLE, False)
                    item.setTextAlignment(Qt.AlignmentFlag.AlignHCenter)
                    row = self.count()
                    self._entry_row_map[(sc_idx, v_idx)] = row
                    self._scene_row_map[sc_idx] = row
                    self.addItem(item)
            self._recompute_grid_metrics()
        finally:
            self.setUpdatesEnabled(True)
            self._syncing = False
        if self.count() > 0:
            self._thumb_timer.start()

    def sync_selection(self, scene_idx: int, variant_idx: int | None) -> None:
        """Highlight the tile matching the active page or scene without emitting signals."""
        row: int | None = None
        if self._page_mode and variant_idx is not None:
            row = self._entry_row_map.get((scene_idx, variant_idx))
        if row is None:
            row = self._scene_row_map.get(scene_idx)
        if row is None or not (0 <= row < self.count()):
            return
        self._syncing = True
        try:
            if self.currentRow() != row:
                self.setCurrentRow(row)
                item = self.item(row)
                if item is not None:
                    self.scrollToItem(item)
        finally:
            self._syncing = False

    def load_thumbnails_now(self, limit: int = 12) -> int:
        """Synchronously render up to ``limit`` pending thumbnails (prioritizing visible items)."""
        if self._compositor is None:
            return 0
        loaded = 0
        viewport_rect = self.viewport().rect()
        visible_rows: list[int] = []
        deferred_rows: list[int] = []
        for row in range(self.count()):
            item = self.item(row)
            if item is None or bool(item.data(_MINIMAP_LOADED_ROLE)):
                continue
            if self.visualItemRect(item).intersects(viewport_rect):
                visible_rows.append(row)
            else:
                deferred_rows.append(row)
        pending = visible_rows + deferred_rows
        if not pending:
            self._thumb_timer.stop()
            return 0

        for row in pending[: max(1, limit)]:
            item = self.item(row)
            if item is None:
                continue
            target = item.data(Qt.ItemDataRole.UserRole)
            if not isinstance(target, tuple) or len(target) != 2:
                continue
            sc_idx, v_idx = int(target[0]), int(target[1])
            thumb = self._compositor.generate_variant_thumbnail(
                sc_idx, v_idx, max_size=_MINIMAP_THUMB_MAX_PX
            )
            h, w, _ = thumb.shape
            qimg = QImage(
                thumb.data, w, h, w * 4, QImage.Format.Format_RGBA8888
            ).copy()
            item.setIcon(QIcon(QPixmap.fromImage(qimg)))
            item.setData(_MINIMAP_LOADED_ROLE, True)
            loaded += 1

        if len(pending) <= loaded:
            self._thumb_timer.stop()
        return loaded

    def showEvent(self, event: QShowEvent) -> None:
        """Recalculate grid columns once the viewport receives its actual geometry."""
        super().showEvent(event)
        self._recompute_grid_metrics()

    def resizeEvent(self, event: QResizeEvent) -> None:
        """Recompute responsive 2-4 column grid metrics when inspector width changes."""
        super().resizeEvent(event)
        self._recompute_grid_metrics()

    def _recompute_grid_metrics(self) -> None:
        raw_w = self.viewport().width() if self.isVisible() else max(0, self.width() - 24)
        avail_w = max(180, raw_w - 8)
        cols = max(2, min(4, avail_w // 120))
        self._column_count = cols
        cell_w = max(84, (avail_w - (cols + 1) * 6) // cols)
        icon_w = max(64, cell_w - 14)
        icon_h = max(80, int(icon_w * 1.25))
        self.setIconSize(QSize(icon_w, icon_h))
        self.setGridSize(QSize(cell_w, icon_h + 36))

    def _ensure_timer_running(self) -> None:
        if self._compositor is not None and self.count() > 0 and not self._thumb_timer.isActive():
            for row in range(self.count()):
                item = self.item(row)
                if item is not None and not bool(item.data(_MINIMAP_LOADED_ROLE)):
                    self._thumb_timer.start()
                    return

    def _load_next_thumbnail_batch(self) -> None:
        if not self.isVisible():
            return
        self.load_thumbnails_now(_MINIMAP_BATCH_SIZE)

    def _on_item_activated(self, item: QListWidgetItem) -> None:
        if self._syncing:
            return
        target = item.data(Qt.ItemDataRole.UserRole)
        if isinstance(target, tuple) and len(target) == 2:
            self.target_activated.emit(int(target[0]), int(target[1]))


class _ScenePrefetcher:
    """Single-worker background prefetcher warming neighbor scenes into LRU cache."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._cancel_event = threading.Event()
        self._pending: tuple[ArchiveCompositor, tuple[int, ...]] | None = None
        self._busy = False
        self._stopped = False
        self._thread = threading.Thread(
            target=self._run, name="packng-scene-prefetch", daemon=True
        )
        self._thread.start()

    def request(
        self, compositor: ArchiveCompositor, scene_indices: tuple[int, ...]
    ) -> None:
        if not scene_indices:
            return
        with self._cond:
            if self._stopped:
                return
            self._cancel_event.set()
            self._pending = (compositor, scene_indices)
            self._cond.notify_all()

    def cancel_and_wait(self, timeout: float = 5.0) -> None:
        with self._cond:
            self._pending = None
            self._cancel_event.set()
            deadline = time.monotonic() + timeout
            while self._busy:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._cond.wait(timeout=remaining)

    def shutdown(self) -> None:
        with self._cond:
            self._pending = None
            self._stopped = True
            self._cancel_event.set()
            self._cond.notify_all()
        self._thread.join(timeout=3.0)

    def _run(self) -> None:
        while True:
            with self._cond:
                while self._pending is None and not self._stopped:
                    self._cond.wait()
                if self._stopped:
                    return
                task = self._pending
                self._pending = None
                self._cancel_event.clear()
                self._busy = True
            try:
                if task is not None:
                    compositor, targets = task
                    for sc_idx in targets:
                        if self._cancel_event.is_set():
                            break
                        try:
                            compositor.prefetch_scene(
                                sc_idx, stop_event=self._cancel_event
                            )
                        except (OSError, ValueError, RuntimeError):
                            break
            finally:
                with self._cond:
                    self._busy = False
                    self._cond.notify_all()


@dataclass(frozen=True, slots=True)
class _DisplayedState:
    scene_index: int
    variant_index: int | None
    is_exact: bool
    label: str
    active_layer_ids: tuple[str, ...]


class PackngViewerWindow(QMainWindow):
    """Main interactive desktop window for browsing and curating .packng archives."""

    def __init__(
        self,
        initial_archive: Path | None = None,
        prompt_association: bool = True,
        settings: QSettings | None = None,
    ) -> None:
        super().__init__()
        self.setWindowTitle("PackNG Viewer")
        self.resize(1380, 860)
        self.setAcceptDrops(True)

        self._settings = (
            settings if settings is not None else QSettings("PackNG", "PackNGViewer")
        )
        self._archive: PackngArchive | None = None
        self._compositor: ArchiveCompositor | None = None
        self._scene_idx: int = 0
        self._variant_idx: int | None = 0
        self._last_result: CompositeResult | None = None
        self._last_state: _DisplayedState | None = None
        self._selections: dict[str, str] = {}
        self._preferred_selections: dict[str, str] = {}
        self._collapsed_groups: dict[int, set[str]] = {}
        self._collapsible_boxes: dict[str, _CollapsibleGroupBox] = {}
        self._toggles_section_groups: tuple[ControlGroup, ...] = ()
        self._dirty_labels: bool = False
        self._syncing_ui: bool = False

        self._highlight_style: HighlightStyle = self._load_highlight_style()
        self._active_highlight: tuple[str, str] | None = None
        self._highlight_buttons: dict[tuple[str, str], QPushButton] = {}
        self._mask_icon: QIcon = _make_dashed_mask_icon()
        self._load_worker: _ArchiveLoadWorker | None = None
        self._progress_dialog: QProgressDialog | None = None
        self._pending_assoc_prompt: bool = False
        self._pending_review_after_load: bool = False
        self._layers_list_scene_key: tuple[int, str] | None = None
        self._layers_list_dirty: bool = False
        self._pending_active_layer_ids: tuple[str, ...] = ()
        self._variant_row_map: dict[int, int] = {}
        self._is_page_mode: bool = False
        self._has_any_toggles: bool = False
        self._page_sequence: list[tuple[int, int]] = []
        self._page_pos_map: dict[tuple[int, int], int] = {}
        self._prefetcher = _ScenePrefetcher()
        self._prefetch_timer = QTimer(self)
        self._prefetch_timer.setSingleShot(True)
        self._prefetch_timer.setInterval(50)
        self._prefetch_timer.timeout.connect(self._trigger_neighbor_prefetch)

        self._canvas = ImageCanvasView(self)
        self.setCentralWidget(self._canvas)

        self._build_menus_and_toolbar()
        self._build_sidebar()
        self._status = QStatusBar(self)
        self.setStatusBar(self._status)
        self._zoom_label = QLabel("100%")
        self._status.addPermanentWidget(self._zoom_label)
        self._canvas.zoom_changed.connect(
            lambda z: self._zoom_label.setText(f"{z * 100:.0f}%")
        )

        is_offscreen = os.environ.get("QT_QPA_PLATFORM") == "offscreen"
        if initial_archive is not None:
            if is_offscreen:
                self.open_archive(initial_archive, use_async=False)
            else:
                self._pending_assoc_prompt = prompt_association
                QTimer.singleShot(
                    0, lambda p=initial_archive: self.open_archive(p, use_async=True)
                )
        elif prompt_association and not is_offscreen:
            QTimer.singleShot(0, self._maybe_prompt_file_association)

    def changeEvent(self, event: QEvent) -> None:
        """Re-apply Fit-to-Window after maximize/restore/fullscreen state changes."""
        super().changeEvent(event)
        if (
            event.type() == QEvent.Type.WindowStateChange
            and self._canvas.is_fit_mode
        ):
            QTimer.singleShot(0, self._canvas.fit_to_window)

    def _stop_prefetch(self) -> None:
        self._prefetch_timer.stop()
        self._prefetcher.cancel_and_wait()

    def _schedule_neighbor_prefetch(self) -> None:
        if self._compositor is None or self._compositor.scene_count() <= 1:
            return
        self._prefetch_timer.start(50)

    def _trigger_neighbor_prefetch(self) -> None:
        if self._compositor is None:
            return
        total = self._compositor.scene_count()
        if total <= 1:
            return
        targets: list[int] = []
        if self._is_page_mode and self._page_sequence:
            cur_v = self._variant_idx if self._variant_idx is not None else 0
            cur_pos = self._page_pos_map.get((self._scene_idx, cur_v), 0)
            if cur_pos + 1 < len(self._page_sequence):
                nxt_sc = self._page_sequence[cur_pos + 1][0]
                if nxt_sc != self._scene_idx:
                    targets.append(nxt_sc)
            if cur_pos - 1 >= 0:
                prv_sc = self._page_sequence[cur_pos - 1][0]
                cur_scene = self._compositor.get_scene(self._scene_idx)
                frame_bytes = cur_scene.canvas.width * cur_scene.canvas.height * 4
                if (
                    prv_sc != self._scene_idx
                    and prv_sc not in targets
                    and frame_bytes * 4 <= self._compositor.composite_budget_bytes
                ):
                    targets.append(prv_sc)
        else:
            if self._scene_idx + 1 < total:
                targets.append(self._scene_idx + 1)
            if self._scene_idx - 1 >= 0:
                cur_scene = self._compositor.get_scene(self._scene_idx)
                frame_bytes = cur_scene.canvas.width * cur_scene.canvas.height * 4
                if frame_bytes * 4 <= self._compositor.composite_budget_bytes:
                    targets.append(self._scene_idx - 1)
        if targets:
            self._prefetcher.request(self._compositor, tuple(targets))

    def closeEvent(self, event: QEvent) -> None:
        """Stop any background load/prefetch workers and close open archive cleanly."""
        self._minimap_list.stop_loading()
        self._prefetch_timer.stop()
        self._prefetcher.shutdown()
        if self._load_worker is not None and self._load_worker.isRunning():
            self._load_worker.requestInterruption()
            self._load_worker.wait(3000)
        if self._archive is not None:
            self._archive.close()
            self._archive = None
        super().closeEvent(event)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        """Accept dragged .packng archives or folders to pack."""
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                local = Path(url.toLocalFile())
                if local.suffix.lower() == ".packng" or local.is_dir():
                    event.acceptProposedAction()
                    return

    def dropEvent(self, event: QDropEvent) -> None:
        """Open a dropped .packng file or launch Pack Folder for a dropped directory."""
        for url in event.mimeData().urls():
            path = Path(url.toLocalFile())
            if path.is_dir():
                self.pack_folder_interactive(initial_folder=path)
                return
            if path.suffix.lower() != ".packng":
                continue
            if self._confirm_replace_archive(path):
                self.open_archive(path)
            return

    def _confirm_replace_archive(self, new_path: Path) -> bool:
        if self._archive is None:
            return True
        extra = (
            "\n\nWarning: You have unsaved label edits on the current archive."
            if self._dirty_labels
            else ""
        )
        answer = QMessageBox.question(
            self,
            "Open New Archive",
            f"Close current archive '{self._archive.path.name}' and open "
            f"'{new_path.name}'?{extra}",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        return answer == QMessageBox.StandardButton.Yes

    def open_archive(
        self, archive_path: Path, use_async: bool | None = None
    ) -> None:
        """Open a .packng archive (on a background thread with progress bar by default)."""
        if use_async is None:
            use_async = os.environ.get("QT_QPA_PLATFORM") != "offscreen"

        if not use_async:
            try:
                archive = PackngArchive(archive_path)
                compositor = ArchiveCompositor(archive, composite_cache_mb=128)
                compositor.prewarm_scene(0, swatch_size=48)
            except (FileNotFoundError, ValueError, OSError) as exc:
                QMessageBox.critical(self, "Open Failed", str(exc))
                return
            self._attach_loaded_archive(archive, compositor)
            return

        if self._load_worker is not None and self._load_worker.isRunning():
            return

        dlg = QProgressDialog(
            f"Loading {archive_path.name}...", "Cancel", 0, 100, self
        )
        dlg.setWindowTitle("Loading PackNG Archive")
        dlg.setWindowModality(Qt.WindowModality.WindowModal)
        dlg.setMinimumDuration(200)
        dlg.setMinimumWidth(380)
        dlg.setAutoClose(False)
        dlg.setAutoReset(False)
        self._progress_dialog = dlg

        worker = _ArchiveLoadWorker(archive_path, self)
        self._load_worker = worker
        dlg.canceled.connect(worker.requestInterruption)
        worker.progress.connect(self._on_load_progress)
        worker.loaded.connect(self._on_load_finished)
        worker.failed.connect(self._on_load_failed)
        worker.cancelled.connect(self._on_load_cancelled)
        worker.start()

    def _on_load_progress(self, done: int, total: int, message: str) -> None:
        if self._progress_dialog is None:
            return
        self._progress_dialog.setMaximum(max(1, total))
        self._progress_dialog.setValue(min(done, total))
        self._progress_dialog.setLabelText(message)

    def _on_load_finished(self, archive: object, compositor: object) -> None:
        self._close_load_dialog()
        if isinstance(archive, PackngArchive) and isinstance(
            compositor, ArchiveCompositor
        ):
            self._attach_loaded_archive(archive, compositor)

    def _on_load_failed(self, error_msg: str) -> None:
        self._close_load_dialog()
        QMessageBox.critical(self, "Open Failed", error_msg)

    def _on_load_cancelled(self) -> None:
        self._close_load_dialog()
        self._status.showMessage("Archive loading cancelled.")

    def _close_load_dialog(self) -> None:
        if self._progress_dialog is not None:
            self._progress_dialog.close()
            self._progress_dialog.deleteLater()
            self._progress_dialog = None
        if self._load_worker is not None:
            self._load_worker.wait(2000)
            self._load_worker.deleteLater()
            self._load_worker = None

    def _attach_loaded_archive(
        self, archive: PackngArchive, compositor: ArchiveCompositor
    ) -> None:
        self._stop_prefetch()
        self._minimap_list.stop_loading()
        if self._archive is not None:
            self._archive.close()
        self._archive = archive
        self._compositor = compositor
        self._canvas.clear_pixmap_cache()
        self._layers_list_scene_key = None
        self._layers_list_dirty = False
        self._pending_active_layer_ids = ()
        self._variant_row_map = {}
        self._preferred_selections = {}
        self._collapsed_groups = {}
        self._dirty_labels = False
        self._save_labels_btn.setEnabled(False)
        self._review_labels_btn.setEnabled(True)
        self._act_review_controls.setEnabled(True)
        self._act_set_thumbnail.setEnabled(True)
        self.setWindowTitle(f"PackNG Viewer - {archive.path.name}")

        self._refresh_archive_mode_and_tabs()
        self._populate_scene_selector()
        if self._is_page_mode and self._page_sequence:
            first_scene, first_variant = self._page_sequence[0]
            self._switch_scene(
                first_scene, reset_fit=True, initial_variant_idx=first_variant
            )
        else:
            self._switch_scene(0, reset_fit=True)
        if self._pending_review_after_load:
            self._pending_review_after_load = False
            if self._has_any_toggles:
                QTimer.singleShot(0, self.open_control_review_dialog)
        if self._pending_assoc_prompt:
            self._pending_assoc_prompt = False
            QTimer.singleShot(0, self._maybe_prompt_file_association)

    def _build_menus_and_toolbar(self) -> None:
        menu_file = self.menuBar().addMenu("&File")
        act_open = QAction("&Open Archive...", self)
        act_open.setShortcut(QKeySequence.StandardKey.Open)
        act_open.triggered.connect(self._on_open_dialog)
        menu_file.addAction(act_open)

        act_pack = QAction("&Pack Folder...", self)
        act_pack.setShortcut(QKeySequence("Ctrl+P"))
        act_pack.triggered.connect(lambda: self.pack_folder_interactive())
        menu_file.addAction(act_pack)

        self._act_review_controls = QAction("&Review && Label Controls...", self)
        self._act_review_controls.setShortcut(QKeySequence("Ctrl+R"))
        self._act_review_controls.setEnabled(False)
        self._act_review_controls.triggered.connect(
            lambda: self.open_control_review_dialog()
        )
        menu_file.addAction(self._act_review_controls)

        self._act_set_thumbnail = QAction(
            "Set Current View as Archive &Thumbnail", self
        )
        self._act_set_thumbnail.setEnabled(False)
        self._act_set_thumbnail.triggered.connect(self._on_set_current_as_thumbnail)
        menu_file.addAction(self._act_set_thumbnail)

        self._act_move_scene = QAction("&Move Scene into Another Scene...", self)
        self._act_move_scene.setEnabled(False)
        self._act_move_scene.triggered.connect(self._on_move_scene)
        menu_file.addAction(self._act_move_scene)
        menu_file.addSeparator()

        act_export_one = QAction("&Export Current PNG...", self)
        act_export_one.setShortcut(QKeySequence.StandardKey.Save)
        act_export_one.triggered.connect(self._on_export_current)
        menu_file.addAction(act_export_one)

        act_export_all = QAction("Export &All Variants...", self)
        act_export_all.setShortcut(QKeySequence("Ctrl+Shift+S"))
        act_export_all.triggered.connect(self._on_export_all)
        menu_file.addAction(act_export_all)

        act_ora = QAction("Export OpenRaster (&.ora)...", self)
        act_ora.triggered.connect(self._on_export_ora)
        menu_file.addAction(act_ora)

        menu_file.addSeparator()
        act_exit = QAction("E&xit", self)
        act_exit.triggered.connect(self.close)
        menu_file.addAction(act_exit)

        menu_view = self.menuBar().addMenu("&View")
        act_fit = QAction("&Fit to Window", self)
        act_fit.setShortcuts([QKeySequence("F"), QKeySequence("0")])
        act_fit.triggered.connect(self._canvas.fit_to_window)
        menu_view.addAction(act_fit)

        act_actual = QAction("&Actual Pixels (1:1)", self)
        act_actual.setShortcut(QKeySequence("1"))
        act_actual.triggered.connect(self._canvas.actual_size)
        menu_view.addAction(act_actual)

        self._act_prev = QAction("&Previous Variant", self)
        self._act_prev.setShortcuts(
            [QKeySequence(Qt.Key.Key_PageUp), QKeySequence(Qt.Key.Key_Left)]
        )
        self._act_prev.triggered.connect(lambda: self._step_variant(-1))
        menu_view.addAction(self._act_prev)

        self._act_next = QAction("&Next Variant", self)
        self._act_next.setShortcuts(
            [QKeySequence(Qt.Key.Key_PageDown), QKeySequence(Qt.Key.Key_Right)]
        )
        self._act_next.triggered.connect(lambda: self._step_variant(1))
        menu_view.addAction(self._act_next)

        # Settings dropdown menu
        menu_settings = self.menuBar().addMenu("&Settings")
        saved_lock = self._settings.value("lock_to_originals", True, type=bool)
        self._act_lock_originals = QAction("&Lock to Original Variants", self)
        self._act_lock_originals.setCheckable(True)
        self._act_lock_originals.setChecked(bool(saved_lock))
        self._act_lock_originals.setToolTip(
            "When enabled, groups cascade top-down and gray out incompatible options "
            "below. Uncheck to unlock Custom Mix within the active scene."
        )
        self._act_lock_originals.toggled.connect(self._on_lock_changed)
        menu_settings.addAction(self._act_lock_originals)

        act_hl_style = QAction("Region &Highlight Style...", self)
        act_hl_style.triggered.connect(lambda: self._open_highlight_settings_dialog(None))
        menu_settings.addAction(act_hl_style)

        menu_settings.addSeparator()
        menu_png_level = menu_settings.addMenu("PNG &Export Compression")
        saved_png_lvl = int(self._settings.value("png_export_level", 6, type=int))
        if saved_png_lvl not in (1, 6, 9):
            saved_png_lvl = 6
        self._png_export_level: int = saved_png_lvl
        self._png_level_group = QActionGroup(self)
        self._png_level_group.setExclusive(True)
        self._png_level_actions: dict[int, QAction] = {}
        for lvl, label in (
            (1, "Fast (Level 1 - largest, fastest)"),
            (6, "Balanced (Level 6 - default)"),
            (9, "Smallest (Level 9 - smallest, slower)"),
        ):
            act_lvl = QAction(label, self)
            act_lvl.setCheckable(True)
            act_lvl.setChecked(lvl == self._png_export_level)
            act_lvl.triggered.connect(
                lambda _chk=False, level=lvl: self._on_png_export_level_changed(level)
            )
            self._png_level_group.addAction(act_lvl)
            menu_png_level.addAction(act_lvl)
            self._png_level_actions[lvl] = act_lvl

        menu_settings.addSeparator()
        self._act_associate = QAction(
            "&Associate .packng Files with PackNG Viewer", self
        )
        self._act_associate.setCheckable(True)
        assoc_supported = is_association_supported()
        self._act_associate.setEnabled(assoc_supported)
        if assoc_supported:
            self._act_associate.setChecked(is_packng_associated())
        self._act_associate.triggered.connect(self._on_toggle_file_association)
        menu_settings.addAction(self._act_associate)

        toolbar = QToolBar("Main", self)
        toolbar.setMovable(False)
        self.addToolBar(toolbar)

        self._scene_label_widget = QLabel(" Scene: ")
        self._scene_combo = QComboBox(self)
        self._scene_combo.currentIndexChanged.connect(self._on_scene_combo_changed)
        self._rename_scene_btn = QPushButton("Rename Scene", self)
        self._rename_scene_btn.clicked.connect(self._on_rename_scene)
        self._move_scene_btn = QPushButton("Move Scene...", self)
        self._move_scene_btn.setEnabled(False)
        self._move_scene_btn.clicked.connect(self._on_move_scene)

        self._act_scene_lbl = toolbar.addWidget(self._scene_label_widget)
        self._act_scene_combo = toolbar.addWidget(self._scene_combo)
        self._act_rename_scene = toolbar.addWidget(self._rename_scene_btn)
        self._act_move_scene_btn = toolbar.addWidget(self._move_scene_btn)
        self._act_scene_sep = toolbar.addSeparator()

        toolbar.addAction(self._act_prev)
        toolbar.addAction(self._act_next)
        toolbar.addSeparator()
        toolbar.addAction(act_fit)
        toolbar.addAction(act_actual)
        toolbar.addSeparator()

        self._mode_badge = QLabel(" No archive loaded ")
        self._mode_badge.setStyleSheet(
            "padding: 3px 8px; border-radius: 4px; background-color: #2f333d;"
        )
        toolbar.addWidget(self._mode_badge)

        toolbar.addSeparator()
        self._review_labels_btn = QPushButton("Review Labels", self)
        self._review_labels_btn.setEnabled(False)
        self._review_labels_btn.setToolTip(
            "Open the large-preview wizard to set Default variant, rename, and reorder options"
        )
        self._review_labels_btn.clicked.connect(
            lambda: self.open_control_review_dialog()
        )
        toolbar.addWidget(self._review_labels_btn)

        self._save_labels_btn = QPushButton("Save Labels", self)
        self._save_labels_btn.setEnabled(False)
        self._save_labels_btn.clicked.connect(self._on_save_labels)
        toolbar.addWidget(self._save_labels_btn)

    def _build_sidebar(self) -> None:
        dock = QDockWidget("Inspector", self)
        dock.setFeatures(QDockWidget.DockWidgetFeature.NoDockWidgetFeatures)
        dock.setMinimumWidth(370)
        self._inspector_dock = dock

        self._inspector_tabs = QTabWidget(dock)

        # Page: Multi-scene / Manga minimap preview gallery (shown only for multi-scene archives)
        self._scenes_page = QWidget(self._inspector_tabs)
        scenes_layout = QVBoxLayout(self._scenes_page)
        scenes_layout.setContentsMargins(6, 6, 6, 6)
        self._minimap_list = _SceneMinimapList(self._scenes_page)
        self._minimap_list.target_activated.connect(self._on_minimap_target_activated)
        scenes_layout.addWidget(self._minimap_list)
        self._scenes_page.hide()

        # Page: Toggles
        self._toggles_page = QWidget(self._inspector_tabs)
        toggles_layout = QVBoxLayout(self._toggles_page)
        toggles_layout.setContentsMargins(6, 6, 6, 6)

        self._controls_scroll = QScrollArea(self._toggles_page)
        self._controls_scroll.setWidgetResizable(True)
        self._controls_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self._controls_container = QWidget()
        self._controls_container.setMinimumWidth(0)
        self._controls_vbox = QVBoxLayout(self._controls_container)
        self._controls_vbox.addStretch(1)
        self._controls_scroll.setWidget(self._controls_container)
        toggles_layout.addWidget(self._controls_scroll)

        # Page: Variants in Active Scene
        self._variants_page = QWidget(self._inspector_tabs)
        variants_layout = QVBoxLayout(self._variants_page)
        variants_layout.setContentsMargins(6, 6, 6, 6)

        self._variant_filter = QLineEdit(self._variants_page)
        self._variant_filter.setPlaceholderText("Filter variants...")
        self._variant_filter.textChanged.connect(self._refresh_variant_list)
        variants_layout.addWidget(self._variant_filter)

        self._variant_list = QListWidget(self._variants_page)
        self._variant_list.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self._variant_list.setTextElideMode(Qt.TextElideMode.ElideRight)
        self._variant_list.currentRowChanged.connect(self._on_variant_row_changed)
        variants_layout.addWidget(self._variant_list)

        # Page: Physical Layers
        self._layers_page = QWidget(self._inspector_tabs)
        layers_layout = QVBoxLayout(self._layers_page)
        layers_layout.setContentsMargins(6, 6, 6, 6)
        self._layers_list = QListWidget(self._layers_page)
        self._layers_list.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self._layers_list.setTextElideMode(Qt.TextElideMode.ElideRight)
        self._layers_list.itemChanged.connect(self._on_layer_check_changed)
        layers_layout.addWidget(self._layers_list)

        self._inspector_tabs.addTab(self._toggles_page, "Toggles")
        self._inspector_tabs.addTab(self._variants_page, "Variants in Active Scene")
        self._inspector_tabs.addTab(self._layers_page, "Physical Layers")
        self._inspector_tabs.currentChanged.connect(self._on_inspector_tab_changed)

        dock.setWidget(self._inspector_tabs)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)

    def _refresh_archive_mode_and_tabs(self) -> None:
        if self._compositor is None:
            return
        scenes = self._compositor.manifest.scenes
        scene_count = len(scenes)
        toggled_scenes = sum(
            1
            for idx in range(scene_count)
            if len(self._compositor.ordered_controls(idx)[0]) > 0
        )
        self._is_page_mode, self._has_any_toggles = detect_archive_page_mode(
            scene_count, toggled_scenes
        )
        self._page_sequence = build_natural_page_sequence(scenes)
        self._page_pos_map = {
            pair: pos for pos, pair in enumerate(self._page_sequence)
        }

        if self._is_page_mode:
            self._act_prev.setText("&Previous Page")
            self._act_next.setText("&Next Page")
        else:
            self._act_prev.setText("&Previous Variant")
            self._act_next.setText("&Next Variant")

        self._inspector_tabs.blockSignals(True)
        try:
            while self._inspector_tabs.count() > 0:
                self._inspector_tabs.removeTab(0)
            for page in (
                self._scenes_page,
                self._toggles_page,
                self._variants_page,
                self._layers_page,
            ):
                page.hide()

            if scene_count <= 1:
                self._minimap_list.stop_loading()
                self._minimap_list.clear()
                self._inspector_tabs.addTab(self._toggles_page, "Toggles")
                self._inspector_tabs.addTab(
                    self._variants_page, "Variants in Active Scene"
                )
                self._inspector_tabs.addTab(self._layers_page, "Physical Layers")
            elif not self._has_any_toggles:
                # Pure multi-scene manga/story: keep only the full-page minimap tab
                self._inspector_tabs.addTab(self._scenes_page, "Pages")
            elif self._is_page_mode:
                # Mostly pages with <= 5% accidental toggle scenes: Pages first, keep detail tabs
                self._inspector_tabs.addTab(self._scenes_page, "Pages")
                self._inspector_tabs.addTab(self._toggles_page, "Toggles")
                self._inspector_tabs.addTab(
                    self._variants_page, "Variants in Active Scene"
                )
                self._inspector_tabs.addTab(self._layers_page, "Physical Layers")
            else:
                # Multi-scene variant archive: keep Toggles first and add Scenes minimap tab
                self._inspector_tabs.addTab(self._toggles_page, "Toggles")
                self._inspector_tabs.addTab(self._scenes_page, "Scenes")
                self._inspector_tabs.addTab(
                    self._variants_page, "Variants in Active Scene"
                )
                self._inspector_tabs.addTab(self._layers_page, "Physical Layers")
            self._inspector_tabs.setCurrentIndex(0)
        finally:
            self._inspector_tabs.blockSignals(False)

        if scene_count > 1:
            self._minimap_list.populate(
                self._compositor,
                is_page_mode=self._is_page_mode,
                page_sequence=self._page_sequence,
            )

    def _maybe_prompt_file_association(self) -> None:
        if not is_association_supported():
            return
        already_prompted = bool(
            self._settings.value("association_prompted", False, type=bool)
        )
        if already_prompted or is_packng_associated():
            return

        answer = QMessageBox.question(
            self,
            "Associate .packng Files",
            "Would you like to associate .packng files with PackNG Viewer so "
            "double-clicking them opens PackNG Viewer directly?\n\n"
            "You can change this anytime under Settings.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        self._settings.setValue("association_prompted", True)
        if answer == QMessageBox.StandardButton.Yes:
            self._set_file_association(True)

    def _on_toggle_file_association(self, checked: bool) -> None:
        self._settings.setValue("association_prompted", True)
        self._set_file_association(checked)

    def _set_file_association(self, enabled: bool) -> None:
        try:
            if enabled:
                register_packng_association()
                self._status.showMessage(
                    "Associated .packng files with PackNG Viewer (current user)."
                )
            else:
                unregister_packng_association()
                self._status.showMessage(
                    "Removed .packng file association for current user."
                )
        except (RuntimeError, OSError) as exc:
            QMessageBox.warning(
                self, "File Association Error", f"Could not update file association:\n{exc}"
            )
        finally:
            self._act_associate.blockSignals(True)
            self._act_associate.setChecked(is_packng_associated())
            self._act_associate.blockSignals(False)

    def _populate_scene_selector(self) -> None:
        if self._compositor is None:
            return
        self._syncing_ui = True
        self._scene_combo.clear()
        scenes = self._compositor.manifest.scenes
        for idx, scene in enumerate(scenes):
            self._scene_combo.addItem(
                f"{scene.label} ({len(scene.variants)} variants, "
                f"{scene.canvas.width}x{scene.canvas.height})",
                idx,
            )
        multi = len(scenes) > 1
        self._act_scene_lbl.setVisible(multi)
        self._act_scene_combo.setVisible(multi)
        self._act_rename_scene.setVisible(multi)
        self._act_move_scene_btn.setVisible(multi)
        self._act_scene_sep.setVisible(multi)
        self._syncing_ui = False

    def _compatible_move_targets(self, source_idx: int) -> list[int]:
        if self._compositor is None:
            return []
        scenes = self._compositor.manifest.scenes
        if not (0 <= source_idx < len(scenes)):
            return []
        src = scenes[source_idx]
        if len(src.variants) != 1:
            return []
        dims = (src.canvas.width, src.canvas.height)
        return [
            idx
            for idx, sc in enumerate(scenes)
            if idx != source_idx and (sc.canvas.width, sc.canvas.height) == dims
        ]

    def _update_move_scene_action_state(self) -> None:
        if self._compositor is None or self._compositor.scene_count() <= 1:
            self._act_move_scene.setEnabled(False)
            self._move_scene_btn.setEnabled(False)
            self._move_scene_btn.setToolTip(
                "Requires a multi-scene archive with a matching-resolution scene."
            )
            return
        scene = self._compositor.get_scene(self._scene_idx)
        targets = self._compatible_move_targets(self._scene_idx)
        can_move = len(targets) > 0
        self._act_move_scene.setEnabled(can_move)
        self._move_scene_btn.setEnabled(can_move)
        if can_move:
            self._move_scene_btn.setToolTip(
                "Move this 1-variant scene into another matching-resolution scene"
            )
        elif len(scene.variants) != 1:
            self._move_scene_btn.setToolTip(
                "Only 1-variant scenes can be moved into another scene."
            )
        else:
            self._move_scene_btn.setToolTip(
                f"No other scene shares dimensions "
                f"{scene.canvas.width}x{scene.canvas.height}."
            )

    def _switch_scene(
        self,
        scene_idx: int,
        reset_fit: bool = True,
        initial_variant_idx: int | None = None,
    ) -> None:
        if self._compositor is None:
            return
        self._scene_idx = scene_idx
        self._clear_highlight()
        self._syncing_ui = True
        self._scene_combo.setCurrentIndex(scene_idx)
        self._syncing_ui = False

        self._rebuild_controls_panel()
        self._refresh_variant_list()
        scene = self._compositor.get_scene(scene_idx)
        if initial_variant_idx is not None and 0 <= initial_variant_idx < len(
            scene.variants
        ):
            target_v = initial_variant_idx
        else:
            default_v = infer_default_variant_index(
                scene.controls, len(scene.variants)
            )
            target_v = default_v if default_v is not None else 0
        self._display_variant(target_v, reset_fit=reset_fit)
        self._update_move_scene_action_state()
        self._schedule_neighbor_prefetch()

    def _rebuild_controls_panel(self) -> None:
        if self._compositor is None:
            return
        scene = self._compositor.get_scene(self._scene_idx)
        essential, dependent = self._compositor.ordered_controls(self._scene_idx)
        self._dependent_group_ids: frozenset[str] = frozenset(
            c.group_id for c in dependent
        )

        new_container = QWidget()
        new_container.setMinimumWidth(0)
        vbox = QVBoxLayout(new_container)
        vbox.setSpacing(10)
        self._group_widgets: dict[str, dict[str, _ElidingRadioButton]] = {}
        self._toggle_widgets: dict[str, _ElidingCheckBox] = {}
        self._collapsible_boxes = {}
        self._toggles_section_groups = ()
        self._button_groups: list[QButtonGroup] = []
        self._highlight_buttons = {}

        if not scene.controls:
            hint = QLabel(
                "No orthogonal trait groups inferred for this scene.\n"
                "Use Page Up / Page Down or the 'Variants in Active Scene' tab."
            )
            hint.setWordWrap(True)
            vbox.addWidget(hint)
        else:
            collapsed_keys = self._collapsed_groups.get(self._scene_idx, set())
            sections = group_essential_controls(essential)
            for sec_pos, section in enumerate(sections):
                if section.kind == "toggles":
                    sec_key = "__toggles__"
                    self._toggles_section_groups = section.groups
                    box = self._build_toggles_section_box(
                        new_container, section.groups, sec_pos, len(sections)
                    )
                else:
                    sec_key = section.groups[0].group_id
                    box = self._build_control_group_box(
                        new_container,
                        section.groups[0],
                        sec_pos,
                        len(sections),
                        is_dependent=False,
                    )
                self._register_collapsible_box(box, sec_key, sec_key in collapsed_keys)
                vbox.addWidget(box)

            if dependent:
                sep_lbl = QLabel("Auto-Applied Overlap Corrections (Read-Only)")
                sep_lbl.setStyleSheet(
                    "color: #8c96a8; font-size: 12px; font-weight: 600; "
                    "padding-top: 8px; border-top: 1px solid #353842;"
                )
                vbox.addWidget(sep_lbl)
                for d_pos, ctrl in enumerate(dependent):
                    box = self._build_control_group_box(
                        new_container, ctrl, d_pos, len(dependent), is_dependent=True
                    )
                    self._register_collapsible_box(
                        box, ctrl.group_id, ctrl.group_id in collapsed_keys
                    )
                    vbox.addWidget(box)

        vbox.addStretch(1)
        self._controls_scroll.setWidget(new_container)
        self._refresh_collapsed_summaries(scene)
        self._sync_highlight_button_states()

    def _register_collapsible_box(
        self, box: _CollapsibleGroupBox, section_key: str, is_collapsed: bool
    ) -> None:
        self._collapsible_boxes[section_key] = box
        if is_collapsed:
            box.set_collapsed(True, emit_signal=False)
        box.toggled_collapse.connect(
            lambda state, key=section_key: self._on_group_collapse_toggled(key, state)
        )
        btn = box.toggle_button
        btn.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        btn.customContextMenuRequested.connect(
            lambda pos, target=btn: self._show_collapse_context_menu(target, pos)
        )

    def _on_group_collapse_toggled(self, section_key: str, collapsed: bool) -> None:
        scene_set = self._collapsed_groups.setdefault(self._scene_idx, set())
        if collapsed:
            scene_set.add(section_key)
        else:
            scene_set.discard(section_key)

    def _set_all_groups_collapsed(self, collapsed: bool) -> None:
        for box in self._collapsible_boxes.values():
            box.set_collapsed(collapsed)

    def _show_collapse_context_menu(self, anchor: QWidget, pos: QPoint) -> None:
        menu = QMenu(self)
        act_collapse_all = menu.addAction("Collapse All Groups")
        act_expand_all = menu.addAction("Expand All Groups")
        act_collapse_all.triggered.connect(
            lambda _c=False: self._set_all_groups_collapsed(True)
        )
        act_expand_all.triggered.connect(
            lambda _c=False: self._set_all_groups_collapsed(False)
        )
        menu.exec(anchor.mapToGlobal(pos))

    def _refresh_collapsed_summaries(self, scene: SceneSpec) -> None:
        for ctrl in scene.controls:
            box = self._collapsible_boxes.get(ctrl.group_id)
            if box is None:
                continue
            opt_id = self._selections.get(ctrl.group_id)
            active_lbl = next(
                (opt.label for opt in ctrl.options if opt.option_id == opt_id), ""
            )
            box.set_summary_text(f"Active: {active_lbl}" if active_lbl else "")

        toggles_box = self._collapsible_boxes.get("__toggles__")
        if toggles_box is not None and self._toggles_section_groups:
            active_names = [
                ctrl.options[1].label
                for ctrl in self._toggles_section_groups
                if len(ctrl.options) == 2
                and self._selections.get(ctrl.group_id) == ctrl.options[1].option_id
            ]
            if not active_names:
                toggles_box.set_summary_text("None active")
            elif len(active_names) <= 2:
                toggles_box.set_summary_text(f"Active: {', '.join(active_names)}")
            else:
                toggles_box.set_summary_text(
                    f"{len(active_names)} / {len(self._toggles_section_groups)} active"
                )

    def _build_toggles_section_box(
        self,
        parent: QWidget,
        toggles: tuple[ControlGroup, ...],
        section_pos: int,
        section_total: int,
    ) -> _CollapsibleGroupBox:
        box = _CollapsibleGroupBox("On/Off Toggles", parent)
        box.setObjectName("onOffTogglesGroup")
        box.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Maximum)
        box_layout = box.body_layout

        if section_total > 1:
            btn_up = QPushButton("Up", box)
            btn_up.setEnabled(section_pos > 0)
            btn_up.clicked.connect(
                lambda _chk=False, pos=section_pos: self._on_move_section(pos, -1)
            )
            btn_dn = QPushButton("Down", box)
            btn_dn.setEnabled(section_pos < section_total - 1)
            btn_dn.clicked.connect(
                lambda _chk=False, pos=section_pos: self._on_move_section(pos, 1)
            )
            box.add_header_widget(btn_up)
            box.add_header_widget(btn_dn)

        for ctrl in toggles:
            on_opt = ctrl.options[1]
            chk = _ElidingCheckBox(on_opt.label, box)
            chk.setObjectName("traitOption")
            chk.setCursor(Qt.CursorShape.PointingHandCursor)
            chk.setIcon(self._make_option_icon(ctrl.group_id, on_opt.option_id))
            chk.setIconSize(QSize(44, 44))
            chk.stateChanged.connect(
                lambda state, gid=ctrl.group_id, c=ctrl: self._on_toggle_clicked(
                    gid, c, state == Qt.CheckState.Checked.value
                )
            )
            row = self._build_option_row(
                box, chk, ctrl.group_id, on_opt.option_id, allow_edit=True
            )
            box_layout.addLayout(row)
            self._toggle_widgets[ctrl.group_id] = chk

        return box

    def _build_control_group_box(
        self,
        parent: QWidget,
        ctrl: ControlGroup,
        position: int,
        group_total: int,
        is_dependent: bool,
    ) -> _CollapsibleGroupBox:
        title = ctrl.label
        if is_dependent and "overlap" not in title.lower():
            title = f"Overlap Correction ({title})"
        box = _CollapsibleGroupBox(title, parent)
        box.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Maximum)
        if is_dependent:
            box.setObjectName("overlapGroup")
        box_layout = box.body_layout

        if not is_dependent:
            btn_ren = QPushButton("Rename", box)
            btn_ren.clicked.connect(
                lambda _chk=False, gid=ctrl.group_id: self._on_rename_group(gid)
            )
            btn_up = QPushButton("Up", box)
            btn_up.setEnabled(position > 0)
            btn_up.clicked.connect(
                lambda _chk=False, pos=position: self._on_move_section(pos, -1)
            )
            btn_dn = QPushButton("Down", box)
            btn_dn.setEnabled(position < group_total - 1)
            btn_dn.clicked.connect(
                lambda _chk=False, pos=position: self._on_move_section(pos, 1)
            )
            box.add_header_widget(btn_ren)
            box.add_header_widget(btn_up)
            box.add_header_widget(btn_dn)
        else:
            note = QLabel("Automatically selected to resolve overlaps between groups above.")
            note.setWordWrap(True)
            note.setStyleSheet("color: #7d8596; font-size: 11px;")
            box_layout.addWidget(note)

        if ctrl.kind == "toggle" and len(ctrl.options) == 2:
            on_opt = ctrl.options[1]
            chk = _ElidingCheckBox(on_opt.label, box)
            chk.setObjectName("traitOption")
            chk.setCursor(
                Qt.CursorShape.ArrowCursor
                if is_dependent
                else Qt.CursorShape.PointingHandCursor
            )
            chk.setIcon(self._make_option_icon(ctrl.group_id, on_opt.option_id))
            chk.setIconSize(QSize(44, 44))
            if is_dependent:
                chk.setEnabled(False)
            else:
                chk.stateChanged.connect(
                    lambda state, gid=ctrl.group_id, c=ctrl: self._on_toggle_clicked(
                        gid, c, state == Qt.CheckState.Checked.value
                    )
                )
            row = self._build_option_row(
                box, chk, ctrl.group_id, on_opt.option_id, allow_edit=not is_dependent
            )
            box_layout.addLayout(row)
            self._toggle_widgets[ctrl.group_id] = chk
        else:
            btn_grp = QButtonGroup(box)
            self._button_groups.append(btn_grp)
            radio_map: dict[str, _ElidingRadioButton] = {}
            for opt in ctrl.options:
                rb = _ElidingRadioButton(opt.label, box)
                rb.setObjectName("traitOption")
                rb.setCursor(
                    Qt.CursorShape.ArrowCursor
                    if is_dependent
                    else Qt.CursorShape.PointingHandCursor
                )
                rb.setIcon(self._make_option_icon(ctrl.group_id, opt.option_id))
                rb.setIconSize(QSize(44, 44))
                btn_grp.addButton(rb)
                if is_dependent:
                    rb.setEnabled(False)
                else:
                    rb.clicked.connect(
                        lambda _c=False, gid=ctrl.group_id, oid=opt.option_id: self._on_radio_clicked(
                            gid, oid
                        )
                    )
                row = self._build_option_row(
                    box, rb, ctrl.group_id, opt.option_id, allow_edit=not is_dependent
                )
                box_layout.addLayout(row)
                radio_map[opt.option_id] = rb
            self._group_widgets[ctrl.group_id] = radio_map

        return box

    def _build_option_row(
        self,
        parent: QWidget,
        option_widget: QWidget,
        group_id: str,
        option_id: str,
        allow_edit: bool = True,
    ) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(4)
        row.addWidget(option_widget, stretch=1)

        side_col = QVBoxLayout()
        side_col.setContentsMargins(0, 0, 0, 0)
        side_col.setSpacing(2)

        hl_btn = QPushButton(parent)
        hl_btn.setObjectName("highlightBtn")
        hl_btn.setCheckable(True)
        hl_btn.setFixedWidth(48)
        hl_btn.setIcon(self._mask_icon)
        hl_btn.setIconSize(QSize(18, 18))
        hl_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        hl_btn.setToolTip(
            "Highlight toggle pixel region\n"
            "Left-click: toggle highlight\n"
            "Right-click: customize Border / Overlay style"
        )
        hl_btn.clicked.connect(
            lambda checked, gid=group_id, oid=option_id: self._on_highlight_toggled(
                gid, oid, checked
            )
        )
        hl_btn.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        hl_btn.customContextMenuRequested.connect(
            lambda _pos: self._open_highlight_settings_dialog((group_id, option_id))
        )
        self._highlight_buttons[(group_id, option_id)] = hl_btn

        side_col.addWidget(hl_btn)
        side_col.addStretch(1)

        if allow_edit:
            ren_opt = QPushButton("Edit", parent)
            ren_opt.setObjectName("editOptBtn")
            ren_opt.setFixedWidth(48)
            ren_opt.setCursor(Qt.CursorShape.PointingHandCursor)
            ren_opt.clicked.connect(
                lambda _c=False, gid=group_id, oid=option_id: self._on_rename_option(
                    gid, oid
                )
            )
            side_col.addWidget(ren_opt)

        row.addLayout(side_col)
        return row

    def _make_option_icon(self, group_id: str, option_id: str) -> QIcon:
        if self._compositor is None:
            return QIcon()
        swatch = self._compositor.generate_option_swatch(
            self._scene_idx, group_id, option_id, max_size=48
        )
        h, w, _ = swatch.shape
        qimg = QImage(swatch.data, w, h, w * 4, QImage.Format.Format_RGBA8888).copy()
        return QIcon(QPixmap.fromImage(qimg))

    def _refresh_variant_list(self) -> None:
        if self._compositor is None:
            return
        scene = self._compositor.get_scene(self._scene_idx)
        query = self._variant_filter.text().strip().lower()
        self._syncing_ui = True
        self._variant_list.setUpdatesEnabled(False)
        try:
            self._variant_list.clear()
            self._variant_row_map = {}
            for v in scene.variants:
                if query and query not in v.relative_path.lower():
                    continue
                label_text = f"[{v.variant_id + 1}] {v.relative_path}"
                item = QListWidgetItem(label_text)
                item.setToolTip(label_text)
                item.setData(Qt.ItemDataRole.UserRole, v.variant_id)
                self._variant_row_map[v.variant_id] = self._variant_list.count()
                self._variant_list.addItem(item)
            self._sync_variant_list_selection()
        finally:
            self._variant_list.setUpdatesEnabled(True)
            self._syncing_ui = False

    def _sync_variant_list_selection(self) -> None:
        if self._variant_idx is None:
            self._variant_list.clearSelection()
            return
        row = self._variant_row_map.get(self._variant_idx)
        if row is not None and 0 <= row < self._variant_list.count():
            if self._variant_list.currentRow() != row:
                self._variant_list.setCurrentRow(row)

    def _display_variant(self, variant_idx: int, reset_fit: bool = False) -> None:
        if self._compositor is None:
            return
        scene = self._compositor.get_scene(self._scene_idx)
        variant = scene.variants[variant_idx]
        self._variant_idx = variant_idx
        self._selections = self._compositor.selections_for_variant(
            self._scene_idx, variant_idx
        )
        self._preferred_selections = dict(self._selections)
        cache_key = (self._scene_idx, variant.layer_ids)
        if self._canvas.display_cached_pixmap(cache_key, reset_fit=reset_fit):
            self._last_result = None
            state = _DisplayedState(
                scene_index=self._scene_idx,
                variant_index=variant_idx,
                is_exact=True,
                label=variant.relative_path,
                active_layer_ids=variant.layer_ids,
            )
            self._sync_ui_for_state(state)
            return
        result = self._compositor.render_variant(self._scene_idx, variant_idx)
        self._apply_composite_result(result, reset_fit=reset_fit)

    def _apply_composite_result(
        self,
        result: CompositeResult,
        reset_fit: bool = False,
        available: dict[str, frozenset[str]] | None = None,
    ) -> None:
        if self._compositor is None:
            return
        self._last_result = result
        self._canvas.set_rgba_image(
            result.rgba_pixels,
            reset_fit=reset_fit,
            cache_key=(result.scene_index, result.active_layer_ids),
        )
        state = _DisplayedState(
            scene_index=result.scene_index,
            variant_index=result.variant_index,
            is_exact=result.is_exact,
            label=result.label,
            active_layer_ids=result.active_layer_ids,
        )
        self._sync_ui_for_state(state, available=available)

    def _sync_ui_for_state(
        self,
        state: _DisplayedState,
        available: dict[str, frozenset[str]] | None = None,
    ) -> None:
        if self._compositor is None:
            return
        self._last_state = state
        scene = self._compositor.get_scene(self._scene_idx)
        if available is None:
            available = self._compositor.compute_available_options(
                self._scene_idx,
                self._selections,
                lock_to_originals=self._act_lock_originals.isChecked(),
            )

        self._syncing_ui = True
        for ctrl in scene.controls:
            opt_id = self._selections.get(ctrl.group_id)
            is_dep = ctrl.group_id in self._dependent_group_ids
            enabled_opts = available.get(ctrl.group_id, frozenset())
            if ctrl.group_id in self._toggle_widgets and len(ctrl.options) == 2:
                chk = self._toggle_widgets[ctrl.group_id]
                chk.setChecked(opt_id == ctrl.options[1].option_id)
                both_valid = (not is_dep) and len(enabled_opts) >= 2
                chk.setEnabled(both_valid)
                chk.setCursor(
                    Qt.CursorShape.PointingHandCursor
                    if both_valid
                    else Qt.CursorShape.ArrowCursor
                )
                chk.set_status_tooltip(
                    "Auto-selected overlap correction layer (read-only)."
                    if is_dep
                    else (
                        ""
                        if both_valid
                        else "Fixed by higher group selection while Lock to Original Variants is enabled."
                    )
                )
            elif ctrl.group_id in self._group_widgets:
                for oid, rb in self._group_widgets[ctrl.group_id].items():
                    is_avail = (not is_dep) and (oid in enabled_opts)
                    rb.setEnabled(is_avail)
                    rb.setCursor(
                        Qt.CursorShape.PointingHandCursor
                        if is_avail
                        else Qt.CursorShape.ArrowCursor
                    )
                    rb.set_status_tooltip(
                        "Auto-selected overlap correction layer (read-only)."
                        if is_dep
                        else (
                            ""
                            if is_avail
                            else "Unavailable with current selections in groups above "
                            "(reorder groups with Up/Down or disable Lock in Settings)."
                        )
                    )
                    if oid == opt_id:
                        rb.setChecked(True)
        self._refresh_collapsed_summaries(scene)
        self._sync_variant_list_selection()
        if self._compositor.scene_count() > 1:
            self._minimap_list.sync_selection(self._scene_idx, state.variant_index)
        self._pending_active_layer_ids = state.active_layer_ids
        if self._inspector_tabs.currentWidget() is self._layers_page:
            self._refresh_layers_list(state.active_layer_ids)
            self._layers_list_dirty = False
        else:
            self._layers_list_dirty = True
        self._syncing_ui = False

        if state.is_exact and state.variant_index is not None:
            if self._is_page_mode:
                total_pages = len(self._page_sequence)
                page_pos = self._page_pos_map.get(
                    (self._scene_idx, state.variant_index)
                )
                if total_pages > 1 and page_pos is not None:
                    badge_text = f" Page {page_pos + 1}/{total_pages}: {state.label} "
                else:
                    badge_text = f" {state.label} "
            else:
                badge_text = (
                    f" Exact Variant ({state.variant_index + 1}/{len(scene.variants)}): "
                    f"{state.label} "
                )
            self._mode_badge.setText(badge_text)
            self._mode_badge.setStyleSheet(
                "padding: 3px 8px; border-radius: 4px; background-color: #214a32; color: #dff7e7;"
            )
        else:
            self._mode_badge.setText(" Custom Mix (Synthesized) ")
            self._mode_badge.setStyleSheet(
                "padding: 3px 8px; border-radius: 4px; background-color: #5c4217; color: #ffebc2;"
            )

        size_text = _format_scene_size_summary(scene.source_bytes, scene.packed_bytes)
        self._status.showMessage(
            f"Scene {self._scene_idx + 1}/{self._compositor.scene_count()} | "
            f"{scene.canvas.width}x{scene.canvas.height} | "
            f"{size_text} | "
            f"Active delta layers: {len(state.active_layer_ids)}"
        )

    def _on_highlight_toggled(
        self, group_id: str, option_id: str, checked: bool
    ) -> None:
        if not checked:
            if self._active_highlight == (group_id, option_id):
                self._clear_highlight()
            return
        self._activate_highlight(group_id, option_id)

    def _activate_highlight(self, group_id: str, option_id: str) -> None:
        if self._compositor is None:
            return
        self._active_highlight = (group_id, option_id)
        self._sync_highlight_button_states()
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            cropped = self._compositor.render_option_highlight_cropped(
                self._scene_idx, group_id, option_id, self._highlight_style
            )
        finally:
            QApplication.restoreOverrideCursor()
        if cropped is None:
            self._canvas.set_highlight_rgba(None)
        else:
            overlay, ox, oy = cropped
            self._canvas.set_highlight_rgba(overlay, offset=(ox, oy))

    def _clear_highlight(self) -> None:
        self._active_highlight = None
        self._sync_highlight_button_states()
        self._canvas.set_highlight_rgba(None)

    def _sync_highlight_button_states(self) -> None:
        for key, btn in self._highlight_buttons.items():
            btn.blockSignals(True)
            btn.setChecked(key == self._active_highlight)
            btn.blockSignals(False)

    def _open_highlight_settings_dialog(
        self, trigger_option: tuple[str, str] | None
    ) -> None:
        dlg = HighlightSettingsDialog(self._highlight_style, self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        self._highlight_style = dlg.build_style()
        self._save_highlight_style(self._highlight_style)
        target = self._active_highlight or trigger_option
        if target is not None and self._compositor is not None:
            self._activate_highlight(target[0], target[1])

    def _load_highlight_style(self) -> HighlightStyle:
        raw_mode = str(self._settings.value("highlight_mode", "border", type=str))
        mode: HighlightMode = (
            raw_mode if raw_mode in ("border", "overlay", "both") else "border"
        )  # type: ignore[assignment]
        border_rgb = _parse_rgb_setting(
            self._settings.value("highlight_border_rgb", "255,0,0", type=str),
            (255, 0, 0),
        )
        overlay_rgb = _parse_rgb_setting(
            self._settings.value("highlight_overlay_rgb", "255,0,0", type=str),
            (255, 0, 0),
        )
        border_op = int(self._settings.value("highlight_border_opacity", 85, type=int))
        border_stroke = int(
            self._settings.value("highlight_border_stroke", 16, type=int)
        )
        overlay_op = int(
            self._settings.value("highlight_overlay_opacity", 40, type=int)
        )
        subtract_occluded = bool(
            self._settings.value("highlight_subtract_occluded", True, type=bool)
        )
        return HighlightStyle(
            mode=mode,
            border_rgb=border_rgb,
            border_opacity=max(0, min(100, border_op)),
            border_stroke=max(1, min(64, border_stroke)),
            overlay_rgb=overlay_rgb,
            overlay_opacity=max(0, min(100, overlay_op)),
            subtract_occluded=subtract_occluded,
        )

    def _save_highlight_style(self, style: HighlightStyle) -> None:
        self._settings.setValue("highlight_mode", style.mode)
        self._settings.setValue(
            "highlight_border_rgb",
            f"{style.border_rgb[0]},{style.border_rgb[1]},{style.border_rgb[2]}",
        )
        self._settings.setValue("highlight_border_opacity", style.border_opacity)
        self._settings.setValue("highlight_border_stroke", style.border_stroke)
        self._settings.setValue(
            "highlight_overlay_rgb",
            f"{style.overlay_rgb[0]},{style.overlay_rgb[1]},{style.overlay_rgb[2]}",
        )
        self._settings.setValue("highlight_overlay_opacity", style.overlay_opacity)
        self._settings.setValue("highlight_subtract_occluded", style.subtract_occluded)

    def _on_inspector_tab_changed(self, tab_index: int) -> None:
        widget = self._inspector_tabs.widget(tab_index)
        if (
            widget is self._layers_page
            and self._layers_list_dirty
            and self._compositor is not None
        ):
            self._refresh_layers_list(self._pending_active_layer_ids)
            self._layers_list_dirty = False
        elif widget is self._scenes_page and self._compositor is not None:
            self._minimap_list.load_thumbnails_now(_MINIMAP_BATCH_SIZE)

    def _on_minimap_target_activated(self, scene_idx: int, variant_idx: int) -> None:
        if self._compositor is None:
            return
        if scene_idx != self._scene_idx:
            self._switch_scene(
                scene_idx, reset_fit=True, initial_variant_idx=variant_idx
            )
        else:
            self._display_variant(variant_idx, reset_fit=False)

    def _refresh_layers_list(self, active_ids: tuple[str, ...]) -> None:
        if self._compositor is None:
            return
        scene = self._compositor.get_scene(self._scene_idx)
        active_set = set(active_ids)
        scene_key = (self._scene_idx, scene.scene_id)
        expected_count = 1 + len(scene.layers)
        was_blocked = self._layers_list.blockSignals(True)
        self._layers_list.setUpdatesEnabled(False)
        try:
            if (
                self._layers_list_scene_key == scene_key
                and self._layers_list.count() == expected_count
            ):
                for row in range(1, expected_count):
                    item = self._layers_list.item(row)
                    if item is None:
                        continue
                    lid = str(item.data(Qt.ItemDataRole.UserRole))
                    desired = (
                        Qt.CheckState.Checked
                        if lid in active_set
                        else Qt.CheckState.Unchecked
                    )
                    if item.checkState() != desired:
                        item.setCheckState(desired)
                return

            self._layers_list_scene_key = scene_key
            self._layers_list.clear()
            for lyr in (scene.base_layer, *scene.layers):
                b = lyr.bbox
                text = (
                    f"{lyr.layer_id} [{lyr.role}] z={lyr.z_order} "
                    f"({b.x},{b.y} {b.width}x{b.height}) {lyr.compressed_bytes / 1024:.1f} KB"
                )
                item = QListWidgetItem(text)
                item.setToolTip(text)
                item.setData(Qt.ItemDataRole.UserRole, lyr.layer_id)
                if lyr.role == "base":
                    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsUserCheckable)
                else:
                    item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                    item.setCheckState(
                        Qt.CheckState.Checked
                        if lyr.layer_id in active_set
                        else Qt.CheckState.Unchecked
                    )
                self._layers_list.addItem(item)
        finally:
            self._layers_list.setUpdatesEnabled(True)
            self._layers_list.blockSignals(was_blocked)

    def _step_variant(self, delta: int) -> None:
        if self._compositor is None:
            return
        if self._is_page_mode and self._page_sequence:
            cur_var = self._variant_idx if self._variant_idx is not None else 0
            cur_pos = self._page_pos_map.get((self._scene_idx, cur_var), 0)
            nxt_pos = (cur_pos + delta) % len(self._page_sequence)
            nxt_scene, nxt_var = self._page_sequence[nxt_pos]
            if nxt_scene != self._scene_idx:
                self._switch_scene(
                    nxt_scene, reset_fit=True, initial_variant_idx=nxt_var
                )
            else:
                self._display_variant(nxt_var, reset_fit=False)
            return

        scenes = self._compositor.manifest.scenes
        cur_scene = self._scene_idx
        cur_var = self._variant_idx if self._variant_idx is not None else 0
        next_var = cur_var + delta

        if 0 <= next_var < len(scenes[cur_scene].variants):
            self._display_variant(next_var, reset_fit=False)
            return

        if delta > 0:
            next_scene = (cur_scene + 1) % len(scenes)
            self._switch_scene(next_scene, reset_fit=(next_scene != cur_scene))
        else:
            prev_scene = (cur_scene - 1) % len(scenes)
            self._switch_scene(
                prev_scene,
                reset_fit=(prev_scene != cur_scene),
                initial_variant_idx=len(scenes[prev_scene].variants) - 1,
            )

    def _on_scene_combo_changed(self, idx: int) -> None:
        if self._syncing_ui or idx < 0:
            return
        self._switch_scene(idx, reset_fit=True)

    def _on_variant_row_changed(self, row: int) -> None:
        if self._syncing_ui or row < 0:
            return
        item = self._variant_list.item(row)
        if item is not None:
            v_idx = int(item.data(Qt.ItemDataRole.UserRole))
            self._display_variant(v_idx, reset_fit=False)

    def _on_radio_clicked(self, group_id: str, option_id: str) -> None:
        if self._syncing_ui or self._compositor is None:
            return
        self._preferred_selections[group_id] = option_id
        res = self._compositor.resolve_selection(
            self._scene_idx,
            self._preferred_selections,
            lock_to_originals=self._act_lock_originals.isChecked(),
            pinned_group_id=group_id,
        )
        self._selections = dict(res.effective_selections)
        self._variant_idx = res.matched_variant_index
        cache_key = (self._scene_idx, res.active_layer_ids)
        if self._canvas.display_cached_pixmap(cache_key, reset_fit=False):
            scene = self._compositor.get_scene(self._scene_idx)
            label = (
                scene.variants[res.matched_variant_index].relative_path
                if res.is_exact and res.matched_variant_index is not None
                else "Custom Mix (Synthesized)"
            )
            self._last_result = None
            state = _DisplayedState(
                scene_index=self._scene_idx,
                variant_index=res.matched_variant_index,
                is_exact=res.is_exact,
                label=label,
                active_layer_ids=res.active_layer_ids,
            )
            self._sync_ui_for_state(state, available=res.available_options)
            return

        if res.is_exact and res.matched_variant_index is not None:
            comp = self._compositor.render_variant(
                self._scene_idx, res.matched_variant_index
            )
        else:
            rgba = self._compositor.render_layers(self._scene_idx, res.active_layer_ids)
            comp = CompositeResult(
                scene_index=self._scene_idx,
                variant_index=None,
                is_exact=False,
                label="Custom Mix (Synthesized)",
                rgba_pixels=rgba,
                active_layer_ids=res.active_layer_ids,
            )
        self._apply_composite_result(
            comp, reset_fit=False, available=res.available_options
        )

    def _on_toggle_clicked(
        self, group_id: str, ctrl: ControlGroup, checked: bool
    ) -> None:
        if self._syncing_ui or self._compositor is None:
            return
        opt_id = ctrl.options[1].option_id if checked else ctrl.options[0].option_id
        self._on_radio_clicked(group_id, opt_id)

    def _on_lock_changed(self, checked: bool) -> None:
        self._settings.setValue("lock_to_originals", checked)
        if self._syncing_ui or self._compositor is None:
            return
        if checked:
            comp, res = self._compositor.render_selection(
                self._scene_idx,
                self._preferred_selections,
                lock_to_originals=True,
            )
            self._selections = dict(res.effective_selections)
            self._variant_idx = res.matched_variant_index
            self._apply_composite_result(
                comp, reset_fit=False, available=res.available_options
            )
        else:
            self._preferred_selections = dict(self._selections)
            if self._last_state is not None:
                self._sync_ui_for_state(self._last_state)

    def _on_png_export_level_changed(self, level: int) -> None:
        self._png_export_level = level
        self._settings.setValue("png_export_level", level)
        self._status.showMessage(
            f"PNG export compression set to zlib level {level} (always 100% lossless)."
        )

    def _on_layer_check_changed(self, _item: QListWidgetItem) -> None:
        if self._syncing_ui or self._compositor is None:
            return
        active: list[str] = []
        for row in range(self._layers_list.count()):
            entry = self._layers_list.item(row)
            if entry is None:
                continue
            if entry.checkState() == Qt.CheckState.Checked:
                active.append(str(entry.data(Qt.ItemDataRole.UserRole)))
        active_tuple = tuple(active)
        rgba = self._compositor.render_layers(self._scene_idx, active_tuple)
        self._variant_idx = None
        comp = CompositeResult(
            scene_index=self._scene_idx,
            variant_index=None,
            is_exact=False,
            label="Manual Layer Stack",
            rgba_pixels=rgba,
            active_layer_ids=active_tuple,
        )
        self._last_result = comp
        self._last_state = _DisplayedState(
            scene_index=self._scene_idx,
            variant_index=None,
            is_exact=False,
            label="Manual Layer Stack",
            active_layer_ids=active_tuple,
        )
        self._canvas.set_rgba_image(
            rgba, reset_fit=False, cache_key=(self._scene_idx, active_tuple)
        )
        self._mode_badge.setText(" Custom Layer Override ")
        self._mode_badge.setStyleSheet(
            "padding: 3px 8px; border-radius: 4px; background-color: #5c4217; color: #ffebc2;"
        )

    def _on_rename_scene(self) -> None:
        if self._compositor is None:
            return
        scene = self._compositor.get_scene(self._scene_idx)
        new_name, ok = QInputDialog.getText(
            self, "Rename Scene", "Scene label:", text=scene.label
        )
        if not ok or not new_name.strip():
            return
        self._compositor.update_scene_labels(
            self._scene_idx, scene.controls, new_scene_label=new_name.strip()
        )
        self._mark_labels_dirty()
        self._populate_scene_selector()
        self._syncing_ui = True
        self._scene_combo.setCurrentIndex(self._scene_idx)
        self._syncing_ui = False

    def _on_move_scene(self) -> None:
        if self._archive is None or self._compositor is None:
            return
        targets = self._compatible_move_targets(self._scene_idx)
        if not targets:
            scene = self._compositor.get_scene(self._scene_idx)
            if len(scene.variants) != 1:
                msg = "Only single-variant scenes can be moved into another scene."
            else:
                msg = (
                    f"No other scene matches this scene's dimensions "
                    f"({scene.canvas.width}x{scene.canvas.height})."
                )
            QMessageBox.information(self, "Move Scene", msg)
            return
        dlg = MoveSceneDialog(self._compositor, self._scene_idx, self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        self._execute_move_scene(
            self._scene_idx,
            dlg.selected_target_scene_index,
            dlg.selected_target_group_id,
            dlg.selected_option_label,
        )

    def _execute_move_scene(
        self,
        source_scene_idx: int,
        target_scene_idx: int,
        target_group_id: str | None,
        option_label: str,
    ) -> None:
        if self._archive is None or self._compositor is None:
            return
        src_label = self._compositor.get_scene(source_scene_idx).label
        archive_path = self._archive.path
        self._stop_prefetch()
        self._minimap_list.stop_loading()
        try:
            updated_manifest, new_target_idx, new_var_idx = (
                self._compositor.merge_singleton_scene(
                    source_scene_idx,
                    target_scene_idx,
                    target_group_id=target_group_id,
                    option_label=option_label,
                )
            )
            self._archive.close()
            try:
                update_manifest(archive_path, updated_manifest)
            finally:
                self._archive = PackngArchive(archive_path)
                self._compositor.rebind_archive(self._archive)
        except (ValueError, OSError) as exc:
            QMessageBox.critical(
                self, "Move Scene Failed", f"Could not move scene:\n{exc}"
            )
            return

        self._dirty_labels = False
        self._save_labels_btn.setEnabled(False)
        self._canvas.clear_pixmap_cache()
        self._collapsed_groups = {}
        self._layers_list_scene_key = None
        self._layers_list_dirty = False
        self._refresh_archive_mode_and_tabs()
        self._populate_scene_selector()
        self._switch_scene(
            new_target_idx, reset_fit=False, initial_variant_idx=new_var_idx
        )
        dst_label = self._compositor.get_scene(new_target_idx).label
        self._status.showMessage(
            f"Moved '{src_label}' into '{dst_label}' as '{option_label}' "
            "(manifest updated, no pixels re-encoded)."
        )
        if self._compositor.scene_count() > 1 and not self._is_page_mode:
            self._minimap_list.populate(
                self._compositor,
                is_page_mode=False,
                page_sequence=self._page_sequence,
            )
            self._minimap_list.sync_selection(self._scene_idx, self._variant_idx)

    def _on_rename_group(self, group_id: str) -> None:
        if self._compositor is None:
            return
        scene = self._compositor.get_scene(self._scene_idx)
        controls = list(scene.controls)
        for idx, ctrl in enumerate(controls):
            if ctrl.group_id == group_id:
                new_name, ok = QInputDialog.getText(
                    self, "Rename Group", "Group label:", text=ctrl.label
                )
                if not ok or not new_name.strip():
                    return
                controls[idx] = replace(ctrl, label=new_name.strip())
                self._compositor.update_scene_labels(self._scene_idx, tuple(controls))
                self._mark_labels_dirty()
                self._rebuild_controls_panel()
                if self._last_state is not None:
                    self._sync_ui_for_state(self._last_state)
                return

    def _on_rename_option(self, group_id: str, option_id: str) -> None:
        if self._compositor is None:
            return
        scene = self._compositor.get_scene(self._scene_idx)
        controls = list(scene.controls)
        for g_idx, ctrl in enumerate(controls):
            if ctrl.group_id != group_id:
                continue
            opts = list(ctrl.options)
            for o_idx, opt in enumerate(opts):
                if opt.option_id == option_id:
                    new_name, ok = QInputDialog.getText(
                        self, "Rename Option", "Option label:", text=opt.label
                    )
                    if not ok or not new_name.strip():
                        return
                    cleaned = new_name.strip()
                    opts[o_idx] = replace(opt, label=cleaned)
                    new_grp_label = (
                        cleaned
                        if ctrl.kind == "toggle" and o_idx == 1
                        else ctrl.label
                    )
                    controls[g_idx] = replace(
                        ctrl, label=new_grp_label, options=tuple(opts)
                    )
                    self._compositor.update_scene_labels(
                        self._scene_idx, tuple(controls)
                    )
                    self._mark_labels_dirty()
                    self._rebuild_controls_panel()
                    if self._last_state is not None:
                        self._sync_ui_for_state(self._last_state)
                    return

    def _on_move_section(self, section_idx: int, delta: int) -> None:
        if self._compositor is None:
            return
        essential, dependent = self._compositor.ordered_controls(self._scene_idx)
        reordered = move_control_section(essential, section_idx, delta)
        if reordered == essential:
            return
        self._compositor.update_scene_labels(
            self._scene_idx, reordered + dependent
        )
        self._mark_labels_dirty()
        self._rebuild_controls_panel()
        if self._last_state is not None:
            self._sync_ui_for_state(self._last_state)

    def _mark_labels_dirty(self) -> None:
        self._dirty_labels = True
        self._save_labels_btn.setEnabled(True)

    def _on_save_labels(self) -> None:
        if self._archive is None or self._compositor is None or not self._dirty_labels:
            return
        archive_path = self._archive.path
        updated_manifest = self._compositor.manifest
        self._stop_prefetch()
        self._archive.close()
        try:
            update_manifest(archive_path, updated_manifest)
        except OSError as exc:
            QMessageBox.critical(self, "Save Labels Failed", str(exc))
        finally:
            self._archive = PackngArchive(archive_path)
            self._compositor = ArchiveCompositor(self._archive, composite_cache_mb=128)
        self._dirty_labels = False
        self._save_labels_btn.setEnabled(False)
        self._status.showMessage(
            "Saved updated labels to manifest.json (no pixels re-encoded)."
        )

    def _on_set_current_as_thumbnail(self) -> None:
        if (
            self._archive is None
            or self._compositor is None
            or self._last_state is None
        ):
            return
        state = self._last_state
        pixels = (
            self._last_result.rgba_pixels
            if self._last_result is not None
            else self._compositor.render_layers(
                state.scene_index, state.active_layer_ids
            )
        )
        archive_path = self._archive.path
        self._stop_prefetch()
        self._minimap_list.stop_loading()
        self._archive.close()
        thumb_bytes = 0
        try:
            thumb_bytes = update_archive_thumbnail(archive_path, pixels)
        except (ValueError, OSError) as exc:
            QMessageBox.critical(self, "Update Thumbnail Failed", str(exc))
            return
        finally:
            self._archive = PackngArchive(archive_path)
            self._compositor.rebind_archive(self._archive)
        msg = f"Updated archive thumbnail ({thumb_bytes / 1024:.1f} KB PNG-8)."
        if is_association_supported():
            msg += " Windows Explorer preview refreshed."
        self._status.showMessage(msg)

    def _on_open_dialog(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self, "Open PackNG Archive", "", "PackNG Archives (*.packng);;All Files (*)"
        )
        if selected:
            self.open_archive(Path(selected))

    def pack_folder_interactive(self, initial_folder: Path | None = None) -> None:
        """Open the Pack Folder dialog, run dual-progress packing, and load result."""
        pack_dlg = PackFolderDialog(
            initial_folder=initial_folder, settings=self._settings, parent=self
        )
        if pack_dlg.exec() != QDialog.DialogCode.Accepted:
            return

        src_dir = pack_dlg.input_folder
        out_path = pack_dlg.output_archive_path
        cfg = pack_dlg.build_config()
        open_review = pack_dlg.open_review_after

        # If overwriting the currently open archive (or packing split packages into its folder),
        # close it first so Windows allows atomic replace.
        if self._archive is not None and (
            self._archive.path.resolve() == out_path.resolve()
            or (
                (cfg.split_packages or cfg.split_subfolders)
                and self._archive.path.resolve().parent == out_path.resolve().parent
            )
        ):
            self._stop_prefetch()
            self._minimap_list.stop_loading()
            self._archive.close()
            self._archive = None
            self._compositor = None
            self._act_review_controls.setEnabled(False)
            self._act_set_thumbnail.setEnabled(False)

        prog_dlg = PackProgressDialog(src_dir, out_path, cfg, parent=self)
        result = prog_dlg.exec()
        if prog_dlg.was_cancelled:
            self._status.showMessage("Packing cancelled.")
            return
        if result != QDialog.DialogCode.Accepted or prog_dlg.error_message is not None:
            QMessageBox.critical(
                self,
                "Pack Failed",
                prog_dlg.error_message or "Packing did not complete.",
            )
            return

        stats = prog_dlg.stats
        created_paths = (
            [Path(p) for p in stats.output_paths]
            if stats is not None and stats.output_paths
            else [out_path]
        )
        if stats is not None:
            if cfg.split_packages or cfg.split_subfolders:
                summary = (
                    f"Saved {len(created_paths)} package(s) ({stats.variant_count} variants): "
                    f"{stats.source_bytes / 1e6:.2f} MB -> "
                    f"{stats.archive_bytes / 1e6:.2f} MB "
                    f"({stats.space_saved_percent:.1f}% saved, {stats.compression_ratio:.2f}x) "
                    f"in {stats.elapsed_seconds:.1f}s."
                )
            else:
                summary = (
                    f"Packed {stats.variant_count} variant(s) across {stats.scene_count} "
                    f"scene(s): {stats.source_bytes / 1e6:.2f} MB -> "
                    f"{stats.archive_bytes / 1e6:.2f} MB "
                    f"({stats.space_saved_percent:.1f}% saved, {stats.compression_ratio:.2f}x) "
                    f"in {stats.elapsed_seconds:.1f}s."
                )
            if stats.curated_duplicates:
                summary += f" Curated {len(stats.curated_duplicates)} duplicate(s)."
            self._status.showMessage(summary)

        self._pending_review_after_load = open_review and len(created_paths) == 1
        self.open_archive(created_paths[0])

    def open_control_review_dialog(self, scene_idx: int | None = None) -> None:
        """Open the large-preview Control Review & Naming wizard for the active archive."""
        if self._archive is None or self._compositor is None:
            return
        target_scene = self._scene_idx if scene_idx is None else scene_idx
        dlg = ControlReviewDialog(
            self._compositor, initial_scene_idx=target_scene, parent=self
        )
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.modified:
            self._mark_labels_dirty()
            self._on_save_labels()
            self._refresh_archive_mode_and_tabs()
            self._populate_scene_selector()
            self._switch_scene(dlg.current_scene_index, reset_fit=False)

    def _on_export_current(self) -> None:
        if self._archive is None or self._compositor is None or self._last_state is None:
            return
        state = self._last_state
        scene = self._compositor.get_scene(self._scene_idx)
        if state.is_exact and state.variant_index is not None:
            variant = scene.variants[state.variant_index]
            default_name = remap_output_path(variant.relative_path, "png").name
        else:
            variant = VariantSpec(
                variant_id=-1,
                relative_path="custom_mix.png",
                source_format="PNG",
                export_mode="RGBA",
                mtime_ns=None,
                pixel_sha256="",
                layer_ids=state.active_layer_ids,
                metadata=MetadataRef(),
            )
            default_name = "custom_mix.png"

        dest_str, _ = QFileDialog.getSaveFileName(
            self, "Export Lossless PNG", default_name, "PNG Images (*.png)"
        )
        if not dest_str:
            return
        rgba_pixels = (
            self._last_result.rgba_pixels
            if self._last_result is not None
            else self._compositor.render_layers(state.scene_index, state.active_layer_ids)
        )
        blobs = self._archive.load_metadata_blobs()
        export_opts = UnpackConfig(
            output_format="png", png_compress_level=self._png_export_level
        )
        save_variant_image(
            rgba_pixels,
            variant,
            blobs,
            Path(dest_str),
            options=export_opts,
        )
        if state.is_exact and variant.pixel_sha256:
            export_arr = convert_canvas_to_export_mode(
                rgba_pixels, variant.export_mode
            )
            digest = compute_pixel_sha256(export_arr)
            if digest == variant.pixel_sha256:
                self._status.showMessage(
                    f"Exported lossless PNG (zlib L{self._png_export_level}, "
                    f"SHA-256 pixel-exact verified) to {dest_str}"
                )
                return
        self._status.showMessage(
            f"Exported lossless PNG (zlib L{self._png_export_level}) to {dest_str}"
        )

    def _on_export_all(self) -> None:
        if self._archive is None:
            return
        out_dir = QFileDialog.getExistingDirectory(self, "Select Export Folder")
        if not out_dir:
            return
        try:
            written = unpack_archive(
                self._archive.path,
                Path(out_dir),
                options=UnpackConfig(
                    output_format="png", png_compress_level=self._png_export_level
                ),
            )
            QMessageBox.information(
                self,
                "Export Complete",
                f"Exported {len(written)} verified lossless PNGs "
                f"(zlib level {self._png_export_level}) to {out_dir}.",
            )
        except (ValueError, OSError) as exc:
            QMessageBox.critical(self, "Export Failed", str(exc))

    def _on_export_ora(self) -> None:
        if self._archive is None:
            return
        default_name = f"{self._archive.path.stem}_scene{self._scene_idx}.ora"
        dest_str, _ = QFileDialog.getSaveFileName(
            self, "Export OpenRaster (.ora)", default_name, "OpenRaster (*.ora)"
        )
        if not dest_str:
            return
        try:
            warnings = export_ora(
                self._archive.path, Path(dest_str), scene_index=self._scene_idx
            )
            msg = f"Exported OpenRaster to {dest_str}."
            if warnings:
                msg += "\n\nWarnings:\n" + "\n".join(warnings[:5])
            QMessageBox.information(self, "ORA Export Complete", msg)
        except (ValueError, OSError) as exc:
            QMessageBox.critical(self, "ORA Export Failed", str(exc))


def _format_scene_size_summary(
    source_bytes: int | None, packed_bytes: int
) -> str:
    packed_mb = packed_bytes / 1e6
    if source_bytes is not None and source_bytes > 0:
        src_mb = source_bytes / 1e6
        saved_pct = (1.0 - packed_bytes / source_bytes) * 100.0
        ratio = source_bytes / max(1, packed_bytes)
        return f"Size: {src_mb:.2f} MB -> {packed_mb:.2f} MB ({saved_pct:.2f}% saved, {ratio:.2f}x)"
    return f"Packed: {packed_mb:.2f} MB"


def _parse_rgb_setting(
    raw: str, default: tuple[int, int, int]
) -> tuple[int, int, int]:
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 3:
        return default
    try:
        r, g, b = (max(0, min(255, int(p))) for p in parts)
        return (r, g, b)
    except ValueError:
        return default


def _make_dashed_mask_icon() -> QIcon:
    pix = QPixmap(20, 20)
    pix.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pix)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
    pen = QPen(QColor(225, 230, 240))
    pen.setWidth(2)
    pen.setStyle(Qt.PenStyle.DashLine)
    painter.setPen(pen)
    painter.drawRect(3, 3, 14, 14)
    painter.end()
    return QIcon(pix)


def _make_checkerboard_brush() -> QBrush:
    tile = QPixmap(32, 32)
    tile.fill(QColor(42, 44, 50))
    painter = QPainter(tile)
    painter.fillRect(0, 0, 16, 16, QColor(56, 58, 66))
    painter.fillRect(16, 16, 16, 16, QColor(56, 58, 66))
    painter.end()
    return QBrush(tile)


def launch_viewer(
    archive_path: Path | None = None,
    splash: QSplashScreen | None = None,
) -> int:
    """Start the Qt application and show PackngViewerWindow."""
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    app.setStyleSheet(_DARK_STYLESHEET)
    window = PackngViewerWindow(initial_archive=archive_path)
    window.show()
    if splash is not None:
        splash.finish(window)
    return int(app.exec())


def main() -> int:
    """Entry point for the packng-view console script."""
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    return launch_viewer(target)


if __name__ == "__main__":
    raise SystemExit(main())
