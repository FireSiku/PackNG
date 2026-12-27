"""In-Viewer Pack Folder dialog, dual-progress runner, and Control Review wizard."""

from __future__ import annotations

import threading
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from PySide6.QtCore import QDir, QSettings, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QImage, QKeyEvent, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from packng.archive import pack_inputs
from packng.models import (
    ArchiveManifest,
    CodecName,
    ControlGroup,
    PackCancelledError,
    PackConfig,
    PackProgress,
    PackStats,
    ProgressMonitor,
    group_essential_controls,
    infer_default_variant_index,
    invert_toggle_group,
    move_control_section,
    move_toggle_within_section,
    reorder_control_options,
)
from packng.viewer.compositor import ArchiveCompositor

_REVIEW_PREVIEW_SIZE: int = 160
_REVIEW_ZOOM_SIZE: int = 480
_SCENE_NAMES_PAGE: int = -1
_RAM_BUDGET_MIN_MIB: int = 256
_RAM_BUDGET_MAX_MIB: int = 32768
_RAM_BUDGET_STEP_MIB: int = 256


def snap_ram_budget_mib(value: int) -> int:
    """Snap a RAM budget in MiB to the nearest multiple of 256 within [256, 32768].

    Args:
        value: Raw integer MiB value entered by the user.

    Returns:
        Nearest multiple of 256 MiB clamped to ``[256, 32768]``.
    """
    snapped = ((value + (_RAM_BUDGET_STEP_MIB // 2)) // _RAM_BUDGET_STEP_MIB) * _RAM_BUDGET_STEP_MIB
    return max(_RAM_BUDGET_MIN_MIB, min(_RAM_BUDGET_MAX_MIB, snapped))


class _RamBudgetSpinBox(QSpinBox):
    """RAM budget spinbox stepping and snapping cleanly to 256 MiB slices."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setRange(_RAM_BUDGET_MIN_MIB, _RAM_BUDGET_MAX_MIB)
        self.setSingleStep(_RAM_BUDGET_STEP_MIB)
        self.setSuffix(" MiB")
        self.setValue(4096)
        self.editingFinished.connect(self.snap_value)

    def snap_value(self) -> int:
        """Interpret pending text input and snap the current value to the nearest 256 MiB."""
        self.interpretText()
        snapped = snap_ram_budget_mib(int(self.value()))
        if int(self.value()) != snapped:
            self.setValue(snapped)
        return snapped

    def stepBy(self, steps: int) -> None:
        """Step up or down to the next 256 MiB slice."""
        if steps == 0:
            return
        self.interpretText()
        current = int(self.value())
        step = _RAM_BUDGET_STEP_MIB
        rem = current % step
        if rem == 0:
            target = current + steps * step
        elif steps > 0:
            target = (current - rem + step) + (steps - 1) * step
        else:
            target = (current - rem) + (steps + 1) * step
        self.setValue(max(_RAM_BUDGET_MIN_MIB, min(_RAM_BUDGET_MAX_MIB, target)))

    def keyPressEvent(self, event: QKeyEvent) -> None:
        """Treat unmodified Left/Right arrow keys as -256 / +256 MiB steps."""
        if event.modifiers() == Qt.KeyboardModifier.NoModifier:
            if event.key() == Qt.Key.Key_Left:
                self.stepBy(-1)
                event.accept()
                return
            if event.key() == Qt.Key.Key_Right:
                self.stepBy(1)
                event.accept()
                return
        super().keyPressEvent(event)


def _rgba_to_pixmap(rgba: np.ndarray) -> QPixmap:
    """Convert a contiguous RGBA uint8 NumPy array into an owned QPixmap."""
    contig = np.ascontiguousarray(rgba)
    height, width, _ = contig.shape
    qimg = QImage(
        contig.data, width, height, width * 4, QImage.Format.Format_RGBA8888
    ).copy()
    return QPixmap.fromImage(qimg)


def _to_native_path(raw: str | Path) -> str:
    """Format a filesystem path using native OS directory separators."""
    return QDir.toNativeSeparators(str(raw))


class PackFolderDialog(QDialog):
    """Configuration dialog for packing a local image folder into a .packng archive."""

    def __init__(
        self,
        initial_folder: Path | None = None,
        settings: QSettings | None = None,
        parent: QWidget | None = None,
    ) -> None:
        """Initialize the Pack Folder dialog with baseline and collapsible advanced options.

        Args:
            initial_folder: Optional pre-populated source image directory.
            settings: Optional QSettings used to remember default temp directory.
            parent: Optional parent Qt widget.
        """
        super().__init__(parent)
        self.setWindowTitle("Pack Folder into PackNG Archive")
        self.setMinimumWidth(560)
        self._settings = settings
        self._output_edited_manually: bool = False

        layout = QVBoxLayout(self)

        # Source & Destination
        io_group = QGroupBox("Source and Output", self)
        io_form = QFormLayout(io_group)

        self._input_edit = QLineEdit(self)
        self._input_edit.setPlaceholderText("Select folder containing image variants...")
        self._input_edit.textChanged.connect(self._on_input_changed)
        btn_browse_in = QPushButton("Browse...", self)
        btn_browse_in.clicked.connect(self._browse_input)
        in_row = QHBoxLayout()
        in_row.addWidget(self._input_edit, stretch=1)
        in_row.addWidget(btn_browse_in)
        io_form.addRow("Input Folder:", in_row)

        self._output_edit = QLineEdit(self)
        self._output_edit.setPlaceholderText("Output .packng file path...")
        self._output_edit.textEdited.connect(self._on_output_edited)
        btn_browse_out = QPushButton("Browse...", self)
        btn_browse_out.clicked.connect(self._browse_output)
        out_row = QHBoxLayout()
        out_row.addWidget(self._output_edit, stretch=1)
        out_row.addWidget(btn_browse_out)
        io_form.addRow("Output Archive:", out_row)
        layout.addWidget(io_group)

        # Baseline Scene Splitting
        split_group = QGroupBox("Scene Splitting", self)
        split_box = QVBoxLayout(split_group)
        self._auto_split_chk = QCheckBox(
            "Auto-split unrelated images at the same resolution", self
        )
        self._auto_split_chk.setChecked(True)
        self._auto_split_chk.toggled.connect(self._on_auto_split_toggled)
        split_box.addWidget(self._auto_split_chk)

        self._split_subfolders_chk = QCheckBox(
            "Force input subfolders into separate packages", self
        )
        self._split_subfolders_chk.setChecked(False)
        self._split_subfolders_chk.setToolTip(
            "Pack each top-level subfolder into its own .packng archive "
            "(nested subfolders stay inside their top-level folder's package)."
        )
        split_box.addWidget(self._split_subfolders_chk)

        self._split_packages_chk = QCheckBox(
            "Save all scenes as separate packages", self
        )
        self._split_packages_chk.setChecked(False)
        self._split_packages_chk.setToolTip(
            "Save each detected scene as its own .packng file in the output folder "
            "(named by subfolder, inferred filename prefix, or '<name> - <n>')."
        )
        split_box.addWidget(self._split_packages_chk)
        layout.addWidget(split_group)

        # Baseline Options
        base_group = QGroupBox("Options", self)
        base_form = QFormLayout(base_group)

        self._thumb_chk = QCheckBox("Include Explorer preview thumbnail", self)
        self._thumb_chk.setChecked(True)
        base_form.addRow(self._thumb_chk)

        self._review_after_chk = QCheckBox(
            "Open Control Review && Naming Wizard after packing", self
        )
        self._review_after_chk.setChecked(True)
        base_form.addRow(self._review_after_chk)

        self._codec_combo = QComboBox(base_group)
        self._codec_combo.addItem("Zstd-Filtered (Recommended)", "zstd-filtered")
        self._codec_combo.addItem("PNG Layers (Universal)", "png")
        self._codec_combo.addItem("JPEG XL Lossless (Max RGB Density)", "jxl-lossless")
        self._codec_combo.currentIndexChanged.connect(self._on_codec_changed)
        base_form.addRow("Layer Codec:", self._codec_combo)

        self._ram_spin = _RamBudgetSpinBox(self)
        base_form.addRow("RAM Budget:", self._ram_spin)
        layout.addWidget(base_group)

        # Collapsible Advanced Settings
        self._advanced_toggle_btn = QPushButton("> Advanced Settings", self)
        self._advanced_toggle_btn.setCheckable(True)
        self._advanced_toggle_btn.setChecked(False)
        self._advanced_toggle_btn.setStyleSheet(
            "text-align: left; font-weight: 600; padding: 6px 10px;"
        )
        self._advanced_toggle_btn.toggled.connect(self._on_advanced_toggled)
        layout.addWidget(self._advanced_toggle_btn)

        self._advanced_panel = QWidget(self)
        adv_panel_layout = QVBoxLayout(self._advanced_panel)
        adv_panel_layout.setContentsMargins(0, 2, 0, 0)

        adv_note = QLabel(
            "Under most situations these settings should not be changed. "
            "Default Zstd-Filtered (Level 16) with duplicate curation and "
            "SHA-256 verification is recommended.",
            self._advanced_panel,
        )
        adv_note.setWordWrap(True)
        adv_note.setStyleSheet("color: #aeb5c2; font-style: italic; padding: 2px 4px;")
        adv_panel_layout.addWidget(adv_note)

        # Compression settings (Advanced)
        comp_group = QGroupBox("Compression", self._advanced_panel)
        comp_form = QFormLayout(comp_group)

        self._level_spin = QSpinBox(comp_group)
        self._level_spin.setRange(1, 22)
        self._level_spin.setValue(16)
        comp_form.addRow("Compression Level:", self._level_spin)
        adv_panel_layout.addWidget(comp_group)

        # Duplicate curation (Advanced)
        dedupe_group = QGroupBox("Duplicate Curation", self._advanced_panel)
        dedupe_box = QVBoxLayout(dedupe_group)
        self._dedupe_exact_chk = QCheckBox(
            "Deduplicate exact pixel-identical copies", dedupe_group
        )
        self._dedupe_exact_chk.setChecked(True)
        self._dedupe_lower_res_chk = QCheckBox(
            "Deduplicate lower-resolution downscaled copies", dedupe_group
        )
        self._dedupe_lower_res_chk.setChecked(True)
        self._dedupe_lossy_chk = QCheckBox(
            "Deduplicate same-resolution lossy re-encodes (keep lossless or higher bitrate)",
            dedupe_group,
        )
        self._dedupe_lossy_chk.setChecked(True)
        dedupe_box.addWidget(self._dedupe_exact_chk)
        dedupe_box.addWidget(self._dedupe_lower_res_chk)
        dedupe_box.addWidget(self._dedupe_lossy_chk)
        adv_panel_layout.addWidget(dedupe_group)

        # Similarity thresholds, verification & spill storage (Advanced)
        tuning_group = QGroupBox(
            "Thresholds, Verification and Temp Storage", self._advanced_panel
        )
        tuning_form = QFormLayout(tuning_group)

        self._diff_thr_spin = QDoubleSpinBox(tuning_group)
        self._diff_thr_spin.setRange(0.0, 1.0)
        self._diff_thr_spin.setSingleStep(0.01)
        self._diff_thr_spin.setDecimals(2)
        self._diff_thr_spin.setValue(0.95)
        tuning_form.addRow("Scene Diff Threshold:", self._diff_thr_spin)

        self._edge_thr_spin = QDoubleSpinBox(tuning_group)
        self._edge_thr_spin.setRange(0.0, 1.0)
        self._edge_thr_spin.setSingleStep(0.05)
        self._edge_thr_spin.setDecimals(2)
        self._edge_thr_spin.setValue(0.45)
        tuning_form.addRow("Scene Edge Threshold:", self._edge_thr_spin)

        self._verify_chk = QCheckBox(
            "Verify 100% SHA-256 pixel integrity after packing", tuning_group
        )
        self._verify_chk.setChecked(True)
        tuning_form.addRow(self._verify_chk)

        self._temp_dir_edit = QLineEdit(tuning_group)
        self._temp_dir_edit.setPlaceholderText("System temp directory (default)")
        if self._settings is not None:
            saved_tmp = str(self._settings.value("pack_temp_dir", "", type=str)).strip()
            if saved_tmp:
                self._temp_dir_edit.setText(_to_native_path(saved_tmp))
        btn_browse_tmp = QPushButton("Browse...", tuning_group)
        btn_browse_tmp.clicked.connect(self._browse_temp_dir)
        tmp_row = QHBoxLayout()
        tmp_row.addWidget(self._temp_dir_edit, stretch=1)
        tmp_row.addWidget(btn_browse_tmp)
        tuning_form.addRow("Temp Spill Folder:", tmp_row)
        adv_panel_layout.addWidget(tuning_group)

        self._advanced_panel.setVisible(False)
        layout.addWidget(self._advanced_panel)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            self,
        )
        ok_btn = buttons.button(QDialogButtonBox.StandardButton.Ok)
        if ok_btn is not None:
            ok_btn.setText("Pack Archive")
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        if initial_folder is not None:
            self.set_input_folder(initial_folder)

    def set_input_folder(self, folder: Path) -> None:
        """Populate input folder and auto-derive default output .packng path."""
        resolved = folder.resolve()
        self._input_edit.setText(_to_native_path(resolved))
        if not self._output_edited_manually:
            default_out = resolved.parent / f"{resolved.name}.packng"
            self._output_edit.setText(_to_native_path(default_out))

    @property
    def input_folder(self) -> Path:
        """Return selected input directory path."""
        return Path(self._input_edit.text().strip())

    @property
    def output_archive_path(self) -> Path:
        """Return destination .packng archive path."""
        raw = self._output_edit.text().strip()
        path = Path(raw)
        if path.suffix.lower() != ".packng":
            path = path.with_suffix(path.suffix + ".packng")
        return path

    @property
    def open_review_after(self) -> bool:
        """Return True if the Control Review wizard should open after packing."""
        return self._review_after_chk.isChecked()

    def build_config(self) -> PackConfig:
        """Build a validated PackConfig reflecting current dialog settings."""
        codec_val = str(self._codec_combo.currentData())
        if codec_val == "png":
            codec: CodecName = "png"
        elif codec_val == "jxl-lossless":
            codec = "jxl-lossless"
        else:
            codec = "zstd-filtered"
        ram_mib = self._ram_spin.snap_value()
        temp_text = self._temp_dir_edit.text().strip()
        return PackConfig(
            codec=codec,
            compression_level=int(self._level_spin.value()),
            auto_split_scenes=self._auto_split_chk.isChecked(),
            split_subfolders=self._split_subfolders_chk.isChecked(),
            split_packages=self._split_packages_chk.isChecked(),
            scene_diff_threshold=float(self._diff_thr_spin.value()),
            scene_edge_threshold=float(self._edge_thr_spin.value()),
            ram_budget_bytes=ram_mib * 1024 * 1024,
            include_thumbnail=self._thumb_chk.isChecked(),
            verify_after_pack=self._verify_chk.isChecked(),
            dedupe_exact=self._dedupe_exact_chk.isChecked(),
            dedupe_lower_res=self._dedupe_lower_res_chk.isChecked(),
            dedupe_lossy_reencodes=self._dedupe_lossy_chk.isChecked(),
            temp_dir=temp_text if temp_text else None,
        )

    def _on_input_changed(self, text: str) -> None:
        stripped = text.strip()
        if not stripped or self._output_edited_manually:
            return
        folder = Path(stripped)
        if folder.name:
            self._output_edit.setText(
                _to_native_path(folder.parent / f"{folder.name}.packng")
            )

    def _on_output_edited(self, _text: str) -> None:
        self._output_edited_manually = True

    def _on_advanced_toggled(self, expanded: bool) -> None:
        self._advanced_panel.setVisible(expanded)
        self._advanced_toggle_btn.setText(
            "v Advanced Settings" if expanded else "> Advanced Settings"
        )
        self.adjustSize()

    def _on_codec_changed(self, _index: int) -> None:
        codec = str(self._codec_combo.currentData())
        if codec == "png":
            self._level_spin.setRange(0, 9)
            self._level_spin.setValue(6)
        elif codec == "jxl-lossless":
            self._level_spin.setRange(1, 9)
            self._level_spin.setValue(7)
        else:
            self._level_spin.setRange(1, 22)
            self._level_spin.setValue(16)

    def _on_auto_split_toggled(self, checked: bool) -> None:
        self._diff_thr_spin.setEnabled(checked)
        self._edge_thr_spin.setEnabled(checked)

    def _browse_input(self) -> None:
        start_dir = self._input_edit.text().strip()
        chosen = QFileDialog.getExistingDirectory(
            self, "Select Folder to Pack", start_dir
        )
        if chosen:
            self.set_input_folder(Path(chosen))

    def _browse_output(self) -> None:
        start_path = self._output_edit.text().strip()
        chosen, _ = QFileDialog.getSaveFileName(
            self,
            "Save PackNG Archive As",
            start_path,
            "PackNG Archives (*.packng);;All Files (*)",
        )
        if chosen:
            self._output_edited_manually = True
            self._output_edit.setText(_to_native_path(chosen))

    def _browse_temp_dir(self) -> None:
        start_dir = self._temp_dir_edit.text().strip()
        chosen = QFileDialog.getExistingDirectory(
            self, "Select Temporary Spill Directory", start_dir
        )
        if chosen:
            self._temp_dir_edit.setText(_to_native_path(chosen))

    def _on_accept(self) -> None:
        src = self.input_folder
        if not str(src) or not src.is_dir():
            QMessageBox.warning(
                self, "Invalid Folder", "Please select an existing input folder."
            )
            return
        raw_out = self._output_edit.text().strip()
        if not raw_out:
            QMessageBox.warning(
                self, "Missing Output", "Please specify an output .packng path."
            )
            return
        self._ram_spin.snap_value()
        out = self.output_archive_path
        multi_pkg = (
            self._split_packages_chk.isChecked()
            or self._split_subfolders_chk.isChecked()
        )
        if not multi_pkg and out.exists():
            answer = QMessageBox.question(
                self,
                "Overwrite Archive?",
                f"'{out.name}' already exists. Overwrite it?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        if self._settings is not None:
            self._settings.setValue("pack_temp_dir", self._temp_dir_edit.text().strip())
        self.accept()


class PackWorker(QThread):
    """Background worker executing pack_inputs with dual-bar progress and cancel."""

    progress_updated = Signal(object)
    pack_succeeded = Signal(object)
    pack_failed = Signal(str)
    pack_cancelled = Signal()

    def __init__(
        self,
        input_dir: Path,
        output_path: Path,
        config: PackConfig,
        parent: QWidget | None = None,
    ) -> None:
        """Initialize the background packing thread."""
        super().__init__(parent)
        self._input_dir = input_dir
        self._output_path = output_path
        self._config = config
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        """Request cooperative cancellation of the active pack job."""
        self._cancel_event.set()

    def run(self) -> None:
        """Run pack_inputs and emit progress, result, cancellation, or error."""
        monitor = ProgressMonitor(
            on_progress=self.progress_updated.emit,
            cancel_event=self._cancel_event,
        )
        try:
            stats = pack_inputs(
                [self._input_dir],
                self._output_path,
                config=self._config,
                monitor=monitor,
            )
        except PackCancelledError:
            self.pack_cancelled.emit()
        except Exception as exc:
            self.pack_failed.emit(str(exc))
        else:
            self.pack_succeeded.emit(stats)


class PackProgressDialog(QDialog):
    """Modal dual-progress dialog showing overall and per-step packing progress."""

    def __init__(
        self,
        input_dir: Path,
        output_path: Path,
        config: PackConfig,
        parent: QWidget | None = None,
    ) -> None:
        """Initialize dual progress bars and launch the background pack worker."""
        super().__init__(parent)
        self.setWindowTitle(f"Packing {output_path.name}")
        self.setMinimumWidth(480)
        self.setModal(True)

        self.stats: PackStats | None = None
        self.error_message: str | None = None
        self.was_cancelled: bool = False
        self._start_time: float = time.perf_counter()

        layout = QVBoxLayout(self)

        self._overall_label = QLabel("Overall Progress:", self)
        self._overall_bar = QProgressBar(self)
        self._overall_bar.setRange(0, 1000)
        self._overall_bar.setValue(0)
        self._overall_bar.setFormat("%p%")
        layout.addWidget(self._overall_label)
        layout.addWidget(self._overall_bar)

        self._step_phase_label = QLabel("Current Step: Preparing...", self)
        self._step_detail_label = QLabel(f"Input: {input_dir.name}", self)
        self._step_detail_label.setStyleSheet("color: #aeb5c2;")
        self._step_bar = QProgressBar(self)
        self._step_bar.setRange(0, 0)
        layout.addWidget(self._step_phase_label)
        layout.addWidget(self._step_detail_label)
        layout.addWidget(self._step_bar)

        footer = QHBoxLayout()
        self._elapsed_label = QLabel("Elapsed: 00:00", self)
        self._cancel_btn = QPushButton("Cancel", self)
        self._cancel_btn.clicked.connect(self._on_cancel_clicked)
        footer.addWidget(self._elapsed_label)
        footer.addStretch(1)
        footer.addWidget(self._cancel_btn)
        layout.addLayout(footer)

        self._timer = QTimer(self)
        self._timer.setInterval(500)
        self._timer.timeout.connect(self._update_elapsed)
        self._timer.start()

        self._worker = PackWorker(input_dir, output_path, config, self)
        self._worker.progress_updated.connect(self.apply_progress)
        self._worker.pack_succeeded.connect(self._on_succeeded)
        self._worker.pack_failed.connect(self._on_failed)
        self._worker.pack_cancelled.connect(self._on_cancelled)
        self._worker.start()

    def apply_progress(self, progress: object) -> None:
        """Update overall and current-step progress bars from a PackProgress event."""
        if not isinstance(progress, PackProgress):
            return
        self._overall_bar.setMaximum(max(1, progress.overall_total))
        self._overall_bar.setValue(
            max(0, min(progress.overall_done, progress.overall_total))
        )
        self._step_phase_label.setText(f"Current Step: {progress.phase}")
        self._step_detail_label.setText(progress.message)
        if progress.step_total <= 0:
            self._step_bar.setRange(0, 0)
        else:
            self._step_bar.setRange(0, progress.step_total)
            self._step_bar.setValue(
                max(0, min(progress.step_done, progress.step_total))
            )
            self._step_bar.setFormat(
                "%p%" if progress.step_is_percent else "%v / %m (%p%)"
            )

    def _update_elapsed(self) -> None:
        secs = int(time.perf_counter() - self._start_time)
        mins, rem = divmod(secs, 60)
        self._elapsed_label.setText(f"Elapsed: {mins:02d}:{rem:02d}")

    def _on_cancel_clicked(self) -> None:
        self._cancel_btn.setEnabled(False)
        self._cancel_btn.setText("Cancelling...")
        self._worker.cancel()

    def _on_succeeded(self, stats: object) -> None:
        self._timer.stop()
        if isinstance(stats, PackStats):
            self.stats = stats
        self._worker.wait(2000)
        self.accept()

    def _on_failed(self, error_msg: str) -> None:
        self._timer.stop()
        self.error_message = error_msg
        self._worker.wait(2000)
        self.reject()

    def _on_cancelled(self) -> None:
        self._timer.stop()
        self.was_cancelled = True
        self._worker.wait(2000)
        self.reject()

    def reject(self) -> None:
        """Ensure background worker stops cooperatively if dialog is closed."""
        if self._worker.isRunning():
            self._on_cancel_clicked()
            return
        super().reject()


class _ZoomPreviewDialog(QDialog):
    """Lightweight popup showing a larger full-variant preview when clicking a card."""

    def __init__(
        self, title: str, rgba: np.ndarray, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        layout = QVBoxLayout(self)
        img_lbl = QLabel(self)
        img_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        img_lbl.setPixmap(_rgba_to_pixmap(rgba))
        layout.addWidget(img_lbl)
        close_btn = QPushButton("Close", self)
        close_btn.clicked.connect(self.accept)
        layout.addWidget(close_btn, alignment=Qt.AlignmentFlag.AlignRight)


class _ClickableThumbLabel(QLabel):
    """QLabel emitting a clicked signal for thumbnail cards."""

    clicked = Signal()

    def mousePressEvent(self, event: object) -> None:
        self.clicked.emit()
        super().mousePressEvent(event)  # type: ignore[arg-type]


class ControlReviewDialog(QDialog):
    """Wizard dialog for renaming scenes and renaming/reordering scene control groups.

    For multi-scene archives (or archives without inferred groups), provides a
    single Scene Names page displaying image previews and inline rename inputs
    for every scene, while filtering 0-group scenes out of control-group review.
    """

    def __init__(
        self,
        compositor: ArchiveCompositor,
        initial_scene_idx: int = 0,
        parent: QWidget | None = None,
    ) -> None:
        """Initialize the Control Review & Naming Wizard.

        Args:
            compositor: Active ArchiveCompositor whose in-memory manifest is edited.
            initial_scene_idx: Scene index to open first.
            parent: Optional parent Qt widget.
        """
        super().__init__(parent)
        self.setWindowTitle("Review & Label Scene Controls")
        self.resize(960, 720)
        self._compositor = compositor
        self._original_manifest: ArchiveManifest = compositor.manifest
        self._scene_idx: int = max(
            0, min(initial_scene_idx, compositor.scene_count() - 1)
        )
        self._reviewable_scenes: list[int] = [
            idx
            for idx in range(compositor.scene_count())
            if compositor.ordered_controls(idx)[0]
        ]
        # step_idx indexes visual control sections 0..S-1 of the active reviewable scene.
        self._step_idx: int = 0
        self._on_scene_names_page: bool = False
        self._focus_scene_idx: int | None = None
        self._modified: bool = False
        self._group_name_edit: QLineEdit | None = None
        self._option_edits: list[QLineEdit] = []
        self._toggle_row_edits: list[tuple[str, QLineEdit]] = []
        self._scene_name_edits: list[tuple[int, QLineEdit]] = []
        self._syncing: bool = False

        layout = QVBoxLayout(self)

        # Header: page/scene picker + inline scene name (for single-scene review)
        header = QHBoxLayout()
        header.addWidget(QLabel("Scene:", self))
        self._scene_combo = QComboBox(self)
        self._scene_combo.currentIndexChanged.connect(self._on_scene_combo_changed)
        header.addWidget(self._scene_combo, stretch=1)

        self._scene_label_caption = QLabel("Scene Label:", self)
        self._scene_label_edit = QLineEdit(self)
        self._scene_label_edit.textEdited.connect(self._on_scene_label_edited)
        header.addWidget(self._scene_label_caption)
        header.addWidget(self._scene_label_edit, stretch=1)
        layout.addLayout(header)

        self._step_header_label = QLabel(self)
        self._step_header_label.setStyleSheet(
            "font-size: 15px; font-weight: 600; padding: 4px 0;"
        )
        layout.addWidget(self._step_header_label)

        self._step_hint_label = QLabel(self)
        self._step_hint_label.setWordWrap(True)
        self._step_hint_label.setStyleSheet("color: #aeb5c2; padding-bottom: 4px;")
        layout.addWidget(self._step_hint_label)

        # Scrollable main body
        self._scroll = QScrollArea(self)
        self._scroll.setWidgetResizable(True)
        self._body_container = QWidget(self._scroll)
        self._body_layout = QVBoxLayout(self._body_container)
        self._scroll.setWidget(self._body_container)
        layout.addWidget(self._scroll, stretch=1)

        # Footer navigation
        footer = QHBoxLayout()
        self._back_btn = QPushButton("< Back", self)
        self._back_btn.clicked.connect(self._on_back)
        self._next_btn = QPushButton("Next >", self)
        self._next_btn.setDefault(True)
        self._next_btn.clicked.connect(self._on_next)
        self._skip_save_btn = QPushButton("Skip Remaining && Save", self)
        self._skip_save_btn.clicked.connect(self._on_save_and_close)
        self._cancel_btn = QPushButton("Cancel (Discard)", self)
        self._cancel_btn.clicked.connect(self._on_discard_and_close)

        footer.addWidget(self._back_btn)
        footer.addWidget(self._next_btn)
        footer.addStretch(1)
        footer.addWidget(self._skip_save_btn)
        footer.addWidget(self._cancel_btn)
        layout.addLayout(footer)

        self._populate_scene_combo()
        open_on_names = (
            self._scene_idx not in self._reviewable_scenes
            or (self._has_scene_names_page() and self._scene_idx == 0)
        )
        if open_on_names:
            self._load_scene_names_page(focus_scene_idx=self._scene_idx)
        else:
            self._load_scene(self._scene_idx)

    @property
    def modified(self) -> bool:
        """Return True if any label, default anchor, or order was changed."""
        return self._modified

    @property
    def current_scene_index(self) -> int:
        """Return active scene index inside the wizard."""
        return self._scene_idx

    @property
    def current_step_index(self) -> int:
        """Return active essential group index inside the current scene."""
        return self._step_idx

    @property
    def on_scene_names_page(self) -> bool:
        """Return True when the wizard is showing the all-scenes naming overview."""
        return self._on_scene_names_page

    def _has_scene_names_page(self) -> bool:
        return (
            self._compositor.scene_count() > 1 or len(self._reviewable_scenes) == 0
        )

    def _populate_scene_combo(self) -> None:
        self._syncing = True
        self._scene_combo.clear()
        if self._has_scene_names_page():
            total = self._compositor.scene_count()
            self._scene_combo.addItem(
                f"Scene Names (All {total} scene(s))",
                _SCENE_NAMES_PAGE,
            )
        for idx in self._reviewable_scenes:
            sc = self._compositor.get_scene(idx)
            ess, _ = self._compositor.ordered_controls(idx)
            sec_count = len(group_essential_controls(ess))
            self._scene_combo.addItem(
                f"{idx + 1}. {sc.label} ({len(sc.variants)} vars, {sec_count} groups)",
                idx,
            )
        target_data = _SCENE_NAMES_PAGE if self._on_scene_names_page else self._scene_idx
        combo_idx = self._scene_combo.findData(target_data)
        if combo_idx >= 0:
            self._scene_combo.setCurrentIndex(combo_idx)
        self._syncing = False

    def _load_scene_names_page(self, focus_scene_idx: int | None = None) -> None:
        self._on_scene_names_page = True
        self._step_idx = 0
        self._focus_scene_idx = focus_scene_idx
        self._syncing = True
        combo_idx = self._scene_combo.findData(_SCENE_NAMES_PAGE)
        if combo_idx >= 0:
            self._scene_combo.setCurrentIndex(combo_idx)
        self._scene_label_caption.setVisible(False)
        self._scene_label_edit.setVisible(False)
        self._syncing = False
        self._render_current_step()

    def _load_scene(self, scene_idx: int, step_idx: int = 0) -> None:
        self._on_scene_names_page = False
        self._scene_idx = scene_idx
        self._step_idx = step_idx
        scene = self._compositor.get_scene(scene_idx)
        self._syncing = True
        combo_idx = self._scene_combo.findData(scene_idx)
        if combo_idx >= 0:
            self._scene_combo.setCurrentIndex(combo_idx)
        self._scene_label_caption.setVisible(True)
        self._scene_label_edit.setVisible(True)
        self._scene_label_edit.setText(scene.label)
        self._syncing = False
        self._render_current_step()

    def _on_scene_combo_changed(self, combo_idx: int) -> None:
        if self._syncing or combo_idx < 0:
            return
        self._commit_active_edits()
        target = self._scene_combo.itemData(combo_idx)
        if target == _SCENE_NAMES_PAGE:
            self._load_scene_names_page()
        elif isinstance(target, int):
            self._load_scene(target)

    def _on_scene_label_edited(self, text: str) -> None:
        if self._syncing or self._on_scene_names_page:
            return
        cleaned = text.strip()
        if not cleaned:
            return
        scene = self._compositor.get_scene(self._scene_idx)
        if cleaned != scene.label:
            self._compositor.update_scene_labels(
                self._scene_idx, scene.controls, new_scene_label=cleaned
            )
            self._modified = True
            self._populate_scene_combo()

    def _clear_body(self) -> None:
        self._group_name_edit = None
        self._option_edits = []
        self._toggle_row_edits = []
        self._scene_name_edits = []
        while self._body_layout.count():
            item = self._body_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
            sub_layout = item.layout()
            if sub_layout is not None:
                self._clear_layout(sub_layout)

    def _clear_layout(self, target_layout: object) -> None:
        if not isinstance(target_layout, (QHBoxLayout, QVBoxLayout, QGridLayout)):
            return
        while target_layout.count():
            item = target_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
            nested = item.layout()
            if nested is not None:
                self._clear_layout(nested)

    def _render_current_step(self) -> None:
        self._clear_body()
        if self._on_scene_names_page:
            self._render_scene_names_page()
            self._back_btn.setEnabled(False)
            self._next_btn.setText(
                "Review Controls >" if self._reviewable_scenes else "Finish && Save"
            )
            return

        essential, _ = self._compositor.ordered_controls(self._scene_idx)
        sections = group_essential_controls(essential)
        if not sections:
            self._load_scene_names_page(focus_scene_idx=self._scene_idx)
            return

        self._step_idx = max(0, min(self._step_idx, len(sections) - 1))
        section = sections[self._step_idx]
        if section.kind == "toggles":
            self._render_toggles_section_step(
                section.groups, self._step_idx, len(sections)
            )
        else:
            self._render_group_step(section.groups[0], self._step_idx, len(sections))

        rev_pos = (
            self._reviewable_scenes.index(self._scene_idx)
            if self._scene_idx in self._reviewable_scenes
            else -1
        )
        has_prev = (
            self._step_idx > 0
            or rev_pos > 0
            or self._has_scene_names_page()
        )
        has_next_scene = rev_pos >= 0 and rev_pos + 1 < len(self._reviewable_scenes)
        self._back_btn.setEnabled(has_prev)
        is_last_step = self._step_idx >= len(sections) - 1
        if is_last_step and has_next_scene:
            self._next_btn.setText("Next Scene >")
        elif is_last_step:
            self._next_btn.setText("Finish && Save")
        else:
            self._next_btn.setText("Next Group >")

    def _render_scene_names_page(self) -> None:
        total = self._compositor.scene_count()
        self._step_header_label.setText(f"Scene Names ({total} scene(s))")
        if self._reviewable_scenes:
            self._step_hint_label.setText(
                "Rename scenes directly (press Tab to jump to the next scene) or "
                "click any preview to zoom. Scenes without control groups are "
                "renamed here and skipped during control review."
            )
        else:
            self._step_hint_label.setText(
                "No inferred control groups were found in this archive. Rename "
                "scenes below or click any preview to zoom."
            )

        grid = QGridLayout()
        grid.setSpacing(12)
        cols = 3 if total <= 6 else 4
        focus_edit: QLineEdit | None = None
        for idx in range(total):
            card, line_edit = self._build_scene_name_card(idx)
            self._scene_name_edits.append((idx, line_edit))
            grid.addWidget(card, idx // cols, idx % cols)
            if idx == self._focus_scene_idx:
                focus_edit = line_edit
        self._body_layout.addLayout(grid)
        self._body_layout.addStretch(1)

        target_edit = focus_edit or (
            self._scene_name_edits[0][1] if self._scene_name_edits else None
        )
        if target_edit is not None:
            target_edit.setFocus()
            target_edit.selectAll()

    def _build_scene_name_card(self, scene_idx: int) -> tuple[QFrame, QLineEdit]:
        scene = self._compositor.get_scene(scene_idx)
        ess, _ = self._compositor.ordered_controls(scene_idx)
        card = QFrame(self._body_container)
        card.setObjectName("reviewCard")
        card.setStyleSheet(
            "QFrame#reviewCard { background-color: #26282e; border: 1px solid #3a3d45; "
            "border-radius: 6px; }"
        )
        vbox = QVBoxLayout(card)
        vbox.setContentsMargins(10, 10, 10, 10)
        vbox.setSpacing(6)

        slot_lbl = QLabel(
            f"Scene {scene_idx + 1} - {len(scene.variants)} var(s), {len(ess)} group(s)",
            card,
        )
        slot_lbl.setObjectName("reviewSlot")
        slot_lbl.setStyleSheet(
            "QLabel#reviewSlot { border: none; background: transparent; "
            "color: #9aa4b4; font-size: 12px; }"
        )
        vbox.addWidget(slot_lbl)

        default_v_idx = infer_default_variant_index(scene.controls, len(scene.variants))
        if default_v_idx is None:
            default_v_idx = 0
        thumb_arr = self._compositor.generate_variant_thumbnail(
            scene_idx, default_v_idx, max_size=_REVIEW_PREVIEW_SIZE
        )
        img_lbl = _ClickableThumbLabel(card)
        img_lbl.setObjectName("reviewThumb")
        img_lbl.setFixedSize(_REVIEW_PREVIEW_SIZE, _REVIEW_PREVIEW_SIZE)
        img_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        img_lbl.setCursor(Qt.CursorShape.PointingHandCursor)
        img_lbl.setToolTip("Click to inspect a larger preview of this scene")
        img_lbl.setStyleSheet(
            "QLabel#reviewThumb { border: none; background-color: #181a1f; }"
        )
        img_lbl.setPixmap(_rgba_to_pixmap(thumb_arr))
        img_lbl.clicked.connect(
            lambda s_idx=scene_idx, v_idx=default_v_idx, lbl=scene.label: (
                self._show_scene_zoom(s_idx, v_idx, lbl)
            )
        )
        vbox.addWidget(img_lbl, alignment=Qt.AlignmentFlag.AlignCenter)

        name_edit = QLineEdit(scene.label, card)
        name_edit.setPlaceholderText("Scene name...")
        vbox.addWidget(name_edit)
        return card, name_edit

    def _show_scene_zoom(self, scene_idx: int, variant_idx: int, label: str) -> None:
        zoom_rgba = self._compositor.generate_variant_thumbnail(
            scene_idx, variant_idx, max_size=_REVIEW_ZOOM_SIZE
        )
        dlg = _ZoomPreviewDialog(f"Preview: {label}", zoom_rgba, self)
        dlg.exec()

    def _render_group_step(
        self, group: ControlGroup, sec_idx: int, num_sections: int
    ) -> None:
        self._step_header_label.setText(
            f"Step {sec_idx + 1} of {num_sections}: {group.label} "
            f"(Radio Group, {len(group.options)} options)"
        )
        self._step_hint_label.setText(
            "Type new names directly (press Tab to jump to the next option). "
            "Use < / > or Set Default to reorder options, or click any preview to zoom."
        )

        # Group header bar
        grp_bar = QHBoxLayout()
        grp_bar.addWidget(QLabel("Group Name:", self._body_container))
        self._group_name_edit = QLineEdit(group.label, self._body_container)
        grp_bar.addWidget(self._group_name_edit, stretch=1)

        if num_sections > 1:
            up_btn = QPushButton("Move Group Up", self._body_container)
            up_btn.setEnabled(sec_idx > 0)
            up_btn.clicked.connect(lambda: self._move_current_section(-1))
            down_btn = QPushButton("Move Group Down", self._body_container)
            down_btn.setEnabled(sec_idx < num_sections - 1)
            down_btn.clicked.connect(lambda: self._move_current_section(1))
            grp_bar.addWidget(up_btn)
            grp_bar.addWidget(down_btn)

        self._body_layout.addLayout(grp_bar)

        # Option preview cards grid
        grid = QGridLayout()
        grid.setSpacing(12)
        cols = 3 if len(group.options) <= 6 else 4
        for opt_idx, _opt in enumerate(group.options):
            card, line_edit = self._build_option_card(group, opt_idx)
            self._option_edits.append(line_edit)
            grid.addWidget(card, opt_idx // cols, opt_idx % cols)
        self._body_layout.addLayout(grid)
        self._body_layout.addStretch(1)

        if self._option_edits:
            self._option_edits[0].setFocus()
            self._option_edits[0].selectAll()

    def _render_toggles_section_step(
        self,
        toggles: tuple[ControlGroup, ...],
        sec_idx: int,
        num_sections: int,
    ) -> None:
        self._step_header_label.setText(
            f"Step {sec_idx + 1} of {num_sections}: On/Off Toggles "
            f"({len(toggles)} toggle(s))"
        )
        self._step_hint_label.setText(
            "Each row keeps a toggle's OFF (Default) and ON (Active) previews paired. "
            "Rename toggles directly, swap OFF/ON per row, or move a pair Up/Down."
        )

        grp_bar = QHBoxLayout()
        title_lbl = QLabel("Group: On/Off Toggles", self._body_container)
        title_lbl.setStyleSheet("font-weight: 600;")
        grp_bar.addWidget(title_lbl)
        grp_bar.addStretch(1)

        if num_sections > 1:
            up_btn = QPushButton("Move Group Up", self._body_container)
            up_btn.setEnabled(sec_idx > 0)
            up_btn.clicked.connect(lambda: self._move_current_section(-1))
            down_btn = QPushButton("Move Group Down", self._body_container)
            down_btn.setEnabled(sec_idx < num_sections - 1)
            down_btn.clicked.connect(lambda: self._move_current_section(1))
            grp_bar.addWidget(up_btn)
            grp_bar.addWidget(down_btn)

        self._body_layout.addLayout(grp_bar)

        rows_grid = QGridLayout()
        rows_grid.setSpacing(12)
        num_toggles = len(toggles)
        for row_idx, toggle in enumerate(toggles):
            row_card, name_edit = self._build_toggle_pair_row(
                toggle, row_idx, num_toggles
            )
            self._toggle_row_edits.append((toggle.group_id, name_edit))
            rows_grid.addWidget(row_card, row_idx, 0)
        self._body_layout.addLayout(rows_grid)
        self._body_layout.addStretch(1)

        if self._toggle_row_edits:
            self._toggle_row_edits[0][1].setFocus()
            self._toggle_row_edits[0][1].selectAll()

    def _build_toggle_pair_row(
        self,
        toggle: ControlGroup,
        row_idx: int,
        row_total: int,
    ) -> tuple[QFrame, QLineEdit]:
        row_card = QFrame(self._body_container)
        row_card.setObjectName("reviewToggleRow")
        row_card.setStyleSheet(
            "QFrame#reviewToggleRow { background-color: #212329; "
            "border: 1px solid #3a3d45; border-radius: 6px; }"
        )
        row_vbox = QVBoxLayout(row_card)
        row_vbox.setContentsMargins(10, 10, 10, 10)
        row_vbox.setSpacing(8)

        ctrl_bar = QHBoxLayout()
        idx_lbl = QLabel(f"Toggle #{row_idx + 1}:", row_card)
        idx_lbl.setObjectName("reviewSlot")
        idx_lbl.setStyleSheet(
            "QLabel#reviewSlot { border: none; background: transparent; "
            "color: #9aa4b4; font-size: 12px; font-weight: 600; }"
        )
        ctrl_bar.addWidget(idx_lbl)

        on_opt = toggle.options[1]
        name_edit = QLineEdit(on_opt.label, row_card)
        name_edit.setPlaceholderText("Toggle name...")
        ctrl_bar.addWidget(name_edit, stretch=1)

        swap_btn = QPushButton("Swap OFF/ON", row_card)
        swap_btn.setToolTip("Flip OFF and ON states for this toggle only")
        swap_btn.clicked.connect(
            lambda _chk=False, gid=toggle.group_id: self._invert_toggle_by_id(gid)
        )
        ctrl_bar.addWidget(swap_btn)

        if row_total > 1:
            up_btn = QPushButton("Up", row_card)
            up_btn.setToolTip("Move this toggle pair up")
            up_btn.setEnabled(row_idx > 0)
            up_btn.clicked.connect(
                lambda _chk=False, gid=toggle.group_id: self._move_toggle_row(gid, -1)
            )
            down_btn = QPushButton("Down", row_card)
            down_btn.setToolTip("Move this toggle pair down")
            down_btn.setEnabled(row_idx < row_total - 1)
            down_btn.clicked.connect(
                lambda _chk=False, gid=toggle.group_id: self._move_toggle_row(gid, 1)
            )
            ctrl_bar.addWidget(up_btn)
            ctrl_bar.addWidget(down_btn)
        row_vbox.addLayout(ctrl_bar)

        pair_grid = QGridLayout()
        pair_grid.setSpacing(10)
        pair_grid.setColumnStretch(0, 1)
        pair_grid.setColumnStretch(1, 1)
        for col_idx in (0, 1):
            opt = toggle.options[col_idx]
            slot_card = QFrame(row_card)
            slot_card.setObjectName("reviewCard")
            slot_card.setStyleSheet(
                "QFrame#reviewCard { background-color: #26282e; "
                "border: 1px solid #3a3d45; border-radius: 6px; }"
            )
            sv = QVBoxLayout(slot_card)
            sv.setContentsMargins(10, 8, 10, 8)
            sv.setSpacing(6)

            state_text = "OFF (Default)" if col_idx == 0 else "ON (Active)"
            slot_lbl = QLabel(
                f"{state_text} - {len(opt.support_variants)} variant(s)", slot_card
            )
            slot_lbl.setObjectName("reviewSlot")
            slot_lbl.setStyleSheet(
                "QLabel#reviewSlot { border: none; background: transparent; "
                "color: #9aa4b4; font-size: 12px; }"
            )
            sv.addWidget(slot_lbl, alignment=Qt.AlignmentFlag.AlignCenter)

            swatch = self._compositor.generate_option_swatch(
                self._scene_idx,
                toggle.group_id,
                opt.option_id,
                max_size=_REVIEW_PREVIEW_SIZE,
            )
            img_lbl = _ClickableThumbLabel(slot_card)
            img_lbl.setObjectName("reviewThumb")
            img_lbl.setFixedSize(_REVIEW_PREVIEW_SIZE, _REVIEW_PREVIEW_SIZE)
            img_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            img_lbl.setCursor(Qt.CursorShape.PointingHandCursor)
            img_lbl.setToolTip("Click to inspect a larger preview of this option")
            img_lbl.setStyleSheet(
                "QLabel#reviewThumb { border: none; background-color: #181a1f; }"
            )
            img_lbl.setPixmap(_rgba_to_pixmap(swatch))
            img_lbl.clicked.connect(
                lambda g_id=toggle.group_id, o_id=opt.option_id, lbl=f"{on_opt.label} ({state_text})": (
                    self._show_option_zoom(g_id, o_id, lbl)
                )
            )
            sv.addWidget(img_lbl, alignment=Qt.AlignmentFlag.AlignCenter)
            pair_grid.addWidget(slot_card, 0, col_idx)

        row_vbox.addLayout(pair_grid)
        return row_card, name_edit

    def _build_option_card(
        self, group: ControlGroup, opt_idx: int
    ) -> tuple[QFrame, QLineEdit]:
        opt = group.options[opt_idx]
        card = QFrame(self._body_container)
        card.setObjectName("reviewCard")
        card.setStyleSheet(
            "QFrame#reviewCard { background-color: #26282e; border: 1px solid #3a3d45; "
            "border-radius: 6px; }"
        )
        vbox = QVBoxLayout(card)
        vbox.setContentsMargins(10, 10, 10, 10)
        vbox.setSpacing(6)

        slot_text = (
            f"#{opt_idx + 1} (Default)" if opt_idx == 0 else f"#{opt_idx + 1}"
        )
        slot_lbl = QLabel(
            f"{slot_text} - {len(opt.support_variants)} variant(s)", card
        )
        slot_lbl.setObjectName("reviewSlot")
        slot_lbl.setStyleSheet(
            "QLabel#reviewSlot { border: none; background: transparent; "
            "color: #9aa4b4; font-size: 12px; }"
        )
        vbox.addWidget(slot_lbl)

        swatch = self._compositor.generate_option_swatch(
            self._scene_idx,
            group.group_id,
            opt.option_id,
            max_size=_REVIEW_PREVIEW_SIZE,
        )
        img_lbl = _ClickableThumbLabel(card)
        img_lbl.setObjectName("reviewThumb")
        img_lbl.setFixedSize(_REVIEW_PREVIEW_SIZE, _REVIEW_PREVIEW_SIZE)
        img_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        img_lbl.setCursor(Qt.CursorShape.PointingHandCursor)
        img_lbl.setToolTip("Click to inspect a larger preview of this option")
        img_lbl.setStyleSheet(
            "QLabel#reviewThumb { border: none; background-color: #181a1f; }"
        )
        img_lbl.setPixmap(_rgba_to_pixmap(swatch))
        img_lbl.clicked.connect(
            lambda g_id=group.group_id, o_id=opt.option_id, lbl=opt.label: (
                self._show_option_zoom(g_id, o_id, lbl)
            )
        )
        vbox.addWidget(img_lbl, alignment=Qt.AlignmentFlag.AlignCenter)

        name_edit = QLineEdit(opt.label, card)
        name_edit.setPlaceholderText("Option name...")
        vbox.addWidget(name_edit)

        order_row = QHBoxLayout()
        left_btn = QPushButton("<", card)
        left_btn.setToolTip("Move option earlier")
        left_btn.setEnabled(opt_idx > 0)
        left_btn.clicked.connect(
            lambda _chk=False, i=opt_idx: self._reorder_current_option(i, i - 1)
        )
        right_btn = QPushButton(">", card)
        right_btn.setToolTip("Move option later")
        right_btn.setEnabled(opt_idx < len(group.options) - 1)
        right_btn.clicked.connect(
            lambda _chk=False, i=opt_idx: self._reorder_current_option(i, i + 1)
        )
        def_btn = QPushButton("Default", card)
        def_btn.setToolTip("Move option to slot #1 (Default)")
        def_btn.setEnabled(opt_idx > 0)
        def_btn.clicked.connect(
            lambda _chk=False, i=opt_idx: self._promote_option_to_default(i)
        )
        order_row.addWidget(left_btn)
        order_row.addWidget(right_btn)
        order_row.addWidget(def_btn)
        vbox.addLayout(order_row)
        return card, name_edit

    def _show_option_zoom(
        self, group_id: str, option_id: str, label: str
    ) -> None:
        zoom_rgba = self._compositor.generate_option_swatch(
            self._scene_idx, group_id, option_id, max_size=_REVIEW_ZOOM_SIZE
        )
        dlg = _ZoomPreviewDialog(f"Preview: {label}", zoom_rgba, self)
        dlg.exec()

    def _commit_scene_name_edits(self) -> None:
        if not self._scene_name_edits:
            return
        any_changed = False
        for scene_idx, edit in self._scene_name_edits:
            cleaned = edit.text().strip()
            if not cleaned:
                continue
            scene = self._compositor.get_scene(scene_idx)
            if cleaned != scene.label:
                self._compositor.update_scene_labels(
                    scene_idx, scene.controls, new_scene_label=cleaned
                )
                any_changed = True
        if any_changed:
            self._modified = True
            self._populate_scene_combo()

    def _commit_active_edits(self) -> None:
        if self._on_scene_names_page:
            self._commit_scene_name_edits()
        else:
            self._commit_active_group_edits()

    def _active_radio_group_index(
        self, essential: tuple[ControlGroup, ...]
    ) -> int:
        sections = group_essential_controls(essential)
        if not (0 <= self._step_idx < len(sections)):
            return -1
        section = sections[self._step_idx]
        if section.kind != "radio":
            return -1
        target_gid = section.groups[0].group_id
        return next(
            (i for i, g in enumerate(essential) if g.group_id == target_gid), -1
        )

    def _commit_active_group_edits(self) -> None:
        essential, dependent = self._compositor.ordered_controls(self._scene_idx)
        if self._toggle_row_edits:
            edit_map = {gid: ed.text().strip() for gid, ed in self._toggle_row_edits}
            ess_list = list(essential)
            changed = False
            for idx, grp in enumerate(ess_list):
                new_lbl = edit_map.get(grp.group_id, "")
                if not new_lbl or len(grp.options) != 2:
                    continue
                if new_lbl != grp.options[1].label or new_lbl != grp.label:
                    opts = (grp.options[0], replace(grp.options[1], label=new_lbl))
                    ess_list[idx] = replace(grp, label=new_lbl, options=opts)
                    changed = True
            if changed:
                self._compositor.update_scene_labels(
                    self._scene_idx, tuple(ess_list) + dependent
                )
                self._modified = True
            return

        if self._group_name_edit is None:
            return
        ess_idx = self._active_radio_group_index(essential)
        if ess_idx < 0:
            return
        group = essential[ess_idx]
        new_grp_label = self._group_name_edit.text().strip() or group.label
        new_opts = []
        changed = new_grp_label != group.label
        for opt, edit in zip(group.options, self._option_edits):
            new_lbl = edit.text().strip() or opt.label
            if new_lbl != opt.label:
                changed = True
            new_opts.append(replace(opt, label=new_lbl))
        if not changed:
            return
        ess_list = list(essential)
        ess_list[ess_idx] = replace(
            group, label=new_grp_label, options=tuple(new_opts)
        )
        self._compositor.update_scene_labels(
            self._scene_idx, tuple(ess_list) + dependent
        )
        self._modified = True

    def _reorder_current_option(self, src_idx: int, dst_idx: int) -> None:
        self._commit_active_group_edits()
        essential, dependent = self._compositor.ordered_controls(self._scene_idx)
        ess_idx = self._active_radio_group_index(essential)
        if ess_idx < 0:
            return
        group = essential[ess_idx]
        n = len(group.options)
        if not (0 <= src_idx < n and 0 <= dst_idx < n) or src_idx == dst_idx:
            return
        order = list(range(n))
        order[src_idx], order[dst_idx] = order[dst_idx], order[src_idx]
        ess_list = list(essential)
        ess_list[ess_idx] = reorder_control_options(group, order)
        self._compositor.update_scene_labels(
            self._scene_idx, tuple(ess_list) + dependent
        )
        self._modified = True
        self._render_current_step()

    def _promote_option_to_default(self, src_idx: int) -> None:
        self._commit_active_group_edits()
        essential, dependent = self._compositor.ordered_controls(self._scene_idx)
        ess_idx = self._active_radio_group_index(essential)
        if ess_idx < 0:
            return
        group = essential[ess_idx]
        n = len(group.options)
        if not (0 < src_idx < n):
            return
        order = [src_idx] + [i for i in range(n) if i != src_idx]
        ess_list = list(essential)
        ess_list[ess_idx] = reorder_control_options(group, order)
        self._compositor.update_scene_labels(
            self._scene_idx, tuple(ess_list) + dependent
        )
        self._modified = True
        self._render_current_step()

    def _invert_toggle_by_id(self, group_id: str) -> None:
        self._commit_active_group_edits()
        essential, dependent = self._compositor.ordered_controls(self._scene_idx)
        ess_list = list(essential)
        for idx, grp in enumerate(ess_list):
            if grp.group_id == group_id and len(grp.options) == 2:
                ess_list[idx] = invert_toggle_group(grp)
                self._compositor.update_scene_labels(
                    self._scene_idx, tuple(ess_list) + dependent
                )
                self._modified = True
                self._render_current_step()
                return

    def _move_toggle_row(self, group_id: str, delta: int) -> None:
        self._commit_active_group_edits()
        essential, dependent = self._compositor.ordered_controls(self._scene_idx)
        reordered = move_toggle_within_section(essential, group_id, delta)
        if reordered == essential:
            return
        self._compositor.update_scene_labels(
            self._scene_idx, reordered + dependent
        )
        self._modified = True
        self._render_current_step()

    def _move_current_section(self, delta: int) -> None:
        self._commit_active_group_edits()
        essential, dependent = self._compositor.ordered_controls(self._scene_idx)
        reordered = move_control_section(essential, self._step_idx, delta)
        if reordered == essential:
            return
        self._compositor.update_scene_labels(
            self._scene_idx, reordered + dependent
        )
        self._modified = True
        self._step_idx += delta
        self._render_current_step()

    def _on_back(self) -> None:
        self._commit_active_edits()
        if self._on_scene_names_page:
            return
        if self._step_idx > 0:
            self._step_idx -= 1
            self._render_current_step()
            return
        rev_pos = (
            self._reviewable_scenes.index(self._scene_idx)
            if self._scene_idx in self._reviewable_scenes
            else -1
        )
        if rev_pos > 0:
            prev_scene = self._reviewable_scenes[rev_pos - 1]
            prev_ess, _ = self._compositor.ordered_controls(prev_scene)
            prev_sections = group_essential_controls(prev_ess)
            self._load_scene(prev_scene, step_idx=max(0, len(prev_sections) - 1))
            return
        if self._has_scene_names_page():
            self._load_scene_names_page(focus_scene_idx=self._scene_idx)

    def _on_next(self) -> None:
        self._commit_active_edits()
        if self._on_scene_names_page:
            if self._reviewable_scenes:
                self._load_scene(self._reviewable_scenes[0])
            else:
                self.accept()
            return

        essential, _ = self._compositor.ordered_controls(self._scene_idx)
        sections = group_essential_controls(essential)
        if self._step_idx + 1 < len(sections):
            self._step_idx += 1
            self._render_current_step()
            return
        rev_pos = (
            self._reviewable_scenes.index(self._scene_idx)
            if self._scene_idx in self._reviewable_scenes
            else -1
        )
        if rev_pos >= 0 and rev_pos + 1 < len(self._reviewable_scenes):
            self._load_scene(self._reviewable_scenes[rev_pos + 1])
            return
        self.accept()

    def _on_save_and_close(self) -> None:
        self._commit_active_edits()
        self.accept()

    def _on_discard_and_close(self) -> None:
        for idx, orig_scene in enumerate(self._original_manifest.scenes):
            self._compositor.update_scene_labels(
                idx, orig_scene.controls, new_scene_label=orig_scene.label
            )
        self._modified = False
        self.reject()
