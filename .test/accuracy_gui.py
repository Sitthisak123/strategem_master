"""Standalone GUI for labeling and evaluating Canny icon detection samples."""

import csv
import sys
import threading
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PyQt5.QtCore import QThread, QTimer, Qt, pyqtSignal
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from accuracy_core import (
    DETECTOR_NAMES,
    CSV_PATH,
    TEXT_GAP_AFTER_ICON,
    TEXT_ROI_WIDTH,
    build_sweep_configs,
    discover_samples,
    evaluate_dataset,
    is_sample_confirmed,
    load_accuracy_assets,
    load_ocr_lookup,
    load_prepared_samples,
    parse_expected_codes,
    parse_weight_triples,
    run_sweep,
    save_confirmed_expected_codes,
    save_debug_overlay,
    save_json_report,
    suggest_codes_from_image,
)
from src.utils.strategem_detection import detect_icon_boxes_new, get_hud_region


TEST_SAMPLE_DIR = PROJECT_ROOT / ".test" / "sample"
GROUP_SAMPLE_DIR = PROJECT_ROOT / "src" / "img" / "group"
NEW_SAMPLE_DIR = GROUP_SAMPLE_DIR / "testSamples"


class TaskWorker(QThread):
    progress = pyqtSignal(int, int, str)
    succeeded = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, task):
        super().__init__()
        self.task = task
        self.cancel_event = threading.Event()

    def cancel(self):
        self.cancel_event.set()

    def run(self):
        try:
            result = self.task(self.progress.emit, self.cancel_event.is_set)
            self.succeeded.emit(result)
        except Exception as error:
            self.failed.emit(f"{type(error).__name__}: {error}")


class AccuracyWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Strategem Icon Detection Accuracy Workbench")
        self.resize(1450, 940)
        self.current_folder = NEW_SAMPLE_DIR
        self.manifest_path = NEW_SAMPLE_DIR / "samples.json"
        self.manifest_data = {}
        self.samples = []
        self.current_image = None
        self.current_overlay = None
        self.icons_crop_box = None
        self.ocr_suggestions = []
        self.worker = None
        self.latest_output_dir = None
        self._build_ui()
        self._load_folder(NEW_SAMPLE_DIR)

    def _build_ui(self):
        root = QWidget()
        outer = QVBoxLayout(root)
        top = QHBoxLayout()
        top.addWidget(QLabel("Sample folder:"))
        self.folder_combo = QComboBox()
        for label, path in (
            ("New testSamples", NEW_SAMPLE_DIR),
            ("High-noise samples", TEST_SAMPLE_DIR),
            ("All group screenshots", GROUP_SAMPLE_DIR),
        ):
            self.folder_combo.addItem(label, str(path))
        self.folder_combo.currentIndexChanged.connect(self._preset_changed)
        top.addWidget(self.folder_combo, 1)
        browse_button = QPushButton("Browse...")
        browse_button.clicked.connect(self._browse_folder)
        top.addWidget(browse_button)
        refresh_button = QPushButton("Refresh images")
        refresh_button.clicked.connect(lambda: self._load_folder(self.current_folder))
        top.addWidget(refresh_button)
        outer.addLayout(top)

        splitter = QSplitter(Qt.Horizontal)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.addWidget(QLabel("Images (labels marked confirmed are included in tests)"))
        self.sample_table = QTableWidget(0, 2)
        self.sample_table.setHorizontalHeaderLabels(["Sample", "Ground truth"])
        self.sample_table.verticalHeader().setVisible(False)
        self.sample_table.horizontalHeader().setStretchLastSection(True)
        self.sample_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.sample_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.sample_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.sample_table.itemSelectionChanged.connect(self._select_sample)
        left_layout.addWidget(self.sample_table, 1)
        splitter.addWidget(left)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_label_tab(), "Review OCR & labels")
        self.tabs.addTab(self._build_test_tab(), "Compare & sweep")
        splitter.addWidget(self.tabs)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 3)
        outer.addWidget(splitter, 1)

        self.setCentralWidget(root)
        self.statusBar().showMessage("OCR text is only a suggestion; confirm the full code sequence before saving.")

    def _build_label_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        view_row = QHBoxLayout()
        view_row.addWidget(QLabel("Image view:"))
        self.image_view_combo = QComboBox()
        self.image_view_combo.addItem("Full image", "full")
        self.image_view_combo.addItem("Icons section", "icons")
        self.image_view_combo.currentIndexChanged.connect(self._render_image)
        view_row.addWidget(self.image_view_combo)
        view_row.addStretch(1)
        layout.addLayout(view_row)

        self.image_label = QLabel("Select an image")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumSize(500, 320)
        self.image_label.setStyleSheet("QLabel { background: #20252b; color: #d7e0e8; border: 1px solid #66717d; }")
        layout.addWidget(self.image_label, 3)

        row = QHBoxLayout()
        self.ocr_button = QPushButton("Run OCR proposal")
        self.ocr_button.clicked.connect(self._run_ocr)
        row.addWidget(self.ocr_button)
        self.use_ocr_button = QPushButton("Fill full sequence from OCR")
        self.use_ocr_button.clicked.connect(self._fill_codes_from_ocr)
        row.addWidget(self.use_ocr_button)
        row.addStretch(1)
        layout.addLayout(row)

        self.ocr_table = QTableWidget(0, 5)
        self.ocr_table.setHorizontalHeaderLabels(["Slot", "OCR text", "Suggested name", "Code", "Score"])
        self.ocr_table.verticalHeader().setVisible(False)
        self.ocr_table.horizontalHeader().setStretchLastSection(True)
        self.ocr_table.horizontalHeader().setSectionResizeMode(1, self.ocr_table.horizontalHeader().Stretch)
        self.ocr_table.setMinimumHeight(170)
        layout.addWidget(self.ocr_table, 2)

        form = QFormLayout()
        self.expected_edit = QLineEdit()
        self.expected_edit.setPlaceholderText("Example: 24312, 2432, 4423, 414321")
        form.addRow("Expected codes, full order:", self.expected_edit)
        layout.addLayout(form)
        self.label_note = QLabel("Review the image and OCR rows, correct the entire ordered sequence, then save.")
        self.label_note.setWordWrap(True)
        layout.addWidget(self.label_note)
        self.save_labels_button = QPushButton("Confirm and save expected codes")
        self.save_labels_button.clicked.connect(self._save_labels)
        layout.addWidget(self.save_labels_button)
        return tab

    def _build_test_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)

        detector_row = QHBoxLayout()
        self.detector_checks = {}
        for name in DETECTOR_NAMES:
            checkbox = QCheckBox(name)
            checkbox.setChecked(True)
            self.detector_checks[name] = checkbox
            detector_row.addWidget(checkbox)
        detector_row.addStretch(1)
        layout.addLayout(detector_row)

        settings = QFormLayout()
        self.threshold_spin = QDoubleSpinBox()
        self.threshold_spin.setRange(0.0, 1.0)
        self.threshold_spin.setSingleStep(0.05)
        self.threshold_spin.setValue(0.5)
        settings.addRow("Match threshold:", self.threshold_spin)
        self.skip_first_spin = QSpinBox()
        self.skip_first_spin.setRange(0, 20)
        self.skip_first_spin.setValue(3)
        settings.addRow("Skip first detected slots:", self.skip_first_spin)
        self.phash_spin = QSpinBox()
        self.phash_spin.setRange(1, 200)
        self.phash_spin.setValue(15)
        settings.addRow("pHash candidates:", self.phash_spin)
        self.margin_spin = QDoubleSpinBox()
        self.margin_spin.setRange(0.0, 1.0)
        self.margin_spin.setSingleStep(0.005)
        self.margin_spin.setDecimals(3)
        self.margin_spin.setValue(0.005)
        settings.addRow("Hybrid ambiguity margin:", self.margin_spin)
        layout.addLayout(settings)
        self.include_defaults_check = QCheckBox("Include default stratagems in detector output")
        layout.addWidget(self.include_defaults_check)

        action_row = QHBoxLayout()
        self.compare_button = QPushButton("Run comparison")
        self.compare_button.clicked.connect(self._run_comparison)
        action_row.addWidget(self.compare_button)
        self.sweep_button = QPushButton("Run parameter sweep")
        self.sweep_button.clicked.connect(self._run_parameter_sweep)
        action_row.addWidget(self.sweep_button)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self._cancel_task)
        action_row.addWidget(self.cancel_button)
        layout.addLayout(action_row)

        sweep_form = QFormLayout()
        self.sweep_thresholds_edit = QLineEdit("0.40, 0.50")
        sweep_form.addRow("Sweep thresholds:", self.sweep_thresholds_edit)
        self.sweep_candidates_edit = QLineEdit("15")
        sweep_form.addRow("pHash candidates:", self.sweep_candidates_edit)
        self.sweep_margins_edit = QLineEdit("0.005, 0.02")
        sweep_form.addRow("Hybrid margins:", self.sweep_margins_edit)
        self.sweep_weights_edit = QLineEdit("0.40,0.40,0.20; 0.55,0.30,0.15")
        sweep_form.addRow("Hybrid weights (edge,gray,hash):", self.sweep_weights_edit)
        layout.addLayout(sweep_form)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress_label = QLabel("Ready")
        layout.addWidget(self.progress)
        layout.addWidget(self.progress_label)

        self.summary_label = QLabel("Run a comparison or sweep to see aggregate statistics.")
        self.summary_label.setWordWrap(True)
        layout.addWidget(self.summary_label)

        self.sweep_table = QTableWidget(0, 5)
        self.sweep_table.setHorizontalHeaderLabels(["Rank", "Detector", "Micro F1", "Exact rate", "Configuration"])
        self.sweep_table.verticalHeader().setVisible(False)
        self.sweep_table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.sweep_table, 1)

        self.result_table = QTableWidget(0, 6)
        self.result_table.setHorizontalHeaderLabels(["Detector", "Sample", "Expected", "Detected", "Exact", "F1"])
        self.result_table.verticalHeader().setVisible(False)
        self.result_table.horizontalHeader().setStretchLastSection(True)
        self.result_table.horizontalHeader().setSectionResizeMode(1, self.result_table.horizontalHeader().Stretch)
        self.result_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.result_table.itemSelectionChanged.connect(self._select_result)
        layout.addWidget(self.result_table, 2)

        self.code_stats_table = QTableWidget(0, 4)
        self.code_stats_table.setHorizontalHeaderLabels(["Detector", "Code (CSV name)", "False positives", "False negatives"])
        self.code_stats_table.verticalHeader().setVisible(False)
        self.code_stats_table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.code_stats_table, 1)

        self.diagnostic_table = QTableWidget(0, 5)
        self.diagnostic_table.setHorizontalHeaderLabels(["Slot", "Prediction", "Score", "Reason", "Top candidates"])
        self.diagnostic_table.verticalHeader().setVisible(False)
        self.diagnostic_table.horizontalHeader().setStretchLastSection(True)
        self.diagnostic_table.setMinimumHeight(120)
        layout.addWidget(self.diagnostic_table, 1)
        return tab

    def _preset_changed(self, index):
        if index < 0:
            return
        self._load_folder(Path(self.folder_combo.itemData(index)))

    def _browse_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Choose sample image folder", str(self.current_folder))
        if not folder:
            return
        self.folder_combo.blockSignals(True)
        self.folder_combo.addItem(f"Custom: {Path(folder).name}", folder)
        self.folder_combo.setCurrentIndex(self.folder_combo.count() - 1)
        self.folder_combo.blockSignals(False)
        self._load_folder(Path(folder))

    def _manifest_for(self, folder):
        if folder.resolve() == TEST_SAMPLE_DIR.resolve():
            return folder / "samples.json"
        if folder.resolve() == GROUP_SAMPLE_DIR.resolve():
            return folder / "icon_detection_samples.json"
        return folder / "samples.json"

    def _load_folder(self, folder):
        self.current_folder = Path(folder).resolve()
        self.manifest_path = self._manifest_for(self.current_folder)
        self.manifest_data, self.samples = discover_samples(self.current_folder, self.manifest_path)
        self.sample_table.setRowCount(0)
        for sample in self.samples:
            row = self.sample_table.rowCount()
            self.sample_table.insertRow(row)
            self.sample_table.setItem(row, 0, QTableWidgetItem(sample.get("name", sample["image"])))
            label = "Confirmed" if is_sample_confirmed(sample) else "Needs label"
            self.sample_table.setItem(row, 1, QTableWidgetItem(label))
        if self.current_folder == TEST_SAMPLE_DIR.resolve():
            self.skip_first_spin.setValue(2)
        else:
            self.skip_first_spin.setValue(3)
        if self.samples:
            self.sample_table.selectRow(0)
        else:
            self.current_image = None
            self.current_overlay = None
            self.icons_crop_box = None
            self.image_label.setText("No image files found in this folder")
            self.expected_edit.clear()
            self.statusBar().showMessage(f"No sample images in {self.current_folder}")
        confirmed = sum(is_sample_confirmed(sample) for sample in self.samples)
        self.statusBar().showMessage(
            f"Found {len(self.samples)} image(s), {confirmed} confirmed. Manifest: {self.manifest_path}"
        )

    def _selected_sample(self):
        rows = self.sample_table.selectionModel().selectedRows()
        if not rows:
            return None
        index = rows[0].row()
        return self.samples[index] if index < len(self.samples) else None

    def _read_image(self, path):
        raw = np.fromfile(str(path), dtype=np.uint8)
        return cv2.imdecode(raw, cv2.IMREAD_COLOR) if raw.size else None

    def _select_sample(self):
        sample = self._selected_sample()
        if not sample:
            return
        image_path = self.current_folder / sample["image"]
        self.current_image = self._read_image(image_path)
        self.current_overlay = None
        self.icons_crop_box = self._find_icons_crop_box(self.current_image)
        self._render_image()
        self.expected_edit.setText(", ".join(sample.get("expected_codes", [])))
        self.ocr_table.setRowCount(0)
        self.ocr_suggestions = []
        if is_sample_confirmed(sample):
            self.label_note.setText("Ground truth is confirmed. You can update the complete sequence and save again.")
        else:
            self.label_note.setText("OCR results are proposals only. Confirm/correct the complete ordered sequence before saving.")

    def _find_icons_crop_box(self, frame):
        if frame is None:
            return None
        hud, region = get_hud_region(frame)
        boxes = detect_icon_boxes_new(hud, region.scale)
        if boxes:
            left = min(box[1] for box in boxes) + region.left
            top = min(box[0] for box in boxes) + region.top
            right = max(
                box[1] + box[2] + TEXT_GAP_AFTER_ICON + TEXT_ROI_WIDTH
                for box in boxes
            ) + region.left
            bottom = max(box[0] + box[3] for box in boxes) + region.top
            padding_x = max(8, int((right - left) * 0.2))
            padding_y = max(8, int((bottom - top) * 0.025))
            return (
                max(0, left - padding_x),
                max(0, top - padding_y),
                min(frame.shape[1], right + padding_x),
                min(frame.shape[0], bottom + padding_y),
            )

        # Include the adjacent name text in the HUD fallback crop as well.
        return (
            region.left,
            region.top,
            min(region.right, region.left + max(1, int(region.width * 0.75))),
            region.bottom,
        )

    def _render_image(self, *_args):
        image = self.current_overlay if self.current_overlay is not None else self.current_image
        if image is None:
            self.image_label.setText("Could not read selected image")
            self.image_label.setPixmap(QPixmap())
            return
        if self.image_view_combo.currentData() == "icons" and self.icons_crop_box:
            left, top, right, bottom = self.icons_crop_box
            image = image[top:bottom, left:right]
        height, width = image.shape[:2]
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        from PyQt5.QtGui import QImage

        qimage = QImage(rgb.data, width, height, rgb.strides[0], QImage.Format_RGB888).copy()
        pixmap = QPixmap.fromImage(qimage).scaled(
            self.image_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.image_label.setPixmap(pixmap)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._render_image()

    def showEvent(self, event):
        super().showEvent(event)
        QTimer.singleShot(0, self._render_image)

    def _run_ocr(self):
        sample = self._selected_sample()
        if not sample or self.current_image is None:
            QMessageBox.information(self, "Choose an image", "Select a readable sample image first.")
            return
        frame = self.current_image.copy()

        def task(_progress, _cancelled):
            lookup = load_ocr_lookup(CSV_PATH)
            return suggest_codes_from_image(frame, lookup)

        self._start_task(task, self._show_ocr_suggestions, "Running OCR over detected rows...")

    def _show_ocr_suggestions(self, suggestions):
        self.ocr_suggestions = suggestions
        self.ocr_table.setRowCount(0)
        for suggestion in suggestions:
            row = self.ocr_table.rowCount()
            self.ocr_table.insertRow(row)
            values = (
                suggestion["slot"],
                suggestion["raw_text"],
                suggestion["name"] or "(no OCR match)",
                suggestion["code"] or "",
                f"{suggestion['score']:.3f}",
            )
            for column, value in enumerate(values):
                self.ocr_table.setItem(row, column, QTableWidgetItem(str(value)))
        codes = [row["code"] for row in suggestions if row.get("code")]
        self.expected_edit.setText(", ".join(codes))
        self.label_note.setText(
            f"OCR proposed {len(codes)} code(s) across {len(suggestions)} detected row(s). "
            "This sequence is not saved until you review and confirm it."
        )
        self.statusBar().showMessage("OCR proposals loaded. Review every row and confirm expected codes.")

    def _fill_codes_from_ocr(self):
        codes = [row["code"] for row in self.ocr_suggestions if row.get("code")]
        if codes:
            self.expected_edit.setText(", ".join(codes))

    def _save_labels(self):
        sample = self._selected_sample()
        if not sample:
            QMessageBox.information(self, "Choose an image", "Select a sample image first.")
            return
        try:
            with open(CSV_PATH, "r", encoding="utf-8", newline="") as csv_file:
                known_codes = {row["Code"] for row in csv.DictReader(csv_file)}
        except (OSError, KeyError) as error:
            QMessageBox.critical(self, "CSV error", str(error))
            return
        codes, invalid = parse_expected_codes(self.expected_edit.text(), known_codes)
        if invalid:
            QMessageBox.warning(self, "Unknown code", "Codes not found in src/strategems.csv: " + ", ".join(invalid))
            return
        reply = QMessageBox.question(
            self,
            "Confirm ground truth",
            f"Save this complete ordered sequence for {sample['image']}?\n\n"
            f"{', '.join(codes) if codes else '(empty sequence)'}\n\n"
            "OCR suggestions are not treated as truth until you confirm here.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return
        image_path = self.current_folder / sample["image"]
        saved = save_confirmed_expected_codes(
            self.manifest_path,
            image_path,
            codes,
            name=sample.get("name", image_path.stem),
            apply_skip_first_to_expected=True,
        )
        sample.update(saved)
        row = self.sample_table.selectionModel().selectedRows()[0].row()
        self.sample_table.item(row, 1).setText("Confirmed")
        self.manifest_data, self.samples = discover_samples(self.current_folder, self.manifest_path)
        self.sample_table.item(row, 0).setText(saved["name"])
        self.statusBar().showMessage(f"Confirmed expected codes saved to {self.manifest_path}")

    def _selected_detectors(self):
        selected = tuple(name for name in DETECTOR_NAMES if self.detector_checks[name].isChecked())
        if not selected:
            raise ValueError("Select at least one detector.")
        return selected

    def _base_config(self):
        return {
            "threshold": self.threshold_spin.value(),
            "phash_candidates": self.phash_spin.value(),
            "hybrid_margin": self.margin_spin.value(),
        }

    def _make_prepared(self, include_defaults):
        assets = load_accuracy_assets()
        prepared, skipped = load_prepared_samples(
            self.samples,
            self.current_folder,
            assets,
            self.skip_first_spin.value(),
            include_defaults,
        )
        if not prepared:
            raise ValueError("No confirmed, readable samples. Review OCR and save expected codes first.")
        return assets, prepared, skipped

    def _run_comparison(self):
        try:
            detector_names = self._selected_detectors()
            config = self._base_config()
            include_defaults = self.include_defaults_check.isChecked()
        except ValueError as error:
            QMessageBox.warning(self, "Check settings", str(error))
            return

        def task(progress, cancelled):
            assets, prepared, skipped = self._make_prepared(include_defaults)
            result = evaluate_dataset(
                prepared,
                detector_names,
                assets,
                config,
                include_defaults=include_defaults,
                progress=progress,
                cancelled=cancelled,
            )
            result.update({"prepared": prepared, "skipped": skipped, "include_defaults": include_defaults})
            return result

        self._start_task(task, self._show_comparison, "Comparing detectors...")

    def _run_parameter_sweep(self):
        try:
            detector_names = self._selected_detectors()
            thresholds = self._parse_float_list(self.sweep_thresholds_edit.text(), "thresholds")
            candidate_values = self._parse_float_list(self.sweep_candidates_edit.text(), "pHash candidates")
            if any(value <= 0 or not value.is_integer() for value in candidate_values):
                raise ValueError("pHash candidates must be positive whole numbers.")
            candidates = [int(value) for value in candidate_values]
            margins = self._parse_float_list(self.sweep_margins_edit.text(), "hybrid margins")
            weights = parse_weight_triples(self.sweep_weights_edit.text())
            if any(not 0 <= value <= 1 for value in thresholds):
                raise ValueError("Thresholds must be between 0 and 1.")
            if any(value < 0 for value in margins):
                raise ValueError("Hybrid margins must be non-negative.")
            configs = build_sweep_configs(detector_names, thresholds, candidates, margins, weights)
            include_defaults = self.include_defaults_check.isChecked()
        except ValueError as error:
            QMessageBox.warning(self, "Invalid sweep", str(error))
            return

        def task(progress, cancelled):
            assets, prepared, skipped = self._make_prepared(include_defaults)
            sweep = run_sweep(
                prepared,
                configs,
                assets,
                include_defaults=include_defaults,
                progress=progress,
                cancelled=cancelled,
            )
            if sweep.get("cancelled") or not sweep.get("leaderboard"):
                return {"cancelled": True, "leaderboard": sweep.get("leaderboard", [])}
            best = sweep["leaderboard"][0]
            best_config = {key: value for key, value in best["config"].items() if key != "detector"}
            details = evaluate_dataset(
                prepared,
                (best["detector"],),
                assets,
                best_config,
                include_defaults=include_defaults,
                progress=progress,
                cancelled=cancelled,
            )
            return {
                "cancelled": details.get("cancelled", False),
                "leaderboard": sweep["leaderboard"],
                "best": best,
                "results": details.get("results", {}),
                "summary": details.get("summary", {}),
                "config": best["config"],
                "prepared": prepared,
                "skipped": skipped,
                "include_defaults": include_defaults,
            }

        self._start_task(task, self._show_sweep, "Sweeping detector parameters...")

    def _parse_float_list(self, text, label):
        try:
            values = [float(value.strip()) for value in text.split(",") if value.strip()]
        except ValueError as error:
            raise ValueError(f"Invalid {label}: {error}")
        if not values:
            raise ValueError(f"Enter at least one {label} value.")
        return values

    def _start_task(self, task, success_handler, message):
        if self.worker and self.worker.isRunning():
            QMessageBox.information(self, "Task running", "Wait for the current task or cancel it first.")
            return
        self.progress.setValue(0)
        self.progress_label.setText(message)
        self.compare_button.setEnabled(False)
        self.sweep_button.setEnabled(False)
        self.ocr_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        worker = TaskWorker(task)
        self.worker = worker
        worker.progress.connect(self._update_progress)
        worker.succeeded.connect(lambda result: self._task_succeeded(result, success_handler))
        worker.failed.connect(self._task_failed)
        worker.start()

    def _update_progress(self, current, total, description):
        self.progress.setValue(int(100 * current / max(1, total)))
        self.progress_label.setText(f"{current}/{total}: {description}")

    def _task_succeeded(self, result, handler):
        self._set_busy(False)
        if isinstance(result, dict) and result.get("cancelled"):
            self.progress_label.setText("Cancelled")
            return
        try:
            handler(result)
        except Exception as error:
            self._task_failed(f"{type(error).__name__}: {error}")

    def _task_failed(self, message):
        self._set_busy(False)
        self.progress_label.setText("Failed")
        QMessageBox.critical(self, "Accuracy test error", message)

    def _set_busy(self, busy):
        self.compare_button.setEnabled(not busy)
        self.sweep_button.setEnabled(not busy)
        self.ocr_button.setEnabled(not busy)
        self.cancel_button.setEnabled(busy)

    def _cancel_task(self):
        if self.worker:
            self.worker.cancel()
            self.progress_label.setText("Cancelling after current image...")

    def _create_report_dir(self):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = PROJECT_ROOT / "output" / "accuracy_reports" / stamp
        output_dir.mkdir(parents=True, exist_ok=True)
        self.latest_output_dir = output_dir
        return output_dir

    def _save_run_outputs(self, payload, result_map, label):
        output_dir = self._create_report_dir()
        save_json_report(output_dir / f"{label}.json", payload)
        for detector, sample_results in result_map.items():
            for index, result in enumerate(sample_results, start=1):
                image_path = Path(result["image"])
                frame = self._read_image(image_path)
                if frame is None:
                    continue
                overlay_path = output_dir / f"{index:03d}_{image_path.stem}_{detector}.png"
                save_debug_overlay(
                    overlay_path,
                    frame,
                    result["diagnostics"],
                    result["expected_codes"],
                )
        self.statusBar().showMessage(f"Report and overlays saved in {output_dir}")

    def _show_comparison(self, result):
        self._display_results(result.get("results", {}), result.get("summary", {}))
        payload = {key: value for key, value in result.items() if key != "prepared"}
        self._save_run_outputs(payload, result.get("results", {}), "comparison")
        skipped = result.get("skipped", [])
        if skipped:
            self.progress_label.setText(f"Finished. Skipped unconfirmed/unreadable samples: {len(skipped)}")
        else:
            self.progress_label.setText("Comparison complete")

    def _show_sweep(self, result):
        leaderboard = result.get("leaderboard", [])
        self.sweep_table.setRowCount(0)
        for rank, entry in enumerate(leaderboard, start=1):
            row = self.sweep_table.rowCount()
            self.sweep_table.insertRow(row)
            values = (
                rank,
                entry["detector"],
                f"{entry['summary']['micro_f1']:.3f}",
                f"{entry['summary']['exact_rate']:.3f}",
                str(entry["config"]),
            )
            for column, value in enumerate(values):
                self.sweep_table.setItem(row, column, QTableWidgetItem(str(value)))
        self._display_results(result.get("results", {}), result.get("summary", {}))
        best = result.get("best", {})
        self.summary_label.setText(
            "Sweep ranking: highest Micro F1, then exact-sample rate.\n"
            f"Best: {best.get('detector', 'n/a')} | {best.get('config', {})} | "
            f"Micro F1={best.get('summary', {}).get('micro_f1', 0):.3f} | "
            f"Exact rate={best.get('summary', {}).get('exact_rate', 0):.3f}"
        )
        compact = {
            "ranking_rule": ["micro_f1 descending", "exact_rate descending"],
            "leaderboard": leaderboard,
            "best_details": result.get("results", {}),
            "skipped": result.get("skipped", []),
        }
        self._save_run_outputs(compact, result.get("results", {}), "sweep")
        self.progress_label.setText(f"Sweep complete: {len(leaderboard)} configuration(s)")

    def _display_results(self, results, summaries):
        self.result_table.setRowCount(0)
        self.code_stats_table.setRowCount(0)
        self.diagnostic_table.setRowCount(0)
        for detector, sample_results in results.items():
            for result in sample_results:
                row = self.result_table.rowCount()
                self.result_table.insertRow(row)
                metrics = result["metrics"]
                values = (
                    detector,
                    result["name"],
                    ", ".join(result["expected_codes"]),
                    ", ".join(result["actual_codes"]),
                    "Yes" if metrics["exact"] else "No",
                    f"{metrics['f1']:.3f}",
                )
                for column, value in enumerate(values):
                    item = QTableWidgetItem(str(value))
                    if column == 0:
                        item.setData(Qt.UserRole, result)
                    self.result_table.setItem(row, column, item)

        names = self._code_names()
        for detector, summary in summaries.items():
            all_codes = set(summary.get("false_positives", {})) | set(summary.get("false_negatives", {}))
            for code in sorted(all_codes):
                row = self.code_stats_table.rowCount()
                self.code_stats_table.insertRow(row)
                values = (
                    detector,
                    f"{code} ({names.get(code, 'unknown')})",
                    summary.get("false_positives", {}).get(code, 0),
                    summary.get("false_negatives", {}).get(code, 0),
                )
                for column, value in enumerate(values):
                    self.code_stats_table.setItem(row, column, QTableWidgetItem(str(value)))

        lines = []
        for detector, summary in summaries.items():
            lines.append(
                f"{detector}: Micro F1 {summary['micro_f1']:.3f} | "
                f"precision {summary['micro_precision']:.3f} | recall {summary['micro_recall']:.3f} | "
                f"exact {summary['exact']}/{summary['sample_count']} ({summary['exact_rate']:.1%})"
            )
        if lines:
            self.summary_label.setText("\n".join(lines))

    def _code_names(self):
        try:
            with open(CSV_PATH, "r", encoding="utf-8", newline="") as csv_file:
                return {
                    row["Code"]: row.get("Name") or row.get("OriginalName") or ""
                    for row in csv.DictReader(csv_file)
                }
        except (OSError, KeyError):
            return {}

    def _select_result(self):
        rows = self.result_table.selectionModel().selectedRows()
        if not rows:
            return
        item = self.result_table.item(rows[0].row(), 0)
        result = item.data(Qt.UserRole) if item else None
        if not result:
            return
        frame = self._read_image(Path(result["image"]))
        if frame is None:
            return
        self.current_image = frame
        self.icons_crop_box = self._find_icons_crop_box(frame)
        self.current_overlay = frame.copy()
        expected_codes = set(result.get("expected_codes", []))
        self.diagnostic_table.setRowCount(0)
        diagnostics = result.get("diagnostics", [])
        for diagnostic in diagnostics:
            box = diagnostic["box"]
            x, y = box["x"], box["y"]
            predicted = diagnostic.get("predicted_code")
            if not diagnostic.get("accepted"):
                color = (0, 165, 255)
            else:
                color = (0, 200, 0) if predicted in expected_codes else (0, 0, 255)
            cv2.rectangle(self.current_overlay, (x, y), (x + box["width"], y + box["height"]), color, 2)
            label = predicted or diagnostic.get("reason", "unmatched")
            cv2.putText(self.current_overlay, f"{diagnostic['slot']}: {label}", (x, max(18, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
            row = self.diagnostic_table.rowCount()
            self.diagnostic_table.insertRow(row)
            candidates = "; ".join(
                f"{candidate['code']} {candidate['score']:.3f}"
                for candidate in diagnostic.get("candidates", [])[:3]
            )
            values = (
                diagnostic.get("slot", ""),
                predicted or "(no match)",
                f"{diagnostic['score']:.3f}" if diagnostic.get("score") is not None else "",
                diagnostic.get("reason", ""),
                candidates,
            )
            for column, value in enumerate(values):
                self.diagnostic_table.setItem(row, column, QTableWidgetItem(str(value)))
        self._render_image()
        self.tabs.setCurrentIndex(0)


def main():
    app = QApplication(sys.argv)
    window = AccuracyWindow()
    window.show()
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
