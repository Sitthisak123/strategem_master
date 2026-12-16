"""Standalone GUI for labeling and evaluating Canny icon detection samples."""

import csv
import sys
import threading
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PyQt5.QtCore import QEvent, QThread, QTimer, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QPalette, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QComboBox,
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
    CSV_PATH,
    TEXT_GAP_AFTER_ICON,
    TEXT_ROI_WIDTH,
    CURRENT_DETECTION_CONFIG,
    discover_samples,
    evaluate_dataset,
    is_sample_confirmed,
    load_accuracy_assets,
    load_ocr_lookup,
    load_prepared_samples,
    parse_expected_codes,
    save_confirmed_expected_codes,
    save_debug_overlay,
    save_json_report,
    suggest_codes_from_image,
)
from src.utils.strategem_detection import detect_icon_boxes_new, get_hud_region


TEST_SAMPLE_DIR = PROJECT_ROOT / ".test" / "samples"
GROUP_SAMPLE_DIR = PROJECT_ROOT / "src" / "img" / "group"
NEW_SAMPLE_DIR = TEST_SAMPLE_DIR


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
        self.preview_hover_target = None
        self.preview_selected_target = None
        self.preview_highlight = None
        self.preview_viewports = {}
        self.ocr_suggestions = []
        self.worker = None
        self.latest_output_dir = None
        self.activity_text = "Working"
        self.activity_phase = 0
        self._build_ui()
        self._load_folder(NEW_SAMPLE_DIR)
        self.activity_timer = QTimer(self)
        self.activity_timer.setInterval(350)
        self.activity_timer.timeout.connect(self._animate_activity)

    def _build_ui(self):
        root = QWidget()
        outer = QVBoxLayout(root)
        top = QHBoxLayout()
        top.addWidget(QLabel("Sample folder:"))
        self.folder_combo = QComboBox()
        for label, path in (
            ("Test samples", TEST_SAMPLE_DIR),
            ("All group screenshots", GROUP_SAMPLE_DIR),
        ):
            self.folder_combo.addItem(label, str(path))
        self.folder_combo.currentIndexChanged.connect(self._preset_changed)
        top.addWidget(self.folder_combo, 1)
        self.browse_button = QPushButton("Browse...")
        self.browse_button.clicked.connect(self._browse_folder)
        top.addWidget(self.browse_button)
        self.refresh_button = QPushButton("Refresh images")
        self.refresh_button.clicked.connect(lambda: self._load_folder(self.current_folder))
        top.addWidget(self.refresh_button)
        self.activity_label = QLabel("Ready")
        self.activity_label.setObjectName("activityLabel")
        top.addWidget(self.activity_label)
        self.activity_bar = QProgressBar()
        self.activity_bar.setObjectName("activityBar")
        self.activity_bar.setTextVisible(False)
        self.activity_bar.setFixedWidth(125)
        self.activity_bar.setFixedHeight(14)
        self.activity_bar.hide()
        top.addWidget(self.activity_bar)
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
        self.tabs.addTab(self._build_test_tab(), "Accuracy test")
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
        self.image_view_combo.setCurrentIndex(1)
        view_row.addWidget(self.image_view_combo)
        view_row.addStretch(1)
        layout.addLayout(view_row)

        self.image_label = QLabel("Select an image")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumSize(500, 320)
        self.image_label.setStyleSheet("QLabel { background: #20252b; color: #d7e0e8; border: 1px solid #66717d; }")
        self.image_view_combo.currentIndexChanged.connect(self._render_image)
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
        self.ocr_table.setSelectionBehavior(QTableWidget.SelectRows)
        self._register_preview_table(self.ocr_table, "ocr")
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
        action_row = QHBoxLayout()
        self.accuracy_button = QPushButton("Test current main detector")
        self.accuracy_button.clicked.connect(self._run_accuracy_test)
        action_row.addWidget(self.accuracy_button)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self._cancel_task)
        action_row.addWidget(self.cancel_button)
        layout.addLayout(action_row)

        config = CURRENT_DETECTION_CONFIG
        self.runtime_config_label = QLabel(
            "Current main flow: HOG + global assignment | "
            f"threshold {config.match_threshold:g} | skip first {config.skip_first} | "
            f"max results {config.max_results} | defaults excluded"
        )
        self.runtime_config_label.setWordWrap(True)
        layout.addWidget(self.runtime_config_label)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress_label = QLabel("Ready")
        layout.addWidget(self.progress)
        layout.addWidget(self.progress_label)

        self.summary_label = QLabel("Run the current main detector against confirmed samples.")
        self.summary_label.setWordWrap(True)
        layout.addWidget(self.summary_label)

        self.result_table = QTableWidget(0, 5)
        self.result_table.setHorizontalHeaderLabels(["Sample", "Expected", "Detected", "Exact", "F1"])
        self.result_table.verticalHeader().setVisible(False)
        self.result_table.horizontalHeader().setStretchLastSection(True)
        self.result_table.horizontalHeader().setSectionResizeMode(0, self.result_table.horizontalHeader().Stretch)
        self.result_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.result_table.itemSelectionChanged.connect(self._select_result)
        layout.addWidget(self.result_table, 2)

        self.code_stats_table = QTableWidget(0, 3)
        self.code_stats_table.setHorizontalHeaderLabels(["Code (CSV name)", "False positives", "False negatives"])
        self.code_stats_table.verticalHeader().setVisible(False)
        self.code_stats_table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.code_stats_table, 1)

        self.diagnostic_table = QTableWidget(0, 5)
        self.diagnostic_table.setHorizontalHeaderLabels(["Slot", "Prediction", "Score", "Reason", "Top candidates"])
        self.diagnostic_table.verticalHeader().setVisible(False)
        self.diagnostic_table.horizontalHeader().setStretchLastSection(True)
        self.diagnostic_table.setSelectionBehavior(QTableWidget.SelectRows)
        self._register_preview_table(self.diagnostic_table, "diagnostic")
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
        self.manifest_data, self.samples = discover_samples(
            self.current_folder,
            self.manifest_path,
            recursive=self.current_folder == GROUP_SAMPLE_DIR.resolve(),
        )
        self.sample_table.setRowCount(0)
        for sample in self.samples:
            row = self.sample_table.rowCount()
            self.sample_table.insertRow(row)
            self.sample_table.setItem(row, 0, QTableWidgetItem(sample.get("name", sample["image"])))
            label = "Confirmed" if is_sample_confirmed(sample) else "Needs label"
            self.sample_table.setItem(row, 1, QTableWidgetItem(label))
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
        self.preview_hover_target = None
        self.preview_selected_target = None
        self.preview_highlight = None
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
        image = image.copy()
        if self.preview_highlight:
            self._draw_preview_highlight(image, self.preview_highlight)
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

    def _register_preview_table(self, table, source):
        table.setMouseTracking(True)
        table.viewport().setMouseTracking(True)
        table.cellEntered.connect(
            lambda row, _column, source=source: self._set_preview_hover(source, row)
        )
        table.itemSelectionChanged.connect(
            lambda source=source, table=table: self._set_preview_selection(source, table)
        )
        table.viewport().installEventFilter(self)
        self.preview_viewports[table.viewport()] = source

    def _set_preview_hover(self, source, row):
        self.preview_hover_target = (source, row)
        self._refresh_preview_highlight()

    def _set_preview_selection(self, source, table):
        rows = table.selectionModel().selectedRows()
        if rows:
            self.preview_selected_target = (source, rows[0].row())
        elif self.preview_selected_target and self.preview_selected_target[0] == source:
            self.preview_selected_target = None
        self._refresh_preview_highlight()

    def _preview_item_data(self, source, row):
        table = self.ocr_table if source == "ocr" else self.diagnostic_table
        item = table.item(row, 0)
        return item.data(Qt.UserRole) if item else None

    def _refresh_preview_highlight(self):
        hover_target = self.preview_hover_target
        selected_target = self.preview_selected_target
        if hover_target and hover_target != selected_target:
            target, style = hover_target, "hover"
        elif selected_target:
            target, style = selected_target, "selected"
        elif hover_target:
            target, style = hover_target, "hover"
        else:
            target, style = None, None
        payload = self._preview_item_data(*target) if target else None
        if not payload:
            self.preview_highlight = None
        elif target[0] == "ocr":
            name = payload.get("name") or payload.get("code") or payload.get("raw_text")
            self.preview_highlight = {
                "box": payload["box"],
                "name": name,
                "style": style,
            }
        else:
            name = payload.get("predicted_name") or ""
            self.preview_highlight = {
                "box": payload["box"],
                "name": name,
                "style": style,
            }
        self._render_image()

    def _draw_preview_highlight(self, image, highlight):
        box = highlight["box"]
        x, y = int(box["x"]), int(box["y"])
        width, height = int(box["width"]), int(box["height"])
        style = highlight.get("style")
        selected = style == "selected"
        hovered = style == "hover"
        color = (255, 0, 255) if selected else highlight.get("color", (0, 230, 255))
        thickness = 4 if selected else 2
        icon_bounds = (x, y, x + width, y + height)
        if hovered:
            self._draw_dashed_rectangle(image, icon_bounds, color, thickness)
        else:
            cv2.rectangle(image, icon_bounds[:2], icon_bounds[2:], color, thickness)

        name_width = min(TEXT_ROI_WIDTH, max(1, image.shape[1] - 1))
        name_height = min(height, max(1, image.shape[0] - 1))
        text_x = max(0, min(image.shape[1] - name_width - 1, x + width + TEXT_GAP_AFTER_ICON))
        text_y = max(0, min(image.shape[0] - name_height - 1, y))
        if name_width > 0 and name_height > 0:
            name_bounds = (
                text_x,
                text_y,
                text_x + name_width,
                text_y + name_height,
            )
            if hovered:
                self._draw_dashed_rectangle(image, name_bounds, color, thickness)
            else:
                cv2.rectangle(image, name_bounds[:2], name_bounds[2:], color, thickness)

    @staticmethod
    def _draw_dashed_rectangle(image, bounds, color, thickness, dash_length=9, gap_length=6):
        left, top, right, bottom = bounds
        for x1 in range(left, right, dash_length + gap_length):
            x2 = min(right, x1 + dash_length)
            cv2.line(image, (x1, top), (x2, top), color, thickness)
            cv2.line(image, (x1, bottom), (x2, bottom), color, thickness)
        for y1 in range(top, bottom, dash_length + gap_length):
            y2 = min(bottom, y1 + dash_length)
            cv2.line(image, (left, y1), (left, y2), color, thickness)
            cv2.line(image, (right, y1), (right, y2), color, thickness)

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Leave and watched in self.preview_viewports:
            source = self.preview_viewports[watched]
            if self.preview_hover_target and self.preview_hover_target[0] == source:
                self.preview_hover_target = None
                self._refresh_preview_highlight()
        return super().eventFilter(watched, event)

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

        self._start_task(
            task,
            self._show_ocr_suggestions,
            "Scanning icon names",
            indeterminate=True,
        )

    def _show_ocr_suggestions(self, suggestions):
        self.ocr_suggestions = suggestions
        self.preview_hover_target = None
        self.preview_selected_target = None
        self.preview_highlight = None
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
                item = QTableWidgetItem(str(value))
                if column == 0:
                    item.setData(
                        Qt.UserRole,
                        {
                            "box": suggestion["box"],
                            "name": suggestion.get("name"),
                            "code": suggestion.get("code"),
                            "raw_text": suggestion.get("raw_text"),
                        },
                    )
                self.ocr_table.setItem(row, column, item)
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
        self.manifest_data, self.samples = discover_samples(
            self.current_folder,
            self.manifest_path,
            recursive=self.current_folder == GROUP_SAMPLE_DIR.resolve(),
        )
        self.sample_table.item(row, 0).setText(saved["name"])
        self.statusBar().showMessage(f"Confirmed expected codes saved to {self.manifest_path}")

    def _make_prepared(self):
        assets = load_accuracy_assets()
        prepared, skipped = load_prepared_samples(
            self.samples,
            self.current_folder,
            assets,
        )
        if not prepared:
            raise ValueError("No confirmed, readable samples. Review OCR and save expected codes first.")
        return assets, prepared, skipped

    def _run_accuracy_test(self):
        def task(progress, cancelled):
            assets, prepared, skipped = self._make_prepared()
            result = evaluate_dataset(
                prepared,
                assets,
                progress=progress,
                cancelled=cancelled,
            )
            result.update({"prepared": prepared, "skipped": skipped})
            return result

        self._start_task(task, self._show_accuracy_result, "Testing current main detector")

    def _start_task(self, task, success_handler, message, indeterminate=False):
        if self.worker and self.worker.isRunning():
            QMessageBox.information(self, "Task running", "Wait for the current task or cancel it first.")
            return
        self.progress.setValue(0)
        self.progress_label.setText(message)
        self.activity_text = message
        self.activity_phase = 0
        self.activity_label.setText(message)
        if indeterminate:
            self.activity_bar.setRange(0, 0)
        else:
            self.activity_bar.setRange(0, 100)
        self.activity_bar.setValue(0)
        self.activity_bar.show()
        if indeterminate:
            self.activity_timer.start()
        self._set_busy(True)
        worker = TaskWorker(task)
        self.worker = worker
        worker.progress.connect(self._update_progress)
        worker.succeeded.connect(lambda result: self._task_succeeded(result, success_handler))
        worker.failed.connect(self._task_failed)
        worker.start()

    def _update_progress(self, current, total, description):
        self.progress.setValue(int(100 * current / max(1, total)))
        self.progress_label.setText(f"{current}/{total}: {description}")
        self.activity_bar.setRange(0, max(1, total))
        self.activity_bar.setValue(current)
        self.activity_label.setText(description)

    def _animate_activity(self):
        self.activity_phase = (self.activity_phase + 1) % 4
        self.activity_label.setText(self.activity_text + "." * self.activity_phase)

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
        self.activity_label.setText("Failed")
        QMessageBox.critical(self, "Accuracy test error", message)

    def _set_busy(self, busy):
        self.accuracy_button.setEnabled(not busy)
        self.ocr_button.setEnabled(not busy)
        self.cancel_button.setEnabled(busy)
        self.sample_table.setEnabled(not busy)
        self.folder_combo.setEnabled(not busy)
        self.browse_button.setEnabled(not busy)
        self.refresh_button.setEnabled(not busy)
        self.use_ocr_button.setEnabled(not busy)
        self.save_labels_button.setEnabled(not busy)
        if busy:
            return
        self.activity_timer.stop()
        self.activity_bar.hide()
        self.activity_bar.setRange(0, 100)
        self.activity_label.setText("Ready")

    def _cancel_task(self):
        if self.worker:
            self.worker.cancel()
            self.progress_label.setText("Cancelling after current image...")
            self.activity_label.setText("Cancelling...")

    def _create_report_dir(self):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = PROJECT_ROOT / "output" / "accuracy_reports" / stamp
        output_dir.mkdir(parents=True, exist_ok=True)
        self.latest_output_dir = output_dir
        return output_dir

    def _save_run_outputs(self, payload, results):
        output_dir = self._create_report_dir()
        save_json_report(output_dir / "accuracy.json", payload)
        for index, result in enumerate(results, start=1):
            image_path = Path(result["image"])
            frame = self._read_image(image_path)
            if frame is None:
                continue
            overlay_path = output_dir / f"{index:03d}_{image_path.stem}_current.png"
            save_debug_overlay(
                overlay_path,
                frame,
                result["diagnostics"],
                result["expected_codes"],
            )
        self.statusBar().showMessage(f"Report and overlays saved in {output_dir}")

    def _show_accuracy_result(self, result):
        results = result.get("results", [])
        summary = result.get("summary", {})
        self._display_results(results, summary)
        payload = {key: value for key, value in result.items() if key != "prepared"}
        self._save_run_outputs(payload, results)
        skipped = result.get("skipped", [])
        if skipped:
            self.progress_label.setText(f"Finished. Skipped unconfirmed/unreadable samples: {len(skipped)}")
        else:
            self.progress_label.setText("Accuracy test complete")

    def _display_results(self, results, summary):
        self.result_table.setRowCount(0)
        self.code_stats_table.setRowCount(0)
        self.diagnostic_table.setRowCount(0)
        for result in results:
            row = self.result_table.rowCount()
            self.result_table.insertRow(row)
            metrics = result["metrics"]
            values = (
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
        all_codes = set(summary.get("false_positives", {})) | set(summary.get("false_negatives", {}))
        for code in sorted(all_codes):
            row = self.code_stats_table.rowCount()
            self.code_stats_table.insertRow(row)
            values = (
                f"{code} ({names.get(code, 'unknown')})",
                summary.get("false_positives", {}).get(code, 0),
                summary.get("false_negatives", {}).get(code, 0),
            )
            for column, value in enumerate(values):
                self.code_stats_table.setItem(row, column, QTableWidgetItem(str(value)))

        if summary:
            self.summary_label.setText(
                f"Current main flow: Micro F1 {summary['micro_f1']:.3f} | "
                f"precision {summary['micro_precision']:.3f} | recall {summary['micro_recall']:.3f} | "
                f"exact {summary['exact']}/{summary['sample_count']} ({summary['exact_rate']:.1%})"
            )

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
        self.preview_hover_target = None
        self.preview_selected_target = None
        self.preview_highlight = None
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
            self._draw_preview_highlight(
                self.current_overlay,
                {
                    "box": box,
                    "name": diagnostic.get("predicted_name") or "",
                    "style": "result",
                    "color": color,
                },
            )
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
                item = QTableWidgetItem(str(value))
                if column == 0:
                    item.setData(
                        Qt.UserRole,
                        {
                            "box": box,
                            "predicted_name": diagnostic.get("predicted_name"),
                        },
                    )
                self.diagnostic_table.setItem(row, column, item)
        self._render_image()
        self.tabs.setCurrentIndex(0)


def main():
    app = QApplication(sys.argv)
    apply_dark_theme(app)
    window = AccuracyWindow()
    window.show()
    return app.exec_()


def apply_dark_theme(app):
    app.setStyle("Fusion")
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor("#191d23"))
    palette.setColor(QPalette.WindowText, QColor("#e5eaf0"))
    palette.setColor(QPalette.Base, QColor("#12161b"))
    palette.setColor(QPalette.AlternateBase, QColor("#20262e"))
    palette.setColor(QPalette.ToolTipBase, QColor("#242b33"))
    palette.setColor(QPalette.ToolTipText, QColor("#f2f5f8"))
    palette.setColor(QPalette.Text, QColor("#e5eaf0"))
    palette.setColor(QPalette.Button, QColor("#2a323d"))
    palette.setColor(QPalette.ButtonText, QColor("#edf1f5"))
    palette.setColor(QPalette.BrightText, QColor("#ffffff"))
    palette.setColor(QPalette.Link, QColor("#71c9b5"))
    palette.setColor(QPalette.Highlight, QColor("#3d8878"))
    palette.setColor(QPalette.HighlightedText, QColor("#ffffff"))
    app.setPalette(palette)
    app.setStyleSheet(
        """
        QWidget {
            background-color: #191d23;
            color: #e5eaf0;
            font-family: "Segoe UI";
            font-size: 10pt;
        }
        QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QTableWidget {
            background-color: #12161b;
            border: 1px solid #39434f;
            border-radius: 4px;
            padding: 4px;
            selection-background-color: #3d8878;
        }
        QTableWidget { alternate-background-color: #20262e; gridline-color: #303944; }
        QHeaderView::section {
            background-color: #252d37;
            color: #dce4ec;
            border: 0;
            border-bottom: 1px solid #46515e;
            padding: 6px;
        }
        QPushButton {
            background-color: #2a323d;
            border: 1px solid #46515e;
            border-radius: 5px;
            padding: 6px 10px;
        }
        QPushButton:hover { background-color: #354250; border-color: #71c9b5; }
        QPushButton:pressed { background-color: #202830; }
        QPushButton:disabled { color: #7f8994; background-color: #20252b; }
        QTabWidget::pane { border: 1px solid #39434f; top: -1px; }
        QTabBar::tab {
            background-color: #20262e;
            border: 1px solid #39434f;
            padding: 7px 12px;
            margin-right: 2px;
        }
        QTabBar::tab:selected { background-color: #303b46; border-bottom-color: #71c9b5; }
        QProgressBar {
            background-color: #12161b;
            border: 1px solid #39434f;
            border-radius: 4px;
            text-align: center;
        }
        QProgressBar::chunk { background-color: #49a991; border-radius: 3px; }
        QLabel#activityLabel { color: #8cdbc9; font-weight: bold; min-width: 120px; }
        QCheckBox { spacing: 7px; }
        QScrollBar:vertical { background: #171b21; width: 12px; margin: 0; }
        QScrollBar::handle:vertical { background: #46515e; min-height: 24px; border-radius: 5px; }
        QScrollBar:horizontal { background: #171b21; height: 12px; margin: 0; }
        QScrollBar::handle:horizontal { background: #46515e; min-width: 24px; border-radius: 5px; }
        """
    )


if __name__ == "__main__":
    raise SystemExit(main())
