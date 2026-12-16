import csv
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.automation_pipeline import (
    TEXT_GAP_AFTER_ICON,
    TEXT_ROI_WIDTH,
    build_strategem_lookup,
    find_strategem_by_ocr,
)
from src.utils.current_detection import CURRENT_DETECTION_CONFIG, detect_current_flow
from src.utils.strategem_detection import (
    detect_icon_boxes_new,
    get_hud_region,
    is_default_strategem,
    load_detection_assets,
)


CSV_PATH = PROJECT_ROOT / "src" / "strategems.csv"
TEMPLATE_DIR = PROJECT_ROOT / "img"


def load_accuracy_assets():
    return load_detection_assets(csv_file=str(CSV_PATH), img_dir=str(TEMPLATE_DIR))


def discover_samples(sample_dir, manifest_path, recursive=False):
    """Combine manifest labels with image files discovered in the selected folder."""
    sample_dir = Path(sample_dir)
    manifest_path = Path(manifest_path)
    try:
        manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        manifest_data = {
            "description": "Canny/edge icon detection accuracy samples.",
            "samples": [],
        }

    known_by_path = {
        Path(row.get("image", "")).as_posix(): row
        for row in manifest_data.get("samples", [])
        if row.get("image")
    }
    known_by_name = {
        Path(row.get("image", "")).name: row
        for row in manifest_data.get("samples", [])
        if row.get("image")
    }
    paths = sample_dir.rglob("*") if recursive else sample_dir.iterdir() if sample_dir.is_dir() else ()
    image_files = sorted(
        (
            path for path in paths
            if path.is_file() and path.suffix.casefold() in {".png", ".jpg", ".jpeg", ".bmp"}
        ),
        key=lambda path: path.as_posix().casefold(),
    )
    samples = []
    for image_path in image_files:
        relative_image = image_path.relative_to(sample_dir).as_posix()
        saved_sample = known_by_path.get(relative_image) or known_by_name.get(image_path.name)
        sample = dict(saved_sample) if saved_sample else {
            "name": image_path.stem,
            "image": relative_image,
            "expected_codes": [],
            "ground_truth_confirmed": False,
        }
        sample["image"] = relative_image
        samples.append(sample)
    return manifest_data, samples


def normalize_codes(codes):
    return [str(code).strip() for code in codes if str(code).strip()]


def compare_codes(expected, actual):
    expected_counter = Counter(expected)
    actual_counter = Counter(actual)
    correct = sum(min(expected_counter[code], actual_counter[code]) for code in expected_counter)
    precision = correct / len(actual) if actual else (1.0 if not expected else 0.0)
    recall = correct / len(expected) if expected else (1.0 if not actual else 0.0)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "exact": expected == actual,
        "correct": correct,
        "expected_count": len(expected),
        "actual_count": len(actual),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "missing": list((expected_counter - actual_counter).elements()),
        "unexpected": list((actual_counter - expected_counter).elements()),
    }


def slot_expected_codes_for_sample(sample):
    expected = normalize_codes(sample.get("expected_codes", []))
    skip_first = CURRENT_DETECTION_CONFIG.skip_first
    return expected[skip_first:] if len(expected) > skip_first else []


def expected_codes_for_sample(sample, assets):
    expected = slot_expected_codes_for_sample(sample)
    if not CURRENT_DETECTION_CONFIG.include_defaults:
        expected = [
            code for code in expected
            if code not in assets.strategems_by_code
            or not is_default_strategem(assets.strategems_by_code[code])
        ]
    max_results = CURRENT_DETECTION_CONFIG.max_results
    if max_results > 0:
        expected = expected[-max_results:]
    return expected


def load_ocr_lookup(csv_path=CSV_PATH):
    with open(csv_path, "r", encoding="utf-8", newline="") as csv_file:
        entries = list(csv.DictReader(csv_file))
    return build_strategem_lookup(entries)


def suggest_codes_from_image(frame, strategem_lookup):
    """Suggest full ordered ground-truth codes using OCR over each detected HUD row."""
    if frame is None or frame.size == 0:
        return []

    hud, hud_region = get_hud_region(frame)
    boxes = detect_icon_boxes_new(hud, hud_region.scale)
    suggestions = []
    for slot, (y, x, width, height, icon_image) in enumerate(boxes, start=1):
        text_start = min(hud.shape[1] - 1, x + width + TEXT_GAP_AFTER_ICON)
        text_end = min(hud.shape[1], text_start + TEXT_ROI_WIDTH)
        text_roi = hud[y:y + height, text_start:text_end]
        text_roi = text_roi[:text_roi.shape[0] // 2, :]
        info, raw_text, score = find_strategem_by_ocr(text_roi, strategem_lookup)
        suggestions.append({
            "slot": slot,
            "raw_text": raw_text,
            "name": info["Name"] if info else "",
            "code": info["Code"] if info else "",
            "score": float(score),
            "box": {
                "x": int(x + hud_region.left),
                "y": int(y + hud_region.top),
                "width": int(width),
                "height": int(height),
            },
            "icon_image": icon_image.copy(),
        })
    return suggestions


def parse_expected_codes(text, known_codes):
    tokens = [token.strip() for token in text.replace(";", ",").replace("\n", ",").split(",")]
    codes = [token for token in tokens if token]
    invalid = [code for code in codes if code not in known_codes]
    return codes, invalid


def save_confirmed_expected_codes(
    manifest_path,
    image_path,
    expected_codes,
    name=None,
    apply_skip_first_to_expected=False,
):
    manifest_path = Path(manifest_path)
    image_path = Path(image_path)
    try:
        manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        manifest_data = {"description": "Canny/edge icon detection accuracy samples.", "samples": []}

    try:
        relative_image = image_path.resolve().relative_to(manifest_path.parent.resolve()).as_posix()
    except ValueError:
        relative_image = image_path.name
    samples = manifest_data.setdefault("samples", [])
    sample = next(
        (
            row for row in samples
            if Path(row.get("image", "")).as_posix() == relative_image
            or Path(row.get("image", "")).name == image_path.name
        ),
        None,
    )
    if sample is None:
        sample = {"name": name or image_path.stem, "image": relative_image}
        samples.append(sample)

    sample["name"] = name or sample.get("name") or image_path.stem
    sample["image"] = relative_image
    sample["expected_codes"] = normalize_codes(expected_codes)
    sample["ground_truth_confirmed"] = True
    sample["apply_skip_first_to_expected"] = bool(apply_skip_first_to_expected)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
    temp_path.write_text(json.dumps(manifest_data, indent=2), encoding="utf-8")
    temp_path.replace(manifest_path)
    return sample


def is_sample_confirmed(sample):
    if "ground_truth_confirmed" in sample:
        return bool(sample["ground_truth_confirmed"])
    return bool(normalize_codes(sample.get("expected_codes", [])))


def load_prepared_samples(samples, sample_dir, assets):
    prepared = []
    skipped = []
    for sample in samples:
        if not sample.get("enabled", True) or not is_sample_confirmed(sample):
            skipped.append(sample.get("image", "(unnamed sample)"))
            continue
        image_path = Path(sample_dir) / sample["image"]
        try:
            encoded_image = np.fromfile(str(image_path), dtype=np.uint8)
        except OSError:
            encoded_image = np.empty((0,), dtype=np.uint8)
        frame = cv2.imdecode(encoded_image, cv2.IMREAD_COLOR) if encoded_image.size else None
        if frame is None:
            skipped.append(f"Unreadable: {image_path}")
            continue
        prepared.append({
            "sample": sample,
            "image_path": image_path,
            "frame": frame,
            "slot_expected_codes": slot_expected_codes_for_sample(sample),
            "expected": expected_codes_for_sample(sample, assets),
        })
    return prepared, skipped


def run_detector_with_diagnostics(frame, assets):
    return detect_current_flow(
        frame,
        assets,
        return_diagnostics=True,
        debug_dir=None,
        verbose=False,
    )


def evaluate_sample(prepared_sample, assets):
    expected = prepared_sample["expected"]
    matches, diagnostics = run_detector_with_diagnostics(
        prepared_sample["frame"],
        assets,
    )
    actual = [entry["code"] for entry in matches]
    metrics = compare_codes(expected, actual)
    return {
        "name": prepared_sample["sample"].get("name", prepared_sample["image_path"].name),
        "image": str(prepared_sample["image_path"]),
        "expected_codes": expected,
        "slot_expected_codes": prepared_sample.get("slot_expected_codes", []),
        "actual_codes": actual,
        "metrics": metrics,
        "matches": matches,
        "diagnostics": diagnostics,
    }


def summarize_samples(sample_results):
    expected_count = sum(row["metrics"]["expected_count"] for row in sample_results)
    actual_count = sum(row["metrics"]["actual_count"] for row in sample_results)
    correct_count = sum(row["metrics"]["correct"] for row in sample_results)
    exact_count = sum(row["metrics"]["exact"] for row in sample_results)
    precision = correct_count / actual_count if actual_count else (1.0 if not expected_count else 0.0)
    recall = correct_count / expected_count if expected_count else (1.0 if not actual_count else 0.0)
    micro_f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    count = len(sample_results)
    false_positives = Counter()
    false_negatives = Counter()
    for row in sample_results:
        false_positives.update(row["metrics"]["unexpected"])
        false_negatives.update(row["metrics"]["missing"])
    return {
        "sample_count": count,
        "expected_total": expected_count,
        "detected_total": actual_count,
        "correct_total": correct_count,
        "exact": exact_count,
        "exact_rate": exact_count / count if count else 0.0,
        "micro_precision": precision,
        "micro_recall": recall,
        "micro_f1": micro_f1,
        "avg_f1": sum(row["metrics"]["f1"] for row in sample_results) / count if count else 0.0,
        "false_positives": dict(false_positives.most_common()),
        "false_negatives": dict(false_negatives.most_common()),
    }


def evaluate_dataset(prepared_samples, assets, progress=None, cancelled=None):
    results = []
    total = max(1, len(prepared_samples))
    complete = 0
    for prepared_sample in prepared_samples:
        if cancelled and cancelled():
            return {"cancelled": True, "results": results, "summary": {}}
        results.append(evaluate_sample(prepared_sample, assets))
        complete += 1
        if progress:
            progress(complete, total, prepared_sample["image_path"].name)
    return {
        "cancelled": False,
        "results": results,
        "summary": summarize_samples(results),
        "config": dict(vars(CURRENT_DETECTION_CONFIG)),
    }


def json_safe(value):
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items() if key != "icon_image"}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if hasattr(value, "item"):
        return value.item()
    return value


def save_json_report(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(payload), indent=2), encoding="utf-8")
    return path


def save_debug_overlay(path, frame, diagnostics, expected_codes=()):
    output = frame.copy()
    expected = set(normalize_codes(expected_codes))
    for diagnostic in diagnostics:
        box = diagnostic["box"]
        x1, y1 = box["x"], box["y"]
        x2, y2 = x1 + box["width"], y1 + box["height"]
        predicted = diagnostic.get("predicted_code")
        if not diagnostic.get("accepted"):
            color = (0, 191, 255)
        elif predicted in expected:
            color = (0, 200, 0)
        else:
            color = (0, 0, 255)
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
        label = f"{diagnostic['slot']}: {predicted or diagnostic['reason']}"
        cv2.putText(output, label, (x1, max(20, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), output)
    return path
