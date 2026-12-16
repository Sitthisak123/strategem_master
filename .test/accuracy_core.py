import csv
import itertools
import json
import math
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
from src.utils.strategem_detection import (
    detect_icon_boxes_new,
    detect_strategems_hybrid,
    detect_strategems_new,
    detect_strategems_old,
    get_hud_region,
    is_default_strategem,
    load_detection_assets,
)


CSV_PATH = PROJECT_ROOT / "src" / "strategems.csv"
TEMPLATE_DIR = PROJECT_ROOT / "img"
MAX_SWEEP_CONFIGS = 300
DETECTOR_NAMES = ("old", "new", "hybrid")


def load_accuracy_assets():
    return load_detection_assets(csv_file=str(CSV_PATH), img_dir=str(TEMPLATE_DIR))


def discover_samples(sample_dir, manifest_path):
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

    known = {
        Path(row.get("image", "")).name: row
        for row in manifest_data.get("samples", [])
        if row.get("image")
    }
    image_files = sorted(
        path for path in sample_dir.iterdir()
        if path.is_file() and path.suffix.casefold() in {".png", ".jpg", ".jpeg", ".bmp"}
    ) if sample_dir.is_dir() else []
    samples = []
    for image_path in image_files:
        sample = known.get(image_path.name, {
            "name": image_path.stem,
            "image": image_path.name,
            "expected_codes": [],
            "ground_truth_confirmed": False,
        })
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


def expected_codes_for_sample(sample, assets, skip_first, include_defaults):
    expected = normalize_codes(sample.get("expected_codes", []))
    if sample.get("apply_skip_first_to_expected", False):
        expected = expected[skip_first:] if len(expected) > skip_first else []
    if not include_defaults:
        expected = [
            code for code in expected
            if code not in assets.strategems_by_code
            or not is_default_strategem(assets.strategems_by_code[code])
        ]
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

    relative_image = image_path.name
    samples = manifest_data.setdefault("samples", [])
    sample = next(
        (row for row in samples if Path(row.get("image", "")).as_posix() == relative_image),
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


def load_prepared_samples(samples, sample_dir, assets, skip_first, include_defaults):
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
        local_skip_first = int(sample.get("skip_first", skip_first))
        prepared.append({
            "sample": sample,
            "image_path": image_path,
            "frame": frame,
            "expected": expected_codes_for_sample(
                sample,
                assets,
                local_skip_first,
                include_defaults,
            ),
            "skip_first": local_skip_first,
        })
    return prepared, skipped


def run_detector_with_diagnostics(
    detector_name,
    frame,
    assets,
    threshold=0.4,
    skip_first=2,
    include_defaults=False,
    max_results=None,
    phash_candidates=15,
    hybrid_margin=0.02,
    hybrid_weights=(0.4, 0.4, 0.2),
):
    common = {
        "screenshot": frame,
        "assets": assets,
        "match_threshold": threshold,
        "include_defaults": include_defaults,
        "max_results": max_results,
        "skip_first": skip_first,
        "verbose": False,
        "return_diagnostics": True,
        "debug_dir": None,
    }
    if detector_name == "old":
        result, diagnostics = detect_strategems_old(**common)
    elif detector_name == "new":
        result, diagnostics = detect_strategems_new(
            **common,
            phash_candidates=phash_candidates,
        )
    elif detector_name == "hybrid":
        result, diagnostics = detect_strategems_hybrid(
            **common,
            phash_candidates=phash_candidates,
            hybrid_margin=hybrid_margin,
            hybrid_weights=hybrid_weights,
        )
    else:
        raise ValueError(f"Unknown detector: {detector_name}")
    return result, diagnostics


def evaluate_sample(prepared_sample, detector_name, assets, config, include_defaults=False):
    expected = prepared_sample["expected"]
    matches, diagnostics = run_detector_with_diagnostics(
        detector_name,
        prepared_sample["frame"],
        assets,
        threshold=config["threshold"],
        skip_first=prepared_sample["skip_first"],
        include_defaults=include_defaults,
        max_results=None,
        phash_candidates=config.get("phash_candidates", 15),
        hybrid_margin=config.get("hybrid_margin", 0.02),
        hybrid_weights=config.get("hybrid_weights", (0.4, 0.4, 0.2)),
    )
    actual = [entry["code"] for entry in matches]
    metrics = compare_codes(expected, actual)
    return {
        "name": prepared_sample["sample"].get("name", prepared_sample["image_path"].name),
        "image": str(prepared_sample["image_path"]),
        "expected_codes": expected,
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


def evaluate_dataset(prepared_samples, detector_names, assets, config, include_defaults=False, progress=None, cancelled=None):
    results = {name: [] for name in detector_names}
    total = max(1, len(prepared_samples) * len(detector_names))
    complete = 0
    for prepared_sample in prepared_samples:
        for detector_name in detector_names:
            if cancelled and cancelled():
                return {"cancelled": True, "results": results, "summary": {}}
            results[detector_name].append(
                evaluate_sample(prepared_sample, detector_name, assets, config, include_defaults)
            )
            complete += 1
            if progress:
                progress(complete, total, f"{detector_name}: {prepared_sample['image_path'].name}")
    return {
        "cancelled": False,
        "results": results,
        "summary": {name: summarize_samples(rows) for name, rows in results.items()},
        "config": dict(config),
    }


def _float_values(text, field_name):
    values = [float(value.strip()) for value in text.split(",") if value.strip()]
    if not values:
        raise ValueError(f"Enter at least one value for {field_name}.")
    return values


def parse_weight_triples(text):
    triples = []
    for item in text.split(";"):
        if not item.strip():
            continue
        values = tuple(float(value.strip()) for value in item.split(","))
        if len(values) != 3 or any(value < 0 for value in values):
            raise ValueError("Each weight preset must contain three non-negative values.")
        if not math.isclose(sum(values), 1.0, abs_tol=1e-6):
            raise ValueError("Each hybrid weight preset must sum to 1.0.")
        triples.append(values)
    if not triples:
        raise ValueError("Enter at least one hybrid weight preset.")
    return triples


def build_sweep_configs(detector_names, thresholds, phash_candidates, margins, weight_triples):
    configs = []
    for detector_name in detector_names:
        if detector_name == "old":
            configs.extend(
                {"detector": detector_name, "threshold": threshold}
                for threshold in thresholds
            )
        elif detector_name == "new":
            configs.extend(
                {"detector": detector_name, "threshold": threshold, "phash_candidates": count}
                for threshold, count in itertools.product(thresholds, phash_candidates)
            )
        else:
            configs.extend(
                {
                    "detector": detector_name,
                    "threshold": threshold,
                    "phash_candidates": count,
                    "hybrid_margin": margin,
                    "hybrid_weights": weights,
                }
                for threshold, count, margin, weights in itertools.product(
                    thresholds,
                    phash_candidates,
                    margins,
                    weight_triples,
                )
            )
    if len(configs) > MAX_SWEEP_CONFIGS:
        raise ValueError(
            f"Sweep creates {len(configs)} configurations; limit is {MAX_SWEEP_CONFIGS}. "
            "Narrow the values or select fewer detectors."
        )
    return configs


def run_sweep(prepared_samples, configs, assets, include_defaults=False, progress=None, cancelled=None):
    leaderboard = []
    total_work = max(1, len(configs) * len(prepared_samples))
    complete = 0
    for config in configs:
        detector_name = config["detector"]
        detector_config = {key: value for key, value in config.items() if key != "detector"}
        sample_results = []
        for prepared_sample in prepared_samples:
            if cancelled and cancelled():
                return {"cancelled": True, "leaderboard": leaderboard}
            sample_results.append(
                evaluate_sample(prepared_sample, detector_name, assets, detector_config, include_defaults)
            )
            complete += 1
            if progress:
                progress(complete, total_work, f"{detector_name} {config}")
        summary = summarize_samples(sample_results)
        leaderboard.append({
            "detector": detector_name,
            "config": config,
            "summary": summary,
        })
    leaderboard.sort(
        key=lambda row: (
            row["summary"]["micro_f1"],
            row["summary"]["exact_rate"],
        ),
        reverse=True,
    )
    return {"cancelled": False, "leaderboard": leaderboard}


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
