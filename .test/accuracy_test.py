"""Evaluate the current main.py icon detector against confirmed samples."""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from accuracy_core import (
    CURRENT_DETECTION_CONFIG,
    discover_samples,
    evaluate_dataset,
    load_accuracy_assets,
    load_prepared_samples,
    save_debug_overlay,
    save_json_report,
)


DEFAULT_MANIFEST = PROJECT_ROOT / ".test" / "samples" / "samples.json"
GROUP_SAMPLE_DIR = PROJECT_ROOT / "src" / "img" / "group"
GROUP_MANIFEST = GROUP_SAMPLE_DIR / "icon_detection_samples.json"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Test the current main.py icon detector against confirmed samples."
    )
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument(
        "--group-samples",
        action="store_true",
        help="Use the accuracy manifest in src/img/group/.",
    )
    parser.add_argument(
        "--sample-dir",
        default=None,
        help="Image folder (defaults to the selected manifest's folder).",
    )
    parser.add_argument("--verbose", action="store_true", help="Print per-slot detector diagnostics.")
    parser.add_argument("--report", default=None, help="Write a JSON report to this path.")
    parser.add_argument("--debug-dir", default=None, help="Write annotated detection images to this folder.")
    args = parser.parse_args(argv)

    if args.group_samples and args.manifest == str(DEFAULT_MANIFEST):
        args.manifest = str(GROUP_MANIFEST)
    return args


def _resolve_path(value, base):
    path = Path(value)
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def _choose_sample_dir(manifest_path, explicit_dir=None):
    if explicit_dir:
        return _resolve_path(explicit_dir, Path.cwd())

    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    configured_dir = manifest_data.get("sample_dir")
    if configured_dir:
        return _resolve_path(configured_dir, manifest_path.parent)

    image_names = {
        Path(sample.get("image", "")).name
        for sample in manifest_data.get("samples", [])
        if sample.get("image")
    }
    candidates = [manifest_path.parent]
    if manifest_path.parent.is_dir():
        candidates.extend(path for path in manifest_path.parent.iterdir() if path.is_dir())

    def matching_images(folder):
        return sum((folder / image_name).is_file() for image_name in image_names)

    return max(candidates, key=matching_images)


def _print_summary(summary):
    print("\nSummary")
    print(
        "current: "
        f"exact={summary['exact']}/{summary['sample_count']} "
        f"({summary['exact_rate']:.1%}) "
        f"precision={summary['micro_precision']:.1%} "
        f"recall={summary['micro_recall']:.1%} "
        f"micro_f1={summary['micro_f1']:.1%}"
    )
    if summary["false_negatives"]:
        print(f"false negatives: {summary['false_negatives']}")
    if summary["false_positives"]:
        print(f"false positives: {summary['false_positives']}")


def main(argv=None):
    args = parse_args(argv)
    manifest_path = _resolve_path(args.manifest, Path.cwd())
    if not manifest_path.is_file():
        print(f"Manifest not found: {manifest_path}")
        return 2

    if args.group_samples:
        sample_dir = _resolve_path(args.sample_dir, Path.cwd()) if args.sample_dir else GROUP_SAMPLE_DIR
    else:
        sample_dir = _choose_sample_dir(manifest_path, args.sample_dir)
    _, samples = discover_samples(sample_dir, manifest_path, recursive=args.group_samples)
    if not samples:
        print(f"No sample images found in {sample_dir}")
        return 2

    assets = load_accuracy_assets()
    prepared, skipped = load_prepared_samples(samples, sample_dir, assets)
    for sample in skipped:
        print(f"[SKIP] {sample}")
    if not prepared:
        print("No confirmed, readable samples. Confirm expected codes in the GUI first.")
        return 2

    print(f"Current main flow config: {vars(CURRENT_DETECTION_CONFIG)}")
    print(f"Testing {len(prepared)} confirmed sample(s) from {sample_dir}")

    def progress(current, total, name):
        print(f"[{current}/{total}] {name}")

    result = evaluate_dataset(prepared, assets, progress=progress)
    for row in result["results"]:
        metrics = row["metrics"]
        print(f"\nSample: {row['name']}")
        print(f"Image: {row['image']}")
        print(f"Expected: {row['expected_codes']}")
        print(
            f"current: {row['actual_codes']} | exact={metrics['exact']} "
            f"precision={metrics['precision']:.1%} recall={metrics['recall']:.1%} "
            f"f1={metrics['f1']:.1%}"
        )
        if metrics["missing"] or metrics["unexpected"]:
            print(f"     missing={metrics['missing']} unexpected={metrics['unexpected']}")
        if args.verbose:
            diagnostics = row["diagnostics"]
            slot_codes = row.get("slot_expected_codes", [])
            aligned_slots = len(slot_codes) == len(diagnostics)
            for index, diagnostic in enumerate(diagnostics):
                target = slot_codes[index] if aligned_slots else None
                candidates = diagnostic.get("candidates", [])
                target_candidate = next(
                    (candidate for candidate in candidates if candidate["code"] == target),
                    None,
                )
                if target_candidate:
                    score_rank = next(
                        rank for rank, candidate in enumerate(candidates, start=1)
                        if candidate["code"] == target
                    )
                    target_status = (
                        f"target={target} score-rank={score_rank} "
                        f"score={target_candidate['score']:.3f} "
                        f"hog={target_candidate.get('hog_score', 0):.3f}"
                    )
                elif target in diagnostic.get("excluded_codes", []):
                    target_status = f"target={target} already claimed by an earlier slot"
                elif target:
                    target_status = f"target={target} outside diagnostic top candidates"
                else:
                    target_status = "slot target unavailable (row counts differ)"

                candidate_text = ", ".join(
                    f"{candidate['code']}={candidate['score']:.3f}"
                    f"[hog={candidate.get('hog_score', 0):.2f}]"
                    for candidate in candidates[:5]
                )
                best = diagnostic.get("best_candidate")
                best_text = f"{best['code']}:{best['score']:.3f}" if best else "none"
                print(
                    f"     slot {diagnostic['slot']}: {target_status}; "
                    f"result={diagnostic.get('predicted_code') or 'no match'} best={best_text} "
                    f"reason={diagnostic.get('reason')} candidates=[{candidate_text}]"
                )

    summary = result["summary"]
    _print_summary(summary)

    if args.debug_dir:
        debug_dir = _resolve_path(args.debug_dir, Path.cwd())
        for index, row in enumerate(result["results"], start=1):
            try:
                encoded_image = np.fromfile(row["image"], dtype=np.uint8)
            except OSError:
                encoded_image = np.empty((0,), dtype=np.uint8)
            frame = cv2.imdecode(encoded_image, cv2.IMREAD_COLOR) if encoded_image.size else None
            if frame is None:
                continue
            overlay = debug_dir / f"{index:03d}_{Path(row['image']).stem}_current.png"
            save_debug_overlay(overlay, frame, row["diagnostics"], row["expected_codes"])
        print(f"Debug overlays saved to: {debug_dir}")

    if args.report:
        report_path = _resolve_path(args.report, Path.cwd())
        payload = {
            "manifest": str(manifest_path),
            "sample_dir": str(sample_dir),
            "config": result["config"],
            "skipped": skipped,
            **result,
        }
        save_json_report(report_path, payload)
        print(f"Report saved to: {report_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
