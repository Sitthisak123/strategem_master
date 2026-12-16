import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEST_DIR = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(TEST_DIR) not in sys.path:
    sys.path.insert(0, str(TEST_DIR))

from accuracy_core import (
    CURRENT_DETECTION_CONFIG,
    compare_codes,
    discover_samples,
    expected_codes_for_sample,
    is_sample_confirmed,
    save_confirmed_expected_codes,
    summarize_samples,
)
from src.utils.current_detection import detect_current_flow
from src.utils.strategem_detection import filter_known_duplicate_templates


class AccuracyCoreTests(unittest.TestCase):
    def test_compare_codes_uses_multiset_for_metrics_and_order_for_exact(self):
        result = compare_codes(["a", "b"], ["b", "a"])
        self.assertEqual(result["correct"], 2)
        self.assertEqual(result["precision"], 1.0)
        self.assertEqual(result["recall"], 1.0)
        self.assertFalse(result["exact"])

    def test_discover_samples_includes_unlabeled_images(self):
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            (tmp_path / "screen.png").write_bytes(b"placeholder")
            manifest_path = tmp_path / "samples.json"
            manifest_path.write_text(json.dumps({"samples": []}), encoding="utf-8")

            _manifest, samples = discover_samples(tmp_path, manifest_path)

            self.assertEqual([sample["image"] for sample in samples], ["screen.png"])
            self.assertFalse(is_sample_confirmed(samples[0]))

    def test_recursive_discovery_preserves_relative_image_paths_and_labels(self):
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            nested = tmp_path / "nested"
            nested.mkdir()
            (nested / "screen.png").write_bytes(b"placeholder")
            manifest_path = tmp_path / "samples.json"
            manifest_path.write_text(
                json.dumps({"samples": [{"image": "screen.png", "expected_codes": ["12"]}]}),
                encoding="utf-8",
            )

            _manifest, samples = discover_samples(tmp_path, manifest_path, recursive=True)

            self.assertEqual(samples[0]["image"], "nested/screen.png")
            self.assertEqual(samples[0]["expected_codes"], ["12"])
            self.assertTrue(is_sample_confirmed(samples[0]))

    def test_saving_labels_marks_ground_truth_confirmed(self):
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            image_path = tmp_path / "screen.png"
            manifest_path = tmp_path / "samples.json"

            saved = save_confirmed_expected_codes(
                manifest_path,
                image_path,
                ["12", "34"],
                apply_skip_first_to_expected=True,
            )

            self.assertTrue(is_sample_confirmed(saved))
            self.assertEqual(saved["expected_codes"], ["12", "34"])
            self.assertTrue(saved["apply_skip_first_to_expected"])

    def test_saving_nested_sample_keeps_its_relative_path(self):
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            nested = tmp_path / "nested"
            nested.mkdir()
            image_path = nested / "screen.png"
            manifest_path = tmp_path / "samples.json"

            saved = save_confirmed_expected_codes(manifest_path, image_path, ["12"])

            self.assertEqual(saved["image"], "nested/screen.png")

    def test_expected_codes_follow_current_runtime_skip_filter_and_result_limit(self):
        assets = SimpleNamespace(
            strategems_by_code={
                "d1": {"name": "Reinforce"},
                "d2": {"name": "Resupply"},
                "d3": {"name": "Eagle Rearm"},
            }
        )

        expected = expected_codes_for_sample(
            {"expected_codes": ["d1", "d2", "d3", "a", "b", "c", "d", "e"]},
            assets,
        )

        self.assertEqual(expected, ["b", "c", "d", "e"])

    def test_summary_reports_micro_metrics_and_error_counts(self):
        sample = {
            "metrics": {
                "exact": False,
                "expected_count": 2,
                "actual_count": 2,
                "correct": 1,
                "precision": 0.5,
                "recall": 0.5,
                "f1": 0.5,
                "missing": ["b"],
                "unexpected": ["c"],
            }
        }

        result = summarize_samples([sample])

        self.assertEqual(result["micro_f1"], 0.5)
        self.assertEqual(result["false_positives"], {"c": 1})
        self.assertEqual(result["false_negatives"], {"b": 1})

    def test_current_flow_uses_main_runtime_detector_settings(self):
        assets = SimpleNamespace(templates={"sample": object()})
        with patch("src.utils.current_detection.detect_strategems_hog", return_value=([], [])) as detector:
            detect_current_flow(
                object(),
                assets,
                return_diagnostics=True,
                debug_dir=None,
                verbose=False,
            )

        kwargs = detector.call_args.kwargs
        self.assertEqual(kwargs["match_threshold"], CURRENT_DETECTION_CONFIG.match_threshold)
        self.assertEqual(kwargs["skip_first"], CURRENT_DETECTION_CONFIG.skip_first)
        self.assertEqual(kwargs["max_results"], CURRENT_DETECTION_CONFIG.max_results)
        self.assertFalse(kwargs["include_defaults"])
        self.assertTrue(kwargs["return_diagnostics"])

    def test_global_hog_assignment_never_reuses_a_code_or_slot(self):
        from src.utils.strategem_detection import _global_hog_assignment

        assignments = _global_hog_assignment(
            [
                [{"code": "a", "score": 0.91}, {"code": "b", "score": 0.90}],
                [{"code": "a", "score": 0.89}, {"code": "b", "score": 0.72}],
            ],
            match_threshold=0.70,
        )

        self.assertEqual(assignments[0]["code"], "a")
        self.assertEqual(assignments[1]["code"], "b")

    def test_duplicate_tectonic_drill_template_is_ignored(self):
        same_icon = np.array([[0, 255], [255, 0]], dtype=np.uint8)

        filtered = filter_known_duplicate_templates({
            "1434342": same_icon,
            "242424": same_icon.copy(),
        })

        self.assertEqual(set(filtered), {"1434342"})

    def test_corrected_tectonic_drill_template_is_kept(self):
        filtered = filter_known_duplicate_templates({
            "1434342": np.array([[0, 255]], dtype=np.uint8),
            "242424": np.array([[255, 0]], dtype=np.uint8),
        })

        self.assertEqual(set(filtered), {"1434342", "242424"})

    def test_low_confidence_tectonic_template_metadata_is_ignored(self):
        filtered = filter_known_duplicate_templates(
            {"242424": np.array([[0, 255]], dtype=np.uint8)},
            {"242424": {"score": 0.551724}},
        )

        self.assertNotIn("242424", filtered)


if __name__ == "__main__":
    unittest.main()
