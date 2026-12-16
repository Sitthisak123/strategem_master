import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory


TEST_DIR = Path(__file__).resolve().parent
if str(TEST_DIR) not in sys.path:
    sys.path.insert(0, str(TEST_DIR))

from accuracy_core import (
    compare_codes,
    discover_samples,
    is_sample_confirmed,
    parse_weight_triples,
    save_confirmed_expected_codes,
    summarize_samples,
)


class AccuracyCoreTests(unittest.TestCase):
    def test_compare_codes_uses_multiset_for_precision_and_order_for_exact(self):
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

    def test_saving_labels_marks_ground_truth_confirmed_and_skip_aware(self):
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

    def test_summary_reports_dataset_micro_metrics_and_error_counts(self):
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

    def test_weight_presets_require_normalized_triples(self):
        self.assertEqual(parse_weight_triples("0.4,0.4,0.2"), [(0.4, 0.4, 0.2)])


if __name__ == "__main__":
    unittest.main()
