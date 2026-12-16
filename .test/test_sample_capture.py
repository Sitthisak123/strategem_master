import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.sample_capture import save_raw_sample


class SampleCaptureTests(unittest.TestCase):
    def test_saves_raw_frame_as_lossless_png_with_unique_names(self):
        frame = np.zeros((12, 16, 3), dtype=np.uint8)
        frame[2:8, 3:11] = (15, 130, 240)

        with TemporaryDirectory() as temp_dir:
            first_path = save_raw_sample(frame, temp_dir)
            second_path = save_raw_sample(frame, temp_dir)

            saved_frame = cv2.imread(str(first_path), cv2.IMREAD_COLOR)

        self.assertEqual(first_path.suffix, ".png")
        self.assertNotEqual(first_path, second_path)
        np.testing.assert_array_equal(saved_frame, frame)

    def test_rejects_empty_frames(self):
        with TemporaryDirectory() as temp_dir:
            with self.assertRaisesRegex(ValueError, "empty screenshot"):
                save_raw_sample(np.empty((0, 0, 3), dtype=np.uint8), temp_dir)


if __name__ == "__main__":
    unittest.main()
