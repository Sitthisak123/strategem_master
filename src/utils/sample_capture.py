from datetime import datetime
from pathlib import Path

import cv2


def save_raw_sample(frame, output_dir):
    """Save a captured BGR frame as a uniquely named PNG sample."""
    if frame is None or frame.size == 0:
        raise ValueError("Cannot save an empty screenshot.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_path = output_dir / f"capture_{timestamp}.png"
    suffix = 1
    while output_path.exists():
        output_path = output_dir / f"capture_{timestamp}_{suffix}.png"
        suffix += 1

    if not cv2.imwrite(str(output_path), frame):
        raise OSError(f"Failed to save raw screenshot: {output_path}")
    return output_path
