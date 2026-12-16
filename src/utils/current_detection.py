"""Shared configuration and entry point for the detector used by main.py."""

from dataclasses import dataclass

from src.utils.strategem_detection import HOG_MATCH_THRESHOLD, detect_strategems_hog


@dataclass(frozen=True)
class CurrentDetectionConfig:
    match_threshold: float = HOG_MATCH_THRESHOLD
    skip_first: int = 2
    max_results: int = 4
    include_defaults: bool = False


CURRENT_DETECTION_CONFIG = CurrentDetectionConfig()


def detect_current_flow(
    screenshot,
    assets,
    *,
    return_diagnostics=False,
    debug_dir="./output/debug",
    verbose=False,
):
    """Run the single HOG detector flow shared with the main application."""
    if not getattr(assets, "templates", None):
        return ([], []) if return_diagnostics else []

    config = CURRENT_DETECTION_CONFIG
    return detect_strategems_hog(
        screenshot,
        assets,
        match_threshold=config.match_threshold,
        include_defaults=config.include_defaults,
        max_results=config.max_results,
        skip_first=config.skip_first,
        verbose=verbose,
        return_diagnostics=return_diagnostics,
        debug_dir=debug_dir,
    )
