"""Shared configuration and entry point for the detector used by main.py."""

from dataclasses import dataclass

from src.utils.strategem_detection import detect_strategems_hybrid


@dataclass(frozen=True)
class CurrentDetectionConfig:
    match_threshold: float = 0.5
    hybrid_margin: float = 0.0005
    phash_candidates: int = 15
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
    """Run the same hybrid detector configuration as the main application."""
    if not getattr(assets, "templates", None):
        return ([], []) if return_diagnostics else []

    config = CURRENT_DETECTION_CONFIG
    return detect_strategems_hybrid(
        screenshot,
        assets,
        match_threshold=config.match_threshold,
        include_defaults=config.include_defaults,
        max_results=config.max_results,
        skip_first=config.skip_first,
        phash_candidates=config.phash_candidates,
        hybrid_margin=config.hybrid_margin,
        verbose=verbose,
        return_diagnostics=return_diagnostics,
        debug_dir=debug_dir,
    )
