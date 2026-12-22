from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RestorationConfig:
    """Central configuration for all image restoration thresholds and paths."""

    input_dir: Path = Path("photos")
    output_dir: Path = Path("output")
    review_dir: Path = Path("review")

    # Output settings
    min_target_width: int = 400
    jpeg_quality: int = 95
    max_workers: int = 8
    executor: str = "process"  # "process" or "thread"

    # Safety guards
    min_image_dim: int = 32
    max_auto_deskew_deg: float = 5.0
    min_auto_deskew_deg: float = 0.5
    high_skew_flag_deg: float = 4.5

    # Review flagging thresholds
    extreme_blur_lap: float = 32.0
    very_low_res_width: int = 180
    min_valid_aspect: float = 0.62
    max_valid_aspect: float = 1.05
    min_crop_keep_ratio: float = 0.70
    heavy_edit_fg_ratio: float = 0.0055
    heavy_edit_fg_count: int = 6
    heavy_edit_total_ratio: float = 0.045

    # Tone & exposure thresholds (fairness-aware: separates underexposure from dark skin)
    hazy_p5_thresh: float = 62.0
    hazy_dyn_range_thresh: float = 130.0
    dark_face_L: float = 118.0
    underexposed_p90_L: float = 178.0
    overexposed_face_L: float = 196.0
    magenta_a_thresh: float = 24.5
    green_a_thresh: float = 4.5
    yellow_b_thresh: float = 27.5
    cold_b_thresh: float = -4.0

    # Supported image extensions
    extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png")
