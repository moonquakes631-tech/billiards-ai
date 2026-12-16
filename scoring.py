"""Provisional, interpretable frontal-view action scoring."""
from dataclasses import dataclass
import math


RUBRIC_VERSION = 'front-v0-provisional'
STRAIGHTNESS_BANDS = ((.05, 5), (.10, 4), (.20, 3), (.35, 2), (.50, 1), (math.inf, 0))
CHIN_ALIGNMENT_BANDS = ((.10, 5), (.20, 4), (.35, 3), (.50, 2), (.75, 1), (math.inf, 0))


@dataclass(frozen=True)
class ScoreResult:
    stroke_points: int | None
    chin_points: int | None
    total: float | None
    stroke_ratio: float | None
    chin_ratio: float | None
    ball_diameter_px: float | None
    rubric_version: str = RUBRIC_VERSION


def band_score(ratio, bands):
    if ratio is None or not math.isfinite(float(ratio)) or ratio < 0:
        return None
    return next(points for ceiling, points in bands if ratio <= ceiling)


def score_front(stroke_sway_px, chin_offset_px, ball_diameter_px):
    """Return a 100-point weighted score; missing inputs never become zeroes."""
    scale = float(ball_diameter_px) if ball_diameter_px is not None else None
    if scale is None or not math.isfinite(scale) or scale <= 0:
        return ScoreResult(None, None, None, None, None, None)
    stroke_ratio = (float(stroke_sway_px) / scale
                    if stroke_sway_px is not None and math.isfinite(float(stroke_sway_px)) else None)
    chin_ratio = (float(chin_offset_px) / scale
                  if chin_offset_px is not None and math.isfinite(float(chin_offset_px)) else None)
    stroke = band_score(stroke_ratio, STRAIGHTNESS_BANDS)
    chin = band_score(chin_ratio, CHIN_ALIGNMENT_BANDS)
    total = round(stroke * 16 + chin * 4, 1) if stroke is not None and chin is not None else None
    return ScoreResult(stroke, chin, total, stroke_ratio, chin_ratio, scale)
