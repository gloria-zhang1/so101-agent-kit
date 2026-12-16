"""Where the real table is, against the calibrated one (motion layer).

On 2026-12-12 the real table sat 30-35 mm off the calibrated plane, and calibrate_tip folded that
error into the fingertip estimate (tip_below_tool_mm near -35 mm on both arms). Touching several bare
spots and fitting a plane to where the fingertips stopped separates two things. The offset is a table
offset plus the fingertip estimate's error, the same everywhere. The tilt and the leftover scatter
belong to the table and the arm's calibration.

fit() takes the fingertip heights above the calibrated table at each touched spot, with each spot's
board x and y, and fits height = a + b*x + c*y. tilt_explains says how much of the spot-to-spot scatter
the tilt accounts for. On 2026-12-13 the real arms' tilts explained 16% and 40%: with 6 noisy spots a fitted
tilt is mostly noise, so a saved correction keeps the tilt only when it explains most of the scatter.
Nothing here writes a calibration: a new table calibration needs the owner's approval.
"""
from __future__ import annotations

import math

import numpy as np


def fit(xy_mm, heights_mm):
    """Plane fit of measured heights above the calibrated table. Returns the mean offset, the tilt (deg)
    and which way the table falls away, and how flat a plane explains it (rms and worst residual)."""
    xy = np.asarray(xy_mm, float).reshape(-1, 2)
    h = np.asarray(heights_mm, float).ravel()
    n = len(h)
    if n < 3:
        raise ValueError("A plane needs at least 3 touched spots (6 or more show how flat it is).")
    design = np.c_[np.ones(n), xy]
    (a, b, c), *_ = np.linalg.lstsq(design, h, rcond=None)
    residual = h - design @ np.array([a, b, c])
    slope = math.hypot(b, c)
    spread = float(np.sum((h - h.mean()) ** 2))
    explained = 1.0 if spread < 1e-9 else max(0.0, 1.0 - float(np.sum(residual ** 2)) / spread)
    return dict(spots=n, coef=[round(float(a), 4), round(float(b), 6), round(float(c), 6)],
                offset_mm=round(float(h.mean()), 1), spread_mm=round(float(h.max() - h.min()), 1),
                tilt_deg=round(math.degrees(math.atan(slope)), 2),
                lower_toward_board_xy=None if slope < 1e-9 else [round(float(-b / slope), 3), round(float(-c / slope), 3)],
                rms_mm=round(float(np.sqrt(np.mean(residual ** 2))), 1),
                tilt_explains=round(explained, 2),                     # share of the spot-to-spot scatter the tilt explains
                worst_mm=round(float(np.abs(residual).max()), 1),
                note=("3 spots fit any plane exactly; 6 or more show how flat the table is." if n == 3 else None))
