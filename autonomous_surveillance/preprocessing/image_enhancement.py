"""Optional low-light / contrast enhancement for difficult conditions."""

from __future__ import annotations

import cv2
import numpy as np


def apply_clahe(frame: np.ndarray, clip_limit: float = 2.0, tile_grid: tuple[int, int] = (8, 8)) -> np.ndarray:
    """Contrast-limited adaptive histogram equalization in LAB space."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    l_chan = clahe.apply(l_chan)
    merged = cv2.merge([l_chan, a_chan, b_chan])
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def apply_gamma(frame: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """Gamma correction. gamma < 1 brightens; gamma > 1 darkens."""
    if abs(gamma - 1.0) < 1e-3:
        return frame
    inv = 1.0 / max(gamma, 1e-6)
    table = np.array([(i / 255.0) ** inv * 255 for i in range(256)]).astype("uint8")
    return cv2.LUT(frame, table)


def enhance_frame(
    frame: np.ndarray,
    *,
    use_clahe: bool = True,
    gamma: float = 1.0,
) -> np.ndarray:
    out = frame
    if use_clahe:
        out = apply_clahe(out)
    if abs(gamma - 1.0) >= 1e-3:
        out = apply_gamma(out, gamma)
    return out
