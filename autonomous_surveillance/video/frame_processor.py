"""Per-frame resize and optional enhancement."""

from __future__ import annotations

import cv2
import numpy as np

from autonomous_surveillance.config.settings import PreprocessSettings
from autonomous_surveillance.preprocessing.image_enhancement import enhance_frame


def resize_keep_aspect(frame: np.ndarray, max_width: int) -> np.ndarray:
    if max_width <= 0 or frame.shape[1] <= max_width:
        return frame
    h, w = frame.shape[:2]
    scale = max_width / float(w)
    new_size = (int(w * scale), int(h * scale))
    return cv2.resize(frame, new_size, interpolation=cv2.INTER_LINEAR)


def process_frame(frame: np.ndarray, settings: PreprocessSettings) -> np.ndarray:
    out = resize_keep_aspect(frame, settings.max_width)
    if settings.enable_enhancement:
        out = enhance_frame(out, use_clahe=settings.use_clahe, gamma=settings.gamma)
    return out
