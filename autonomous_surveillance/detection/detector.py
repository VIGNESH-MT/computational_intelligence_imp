"""YOLO multi-class detector (all 80 COCO classes)."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from ultralytics import YOLO

from autonomous_surveillance.config.settings import DetectionSettings, model_path
from autonomous_surveillance.detection.postprocessing import (
    Detection,
    FrameDetections,
    detections_from_ultralytics,
)


class ObjectDetector:
    """Wraps Ultralytics YOLO for predict and track."""

    def __init__(self, settings: DetectionSettings | None = None) -> None:
        self.settings = settings or DetectionSettings()
        self.model = YOLO(model_path(self.settings.model_name))
        self._names = self.model.names

    @property
    def class_names(self) -> dict[int, str]:
        return dict(self._names)

    def predict(self, frame: np.ndarray) -> FrameDetections:
        t0 = time.perf_counter()
        kwargs: dict[str, Any] = {
            "conf": self.settings.confidence,
            "iou": self.settings.iou,
            "imgsz": self.settings.imgsz,
            "verbose": False,
        }
        if self.settings.device:
            kwargs["device"] = self.settings.device
        results = self.model.predict(frame, **kwargs)
        inference_ms = (time.perf_counter() - t0) * 1000.0
        detections = detections_from_ultralytics(results[0], conf_threshold=0.0)
        return FrameDetections(frame_index=-1, detections=detections, inference_ms=inference_ms)

    def track(
        self,
        frame: np.ndarray,
        *,
        tracker: str = "bytetrack.yaml",
        persist: bool = True,
    ) -> FrameDetections:
        t0 = time.perf_counter()
        kwargs: dict[str, Any] = {
            "conf": self.settings.confidence,
            "iou": self.settings.iou,
            "imgsz": self.settings.imgsz,
            "persist": persist,
            "tracker": tracker,
            "verbose": False,
        }
        if self.settings.device:
            kwargs["device"] = self.settings.device
        results = self.model.track(frame, **kwargs)
        inference_ms = (time.perf_counter() - t0) * 1000.0
        detections = detections_from_ultralytics(results[0], conf_threshold=0.0)
        return FrameDetections(frame_index=-1, detections=detections, inference_ms=inference_ms)

    def reset_tracker(self) -> None:
        """Reset persistent tracker state between independent runs."""
        # Re-loading is the most reliable reset across Ultralytics versions.
        self.model = YOLO(model_path(self.settings.model_name))
