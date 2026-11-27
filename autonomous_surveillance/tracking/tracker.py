"""Multi-object tracking via Ultralytics ByteTrack."""

from __future__ import annotations

import numpy as np

from autonomous_surveillance.config.settings import TrackingSettings
from autonomous_surveillance.detection.detector import ObjectDetector
from autonomous_surveillance.detection.postprocessing import FrameDetections
from autonomous_surveillance.tracking.track_manager import TrackManager


class MultiObjectTracker:
    def __init__(
        self,
        detector: ObjectDetector,
        settings: TrackingSettings | None = None,
    ) -> None:
        self.detector = detector
        self.settings = settings or TrackingSettings()
        self.manager = TrackManager(history_length=self.settings.history_length)

    def process_frame(
        self,
        frame: np.ndarray,
        frame_index: int,
        timestamp_sec: float,
    ) -> tuple[FrameDetections, list]:
        frame_dets = self.detector.track(
            frame,
            tracker=self.settings.tracker_config,
            persist=self.settings.persist,
        )
        frame_dets.frame_index = frame_index
        active = self.manager.update(frame_dets.detections, frame_index, timestamp_sec)
        return frame_dets, active

    def reset(self) -> None:
        self.manager.reset()
        self.detector.reset_tracker()
