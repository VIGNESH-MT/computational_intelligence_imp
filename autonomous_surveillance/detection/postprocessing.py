"""Detection result dataclasses and helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from autonomous_surveillance.config.class_config import class_id_to_name


@dataclass
class Detection:
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2
    class_id: int
    class_name: str
    confidence: float
    track_id: int | None = None

    @property
    def centroid(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)


@dataclass
class FrameDetections:
    frame_index: int
    detections: list[Detection] = field(default_factory=list)
    inference_ms: float = 0.0

    def by_class(self, class_name: str) -> list[Detection]:
        return [d for d in self.detections if d.class_name == class_name]

    def persons(self) -> list[Detection]:
        return self.by_class("person")

    def bags(self, bag_names: Iterable[str]) -> list[Detection]:
        names = set(bag_names)
        return [d for d in self.detections if d.class_name in names]


def filter_by_confidence(detections: list[Detection], conf: float) -> list[Detection]:
    return [d for d in detections if d.confidence >= conf]


def filter_by_classes(
    detections: list[Detection],
    allowed_names: set[str] | None,
) -> list[Detection]:
    if not allowed_names:
        return detections
    return [d for d in detections if d.class_name in allowed_names]


def detections_from_ultralytics(result, conf_threshold: float = 0.0) -> list[Detection]:
    """Convert a single Ultralytics result to Detection objects."""
    out: list[Detection] = []
    if result.boxes is None or len(result.boxes) == 0:
        return out

    boxes = result.boxes
    xyxy = boxes.xyxy.cpu().numpy()
    confs = boxes.conf.cpu().numpy()
    clss = boxes.cls.cpu().numpy().astype(int)
    track_ids = None
    if boxes.id is not None:
        track_ids = boxes.id.cpu().numpy().astype(int)

    for i in range(len(xyxy)):
        conf = float(confs[i])
        if conf < conf_threshold:
            continue
        class_id = int(clss[i])
        tid = int(track_ids[i]) if track_ids is not None else None
        x1, y1, x2, y2 = map(float, xyxy[i])
        out.append(
            Detection(
                bbox=(x1, y1, x2, y2),
                class_id=class_id,
                class_name=class_id_to_name(class_id),
                confidence=conf,
                track_id=tid,
            )
        )
    return out


def count_by_class(detections: list[Detection]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for d in detections:
        counts[d.class_name] = counts.get(d.class_name, 0) + 1
    return counts
