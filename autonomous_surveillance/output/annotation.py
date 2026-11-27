"""Draw detections, tracks, and unattended-object overlays."""

from __future__ import annotations

from typing import Iterable

import cv2
import numpy as np

from autonomous_surveillance.detection.postprocessing import Detection
from autonomous_surveillance.unattended_detection.object_monitor import BagWatchState


# BGR colours
COLOR_DEFAULT = (80, 200, 80)
COLOR_PERSON = (255, 180, 50)
COLOR_BAG = (50, 180, 255)
COLOR_WATCH = (0, 165, 255)
COLOR_ALERT = (0, 0, 255)
COLOR_TRAIL = (200, 200, 50)


def _color_for(det: Detection, watch_map: dict[int, BagWatchState]) -> tuple[int, int, int]:
    if det.track_id is not None and det.track_id in watch_map:
        status = watch_map[det.track_id].status
        if status == "alerted":
            return COLOR_ALERT
        if status == "watching":
            return COLOR_WATCH
        return COLOR_BAG
    if det.class_name == "person":
        return COLOR_PERSON
    if det.class_name in {"backpack", "handbag", "suitcase"}:
        return COLOR_BAG
    return COLOR_DEFAULT


def draw_detections(
    frame: np.ndarray,
    detections: list[Detection],
    *,
    watches: Iterable[BagWatchState] | None = None,
    trails: dict[int, list[tuple[float, float]]] | None = None,
    show_confidence: bool = True,
) -> np.ndarray:
    out = frame.copy()
    watch_map = {w.track_id: w for w in (watches or [])}

    if trails:
        for tid, pts in trails.items():
            for i in range(1, len(pts)):
                p1 = (int(pts[i - 1][0]), int(pts[i - 1][1]))
                p2 = (int(pts[i][0]), int(pts[i][1]))
                cv2.line(out, p1, p2, COLOR_TRAIL, 2)

    for det in detections:
        x1, y1, x2, y2 = map(int, det.bbox)
        color = _color_for(det, watch_map)
        thickness = 3 if (det.track_id in watch_map and watch_map[det.track_id].status != "monitoring") else 2
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)

        label_parts = [det.class_name]
        if det.track_id is not None:
            label_parts.append(f"ID {det.track_id}")
        if show_confidence:
            label_parts.append(f"{det.confidence:.2f}")
        if det.track_id in watch_map:
            w = watch_map[det.track_id]
            if w.status in {"watching", "alerted"}:
                label_parts.append(f"{w.unattended_duration_sec:.0f}s")
        label = " | ".join(label_parts)

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, y1), color, -1)
        cv2.putText(
            out,
            label,
            (x1 + 2, y1 - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )
    return out


def draw_hud(
    frame: np.ndarray,
    *,
    fps: float,
    frame_index: int,
    num_objects: int,
    num_tracks: int,
    num_alerts: int,
) -> np.ndarray:
    out = frame.copy()
    lines = [
        f"FPS: {fps:.1f}",
        f"Frame: {frame_index}",
        f"Objects: {num_objects}",
        f"Tracks: {num_tracks}",
        f"Alerts: {num_alerts}",
    ]
    y = 24
    for line in lines:
        cv2.putText(out, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 3, cv2.LINE_AA)
        cv2.putText(out, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 1, cv2.LINE_AA)
        y += 22
    return out


def draw_alert_banner(frame: np.ndarray, message: str) -> np.ndarray:
    out = frame.copy()
    h, w = out.shape[:2]
    cv2.rectangle(out, (0, h - 40), (w, h), (0, 0, 180), -1)
    cv2.putText(
        out,
        message,
        (12, h - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return out
