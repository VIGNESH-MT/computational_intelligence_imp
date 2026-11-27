"""Measure whether a tracked object remains spatially stationary."""

from __future__ import annotations

import math

from autonomous_surveillance.tracking.track_manager import TrackState


def centroid_displacement(history_centroids: list[tuple[float, float]]) -> float:
    if len(history_centroids) < 2:
        return 0.0
    x0, y0 = history_centroids[0]
    x1, y1 = history_centroids[-1]
    return math.hypot(x1 - x0, y1 - y0)


def max_pairwise_displacement(history_centroids: list[tuple[float, float]]) -> float:
    if len(history_centroids) < 2:
        return 0.0
    xs = [c[0] for c in history_centroids]
    ys = [c[1] for c in history_centroids]
    return math.hypot(max(xs) - min(xs), max(ys) - min(ys))


def is_stationary(
    track: TrackState,
    *,
    displacement_px: float,
    window_frames: int,
) -> bool:
    if len(track.history) < max(2, window_frames // 2):
        return False
    recent = list(track.history)[-window_frames:]
    centroids = [p.centroid for p in recent]
    return max_pairwise_displacement(centroids) <= displacement_px


def stationary_duration_sec(
    track: TrackState,
    *,
    displacement_px: float,
    window_frames: int,
) -> float:
    """Estimate how long the object has been continuously stationary (seconds)."""
    if not is_stationary(track, displacement_px=displacement_px, window_frames=window_frames):
        return 0.0
    points = list(track.history)
    if len(points) < 2:
        return 0.0

    # Walk backwards while displacement stays within threshold.
    end = points[-1]
    start_idx = len(points) - 1
    for i in range(len(points) - 2, -1, -1):
        window = [p.centroid for p in points[i : len(points)]]
        if max_pairwise_displacement(window) > displacement_px:
            break
        start_idx = i
    start = points[start_idx]
    return max(0.0, end.timestamp_sec - start.timestamp_sec)
