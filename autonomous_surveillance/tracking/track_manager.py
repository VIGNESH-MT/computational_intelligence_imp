"""Maintain persistent track histories across frames."""

from __future__ import annotations

from dataclasses import dataclass, field
from collections import defaultdict, deque

from autonomous_surveillance.detection.postprocessing import Detection


@dataclass
class TrackPoint:
    frame_index: int
    timestamp_sec: float
    centroid: tuple[float, float]
    bbox: tuple[float, float, float, float]
    class_id: int
    class_name: str
    confidence: float


@dataclass
class TrackState:
    track_id: int
    class_id: int
    class_name: str
    history: deque[TrackPoint] = field(default_factory=deque)
    first_seen_frame: int = 0
    last_seen_frame: int = 0
    active: bool = True

    def update(self, point: TrackPoint, history_length: int) -> None:
        self.history.append(point)
        while len(self.history) > history_length:
            self.history.popleft()
        self.last_seen_frame = point.frame_index
        self.class_id = point.class_id
        self.class_name = point.class_name
        self.active = True

    @property
    def current_centroid(self) -> tuple[float, float] | None:
        if not self.history:
            return None
        return self.history[-1].centroid

    @property
    def current_bbox(self) -> tuple[float, float, float, float] | None:
        if not self.history:
            return None
        return self.history[-1].bbox


class TrackManager:
    def __init__(self, history_length: int = 60) -> None:
        self.history_length = history_length
        self.tracks: dict[int, TrackState] = {}
        self.id_switch_events: list[dict] = []
        self._class_to_ids: dict[str, set[int]] = defaultdict(set)
        self.lost_tracks: set[int] = set()

    def update(
        self,
        detections: list[Detection],
        frame_index: int,
        timestamp_sec: float,
    ) -> list[TrackState]:
        seen: set[int] = set()
        for det in detections:
            if det.track_id is None:
                continue
            tid = int(det.track_id)
            seen.add(tid)
            point = TrackPoint(
                frame_index=frame_index,
                timestamp_sec=timestamp_sec,
                centroid=det.centroid,
                bbox=det.bbox,
                class_id=det.class_id,
                class_name=det.class_name,
                confidence=det.confidence,
            )
            if tid not in self.tracks:
                self.tracks[tid] = TrackState(
                    track_id=tid,
                    class_id=det.class_id,
                    class_name=det.class_name,
                    first_seen_frame=frame_index,
                )
            else:
                prev = self.tracks[tid]
                if prev.class_name != det.class_name:
                    self.id_switch_events.append(
                        {
                            "frame": frame_index,
                            "track_id": tid,
                            "from_class": prev.class_name,
                            "to_class": det.class_name,
                        }
                    )
            self.tracks[tid].update(point, self.history_length)
            self._class_to_ids[det.class_name].add(tid)
            self.lost_tracks.discard(tid)

        for tid, state in self.tracks.items():
            if tid not in seen and state.active:
                state.active = False
                self.lost_tracks.add(tid)

        return [self.tracks[tid] for tid in seen]

    def active_tracks(self) -> list[TrackState]:
        return [t for t in self.tracks.values() if t.active]

    def get(self, track_id: int) -> TrackState | None:
        return self.tracks.get(track_id)

    def trail(self, track_id: int, max_points: int = 30) -> list[tuple[float, float]]:
        state = self.tracks.get(track_id)
        if not state:
            return []
        pts = list(state.history)[-max_points:]
        return [p.centroid for p in pts]

    def reset(self) -> None:
        self.tracks.clear()
        self.id_switch_events.clear()
        self._class_to_ids.clear()
        self.lost_tracks.clear()

    def summary(self) -> dict:
        return {
            "total_tracks": len(self.tracks),
            "active_tracks": len(self.active_tracks()),
            "lost_tracks": len(self.lost_tracks),
            "id_class_changes": len(self.id_switch_events),
        }
