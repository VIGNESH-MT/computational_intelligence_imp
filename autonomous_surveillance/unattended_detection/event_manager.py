"""Alert generation for potential unattended-object events."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any


@dataclass
class UnattendedAlert:
    event_id: str
    object_class: str
    track_id: int
    event_status: str
    stationary_duration_sec: float
    last_associated_person: int | None
    event_timestamp_sec: float
    frame_index: int
    alert_confidence: float
    bbox: tuple[float, float, float, float]
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["bbox"] = list(self.bbox)
        return data


class EventManager:
    def __init__(self, cooldown_sec: float = 10.0) -> None:
        self.cooldown_sec = cooldown_sec
        self.alerts: list[UnattendedAlert] = []
        self._active_alert_tracks: dict[int, float] = {}  # track_id -> last alert ts
        self._counter = 0

    def _next_id(self) -> str:
        self._counter += 1
        return f"EVT-{self._counter:03d}"

    def maybe_create(
        self,
        *,
        track_id: int,
        object_class: str,
        stationary_duration_sec: float,
        last_person_id: int | None,
        timestamp_sec: float,
        frame_index: int,
        bbox: tuple[float, float, float, float],
        alert_confidence: float,
    ) -> UnattendedAlert | None:
        last = self._active_alert_tracks.get(track_id)
        if last is not None and (timestamp_sec - last) < self.cooldown_sec:
            return None

        alert = UnattendedAlert(
            event_id=self._next_id(),
            object_class=object_class,
            track_id=track_id,
            event_status="Potentially unattended",
            stationary_duration_sec=round(stationary_duration_sec, 2),
            last_associated_person=last_person_id,
            event_timestamp_sec=round(timestamp_sec, 3),
            frame_index=frame_index,
            alert_confidence=round(alert_confidence, 3),
            bbox=bbox,
        )
        self.alerts.append(alert)
        self._active_alert_tracks[track_id] = timestamp_sec
        return alert

    def clear_track(self, track_id: int) -> None:
        self._active_alert_tracks.pop(track_id, None)

    def reset(self) -> None:
        self.alerts.clear()
        self._active_alert_tracks.clear()
        self._counter = 0

    def as_dicts(self) -> list[dict[str, Any]]:
        return [a.to_dict() for a in self.alerts]
