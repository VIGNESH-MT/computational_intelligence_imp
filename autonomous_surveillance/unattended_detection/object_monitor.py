"""Temporal monitor for backpacks, handbags, and suitcases."""

from __future__ import annotations

from dataclasses import dataclass, field

from autonomous_surveillance.config.class_config import UNATTENDED_CLASS_NAMES
from autonomous_surveillance.config.settings import UnattendedSettings
from autonomous_surveillance.detection.postprocessing import Detection
from autonomous_surveillance.tracking.track_manager import TrackManager
from autonomous_surveillance.unattended_detection.event_manager import EventManager, UnattendedAlert
from autonomous_surveillance.unattended_detection.proximity_analyser import analyse_bags
from autonomous_surveillance.unattended_detection.stationary_detector import (
    is_stationary,
    stationary_duration_sec,
)


@dataclass
class BagWatchState:
    track_id: int
    class_name: str
    stationary: bool = False
    person_nearby: bool = False
    unattended_duration_sec: float = 0.0
    last_person_id: int | None = None
    status: str = "monitoring"  # monitoring | watching | alerted


@dataclass
class MonitorResult:
    watches: list[BagWatchState] = field(default_factory=list)
    new_alerts: list[UnattendedAlert] = field(default_factory=list)


class ObjectMonitor:
    def __init__(self, settings: UnattendedSettings | None = None) -> None:
        self.settings = settings or UnattendedSettings()
        self.events = EventManager(cooldown_sec=self.settings.alert_cooldown_sec)
        self.watches: dict[int, BagWatchState] = {}
        self._unattended_since: dict[int, float] = {}

    def update(
        self,
        detections: list[Detection],
        track_manager: TrackManager,
        frame_index: int,
        timestamp_sec: float,
    ) -> MonitorResult:
        bags = [
            d
            for d in detections
            if d.class_name in UNATTENDED_CLASS_NAMES
            and d.track_id is not None
            and d.confidence >= self.settings.min_confidence
        ]
        persons = [
            d
            for d in detections
            if d.class_name == "person" and d.track_id is not None
        ]
        proximity = analyse_bags(bags, persons, self.settings.person_proximity_px)

        result = MonitorResult()
        active_bag_ids: set[int] = set()

        for bag in bags:
            tid = int(bag.track_id)  # type: ignore[arg-type]
            active_bag_ids.add(tid)
            track = track_manager.get(tid)
            if track is None:
                continue

            stationary = is_stationary(
                track,
                displacement_px=self.settings.stationary_displacement_px,
                window_frames=self.settings.stationary_window_frames,
            )
            prox = proximity.get(tid)
            person_nearby = bool(prox and prox.person_nearby)
            last_person = prox.person_track_id if prox else None

            watch = self.watches.get(tid) or BagWatchState(
                track_id=tid, class_name=bag.class_name
            )
            watch.class_name = bag.class_name
            watch.stationary = stationary
            watch.person_nearby = person_nearby
            watch.last_person_id = last_person

            if stationary and not person_nearby:
                if tid not in self._unattended_since:
                    self._unattended_since[tid] = timestamp_sec
                watch.unattended_duration_sec = timestamp_sec - self._unattended_since[tid]
                watch.status = "watching"

                if watch.unattended_duration_sec >= self.settings.stationary_duration_sec:
                    # Heuristic score: longer unattended + higher det conf
                    score = min(
                        1.0,
                        0.5 * bag.confidence
                        + 0.5
                        * min(
                            1.0,
                            watch.unattended_duration_sec
                            / max(self.settings.stationary_duration_sec, 1.0),
                        ),
                    )
                    alert = self.events.maybe_create(
                        track_id=tid,
                        object_class=bag.class_name,
                        stationary_duration_sec=watch.unattended_duration_sec,
                        last_person_id=last_person,
                        timestamp_sec=timestamp_sec,
                        frame_index=frame_index,
                        bbox=bag.bbox,
                        alert_confidence=score,
                    )
                    if alert is not None:
                        result.new_alerts.append(alert)
                        watch.status = "alerted"
                    elif watch.status != "alerted":
                        watch.status = "watching"
            else:
                self._unattended_since.pop(tid, None)
                watch.unattended_duration_sec = 0.0
                watch.status = "monitoring"
                # Optional: use stationary_duration helper for diagnostics
                _ = stationary_duration_sec(
                    track,
                    displacement_px=self.settings.stationary_displacement_px,
                    window_frames=self.settings.stationary_window_frames,
                )

            self.watches[tid] = watch
            result.watches.append(watch)

        # Cleanup vanished bags
        for tid in list(self.watches.keys()):
            if tid not in active_bag_ids:
                self.watches.pop(tid, None)
                self._unattended_since.pop(tid, None)

        return result

    def reset(self) -> None:
        self.watches.clear()
        self._unattended_since.clear()
        self.events.reset()
