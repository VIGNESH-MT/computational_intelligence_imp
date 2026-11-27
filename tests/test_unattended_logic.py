"""Unit tests for stationary / proximity / event logic (no GPU required)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from autonomous_surveillance.config.settings import UnattendedSettings
from autonomous_surveillance.detection.postprocessing import Detection
from autonomous_surveillance.tracking.track_manager import TrackManager
from autonomous_surveillance.unattended_detection.object_monitor import ObjectMonitor


def _bag(tid: int, x: float, y: float, conf: float = 0.9) -> Detection:
    return Detection(
        bbox=(x - 20, y - 20, x + 20, y + 20),
        class_id=24,
        class_name="backpack",
        confidence=conf,
        track_id=tid,
    )


def _person(tid: int, x: float, y: float) -> Detection:
    return Detection(
        bbox=(x - 30, y - 60, x + 30, y + 60),
        class_id=0,
        class_name="person",
        confidence=0.9,
        track_id=tid,
    )


def test_alert_when_person_leaves_stationary_bag() -> None:
    settings = UnattendedSettings(
        stationary_duration_sec=1.0,
        person_proximity_px=80.0,
        stationary_displacement_px=20.0,
        stationary_window_frames=5,
        alert_cooldown_sec=0.0,
    )
    monitor = ObjectMonitor(settings)
    tracks = TrackManager(history_length=100)

    # Frames 0-9: bag + nearby person
    for i in range(10):
        dets = [_bag(2, 200, 200), _person(1, 220, 180)]
        tracks.update(dets, i, i * 0.2)
        monitor.update(dets, tracks, i, i * 0.2)

    assert len(monitor.events.alerts) == 0

    # Frames 10-25: bag alone and stationary
    for i in range(10, 26):
        dets = [_bag(2, 200, 200)]
        tracks.update(dets, i, i * 0.2)
        result = monitor.update(dets, tracks, i, i * 0.2)

    assert len(monitor.events.alerts) >= 1
    alert = monitor.events.alerts[0]
    assert alert.object_class == "backpack"
    assert alert.track_id == 2
    assert "unattended" in alert.event_status.lower()
    print("test_alert_when_person_leaves_stationary_bag PASS", alert.event_id)


def test_no_alert_when_owner_nearby() -> None:
    settings = UnattendedSettings(
        stationary_duration_sec=1.0,
        person_proximity_px=100.0,
        stationary_displacement_px=20.0,
        stationary_window_frames=5,
    )
    monitor = ObjectMonitor(settings)
    tracks = TrackManager(history_length=100)
    for i in range(40):
        dets = [_bag(2, 200, 200), _person(1, 210, 190)]
        tracks.update(dets, i, i * 0.2)
        monitor.update(dets, tracks, i, i * 0.2)
    assert len(monitor.events.alerts) == 0
    print("test_no_alert_when_owner_nearby PASS")


if __name__ == "__main__":
    test_alert_when_person_leaves_stationary_bag()
    test_no_alert_when_owner_nearby()
    print("ALL_UNATTENDED_TESTS_PASS")
