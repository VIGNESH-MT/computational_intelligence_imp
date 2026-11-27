"""Tracking quality helpers (ID switches, MOTA/IDF1 approximations)."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TrackingMetricsAccumulator:
    """Lightweight tracking stats from online operation (no GT required).

    When MOT-style ground truth is available, call `score_with_gt`.
    """

    frames: int = 0
    total_detections: int = 0
    frames_with_ids: int = 0
    missing_id_detections: int = 0
    id_class_changes: int = 0
    unique_track_ids: set[int] = field(default_factory=set)
    lost_track_events: int = 0

    def update_frame(
        self,
        *,
        num_detections: int,
        track_ids: list[int | None],
        id_class_changes: int = 0,
        newly_lost: int = 0,
    ) -> None:
        self.frames += 1
        self.total_detections += num_detections
        ids = [t for t in track_ids if t is not None]
        if ids:
            self.frames_with_ids += 1
            self.unique_track_ids.update(int(t) for t in ids)
        self.missing_id_detections += sum(1 for t in track_ids if t is None)
        self.id_class_changes += id_class_changes
        self.lost_track_events += newly_lost

    def summary(self) -> dict:
        return {
            "frames": self.frames,
            "total_detections": self.total_detections,
            "unique_track_ids": len(self.unique_track_ids),
            "frames_with_ids": self.frames_with_ids,
            "missing_id_detections": self.missing_id_detections,
            "id_class_changes": self.id_class_changes,
            "lost_track_events": self.lost_track_events,
            "id_coverage": round(
                (self.total_detections - self.missing_id_detections)
                / self.total_detections
                if self.total_detections
                else 0.0,
                4,
            ),
        }


def compute_mota(
    *,
    false_positives: int,
    false_negatives: int,
    id_switches: int,
    num_gt: int,
) -> float:
    """MOTA = 1 - (FN + FP + IDSW) / GT."""
    if num_gt <= 0:
        return 0.0
    return 1.0 - (false_negatives + false_positives + id_switches) / float(num_gt)


def compute_idf1(
    *,
    idtp: int,
    idfp: int,
    idfn: int,
) -> float:
    denom = 2 * idtp + idfp + idfn
    return (2 * idtp / denom) if denom else 0.0


def score_with_gt(
    *,
    false_positives: int,
    false_negatives: int,
    id_switches: int,
    num_gt: int,
    idtp: int = 0,
    idfp: int = 0,
    idfn: int = 0,
) -> dict:
    return {
        "MOTA": round(
            compute_mota(
                false_positives=false_positives,
                false_negatives=false_negatives,
                id_switches=id_switches,
                num_gt=num_gt,
            ),
            4,
        ),
        "IDF1": round(compute_idf1(idtp=idtp, idfp=idfp, idfn=idfn), 4),
        "ID_switches": id_switches,
        "FP": false_positives,
        "FN": false_negatives,
        "GT": num_gt,
    }
