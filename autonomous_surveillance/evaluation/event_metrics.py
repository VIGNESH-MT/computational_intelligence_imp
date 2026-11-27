"""Unattended-object event evaluation metrics."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class AnnotatedEvent:
    event_id: str
    track_hint: int | None
    object_class: str
    onset_sec: float
    end_sec: float | None = None


@dataclass
class PredictedEvent:
    event_id: str
    track_id: int
    object_class: str
    alert_sec: float


def match_events(
    predictions: list[PredictedEvent],
    annotations: list[AnnotatedEvent],
    *,
    max_delay_sec: float = 60.0,
) -> tuple[list[tuple[PredictedEvent, AnnotatedEvent, float]], list[PredictedEvent], list[AnnotatedEvent]]:
    """Match predicted alerts to annotated events by class and temporal proximity."""
    matched: list[tuple[PredictedEvent, AnnotatedEvent, float]] = []
    used_ann: set[int] = set()
    used_pred: set[int] = set()

    for i, pred in enumerate(predictions):
        best_j = -1
        best_delay = float("inf")
        for j, ann in enumerate(annotations):
            if j in used_ann:
                continue
            if pred.object_class != ann.object_class:
                continue
            delay = pred.alert_sec - ann.onset_sec
            if delay < -1.0:
                continue
            if delay > max_delay_sec:
                continue
            if ann.end_sec is not None and pred.alert_sec > ann.end_sec + max_delay_sec:
                continue
            if delay < best_delay:
                best_delay = delay
                best_j = j
        if best_j >= 0:
            matched.append((pred, annotations[best_j], best_delay))
            used_ann.add(best_j)
            used_pred.add(i)

    unmatched_pred = [p for i, p in enumerate(predictions) if i not in used_pred]
    unmatched_ann = [a for j, a in enumerate(annotations) if j not in used_ann]
    return matched, unmatched_pred, unmatched_ann


def event_precision_recall_f1(
    predictions: list[PredictedEvent],
    annotations: list[AnnotatedEvent],
    *,
    max_delay_sec: float = 60.0,
) -> dict:
    matched, unmatched_pred, unmatched_ann = match_events(
        predictions, annotations, max_delay_sec=max_delay_sec
    )
    tp = len(matched)
    fp = len(unmatched_pred)
    fn = len(unmatched_ann)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    delays = [d for _, _, d in matched]
    avg_delay = sum(delays) / len(delays) if delays else None
    return {
        "event_precision": round(precision, 4),
        "event_recall": round(recall, 4),
        "event_f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "mean_detection_delay_sec": round(avg_delay, 3) if avg_delay is not None else None,
    }


def false_alarms_per_hour(false_positives: int, duration_sec: float) -> float:
    if duration_sec <= 0:
        return 0.0
    return false_positives / (duration_sec / 3600.0)


def duration_error(predicted_duration: float, annotated_duration: float) -> float:
    return predicted_duration - annotated_duration
