"""Object detection metrics (precision, recall, F1, IoU helpers)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np


def box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    iw = max(0.0, inter_x2 - inter_x1)
    ih = max(0.0, inter_y2 - inter_y1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


@dataclass
class PredBox:
    bbox: tuple[float, float, float, float]
    class_name: str
    confidence: float


@dataclass
class GTBox:
    bbox: tuple[float, float, float, float]
    class_name: str


def match_detections(
    preds: list[PredBox],
    gts: list[GTBox],
    iou_threshold: float = 0.5,
) -> tuple[int, int, int]:
    """Greedy matching. Returns TP, FP, FN."""
    matched_gt: set[int] = set()
    tp = 0
    ordered = sorted(preds, key=lambda p: p.confidence, reverse=True)
    for pred in ordered:
        best_iou = 0.0
        best_j = -1
        for j, gt in enumerate(gts):
            if j in matched_gt:
                continue
            if pred.class_name != gt.class_name:
                continue
            iou = box_iou(pred.bbox, gt.bbox)
            if iou > best_iou:
                best_iou = iou
                best_j = j
        if best_j >= 0 and best_iou >= iou_threshold:
            tp += 1
            matched_gt.add(best_j)
        else:
            # counted as FP below
            pass
    fp = len(preds) - tp
    fn = len(gts) - len(matched_gt)
    return tp, fp, fn


def precision_recall_f1(tp: int, fp: int, fn: int) -> dict[str, float]:
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def per_class_metrics(
    preds: list[PredBox],
    gts: list[GTBox],
    iou_threshold: float = 0.5,
) -> dict[str, dict[str, float]]:
    classes = sorted({p.class_name for p in preds} | {g.class_name for g in gts})
    out: dict[str, dict[str, float]] = {}
    for cls in classes:
        p = [x for x in preds if x.class_name == cls]
        g = [x for x in gts if x.class_name == cls]
        tp, fp, fn = match_detections(p, g, iou_threshold)
        out[cls] = precision_recall_f1(tp, fp, fn)
    return out


def aggregate_detection_counts(class_counts_per_frame: list[dict[str, int]]) -> dict[str, int]:
    totals: dict[str, int] = defaultdict(int)
    for frame in class_counts_per_frame:
        for k, v in frame.items():
            totals[k] += v
    return dict(totals)
