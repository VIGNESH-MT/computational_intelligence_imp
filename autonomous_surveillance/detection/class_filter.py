"""Helpers for selecting which COCO classes to display or evaluate."""

from __future__ import annotations

from autonomous_surveillance.config.class_config import COCO_CLASS_NAMES, UNATTENDED_CLASS_NAMES
from autonomous_surveillance.detection.postprocessing import Detection, filter_by_classes


def all_class_names() -> list[str]:
    return list(COCO_CLASS_NAMES)


def resolve_display_classes(selected: list[str] | None) -> set[str] | None:
    """None means show all classes."""
    if selected is None:
        return None
    if len(selected) == 0:
        return set()
    if set(selected) >= set(COCO_CLASS_NAMES):
        return None
    return set(selected)


def apply_display_filter(
    detections: list[Detection],
    selected: list[str] | None,
) -> list[Detection]:
    allowed = resolve_display_classes(selected)
    return filter_by_classes(detections, allowed)


def bag_and_person_focus() -> list[str]:
    return ["person", *sorted(UNATTENDED_CLASS_NAMES)]
