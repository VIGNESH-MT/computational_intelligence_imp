"""Spatial proximity between bags and people (pixel-space approximation)."""

from __future__ import annotations

import math
from dataclasses import dataclass

from autonomous_surveillance.detection.postprocessing import Detection


@dataclass
class ProximityResult:
    bag_track_id: int
    person_track_id: int | None
    distance_px: float | None
    person_nearby: bool


def euclidean(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def nearest_person(
    bag: Detection,
    persons: list[Detection],
    proximity_px: float,
) -> ProximityResult:
    if bag.track_id is None:
        return ProximityResult(
            bag_track_id=-1,
            person_track_id=None,
            distance_px=None,
            person_nearby=False,
        )

    best_id: int | None = None
    best_dist: float | None = None
    bag_c = bag.centroid
    for person in persons:
        if person.track_id is None:
            continue
        dist = euclidean(bag_c, person.centroid)
        if best_dist is None or dist < best_dist:
            best_dist = dist
            best_id = person.track_id

    nearby = best_dist is not None and best_dist <= proximity_px
    return ProximityResult(
        bag_track_id=int(bag.track_id),
        person_track_id=best_id if nearby else best_id,
        distance_px=best_dist,
        person_nearby=nearby,
    )


def analyse_bags(
    bags: list[Detection],
    persons: list[Detection],
    proximity_px: float,
) -> dict[int, ProximityResult]:
    results: dict[int, ProximityResult] = {}
    for bag in bags:
        if bag.track_id is None:
            continue
        results[int(bag.track_id)] = nearest_person(bag, persons, proximity_px)
    return results
