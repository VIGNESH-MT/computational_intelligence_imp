"""End-to-end surveillance pipeline for image / video / webcam."""

from __future__ import annotations

import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator

import cv2
import numpy as np

from autonomous_surveillance.config.class_config import COCO_CLASS_NAMES
from autonomous_surveillance.config.settings import (
    AppSettings,
    VIDEO_RESULTS_DIR,
    ensure_result_dirs,
)
from autonomous_surveillance.detection.class_filter import apply_display_filter
from autonomous_surveillance.detection.detector import ObjectDetector
from autonomous_surveillance.detection.postprocessing import count_by_class
from autonomous_surveillance.evaluation.detection_metrics import aggregate_detection_counts
from autonomous_surveillance.evaluation.performance_metrics import PerformanceTracker
from autonomous_surveillance.evaluation.tracking_metrics import TrackingMetricsAccumulator
from autonomous_surveillance.output.alert_generator import save_alerts_csv, save_alerts_json
from autonomous_surveillance.output.annotation import draw_alert_banner, draw_detections, draw_hud
from autonomous_surveillance.output.report_generator import build_report
from autonomous_surveillance.output.video_writer import AnnotatedVideoWriter
from autonomous_surveillance.tracking.tracker import MultiObjectTracker
from autonomous_surveillance.unattended_detection.object_monitor import ObjectMonitor
from autonomous_surveillance.video.frame_processor import process_frame
from autonomous_surveillance.video.video_loader import ImageSource, VideoSource, open_source


ProgressCallback = Callable[[dict], None]


@dataclass
class PipelineResult:
    mode: str
    annotated_frames: list[np.ndarray] = field(default_factory=list)
    output_video_path: str | None = None
    alerts: list[dict] = field(default_factory=list)
    class_counts: dict[str, int] = field(default_factory=dict)
    performance: dict = field(default_factory=dict)
    tracking: dict = field(default_factory=dict)
    report: dict = field(default_factory=dict)
    last_frame: np.ndarray | None = None


class SurveillancePipeline:
    def __init__(self, settings: AppSettings | None = None) -> None:
        self.settings = settings or AppSettings()
        ensure_result_dirs()
        self.detector = ObjectDetector(self.settings.detection)
        self.tracker = MultiObjectTracker(self.detector, self.settings.tracking)
        self.monitor = ObjectMonitor(self.settings.unattended)
        self.perf = PerformanceTracker()
        self.track_metrics = TrackingMetricsAccumulator()
        self.display_classes: list[str] | None = list(COCO_CLASS_NAMES)
        self._class_count_frames: list[dict[str, int]] = []

    def reset(self) -> None:
        self.tracker.reset()
        self.monitor.reset()
        self.perf.reset()
        self.track_metrics = TrackingMetricsAccumulator()
        self._class_count_frames.clear()

    def process_image(
        self,
        image: np.ndarray | str | Path,
        *,
        return_frame: bool = True,
    ) -> PipelineResult:
        self.reset()
        source = open_source("image", path=image if not isinstance(image, np.ndarray) else None, image_array=image if isinstance(image, np.ndarray) else None)
        assert isinstance(source, ImageSource)
        _, frame = next(source.frames())
        frame = process_frame(frame, self.settings.preprocess)

        t0 = time.perf_counter()
        frame_dets = self.detector.predict(frame)
        e2e = (time.perf_counter() - t0) * 1000.0
        self.perf.mark_frame(frame_dets.inference_ms, e2e)

        display = apply_display_filter(frame_dets.detections, self.display_classes)
        annotated = draw_detections(frame, display)
        annotated = draw_hud(
            annotated,
            fps=self.perf.fps,
            frame_index=0,
            num_objects=len(display),
            num_tracks=0,
            num_alerts=0,
        )
        counts = count_by_class(frame_dets.detections)
        self._class_count_frames.append(counts)
        class_counts = aggregate_detection_counts(self._class_count_frames)
        report = build_report(
            performance=self.perf.summary(),
            tracking={"note": "Tracking not applicable for single image"},
            class_counts=class_counts,
            alerts=[],
            extra={"mode": "image"},
        )
        return PipelineResult(
            mode="image",
            annotated_frames=[annotated] if return_frame else [],
            last_frame=annotated,
            class_counts=class_counts,
            performance=self.perf.summary(),
            tracking={},
            report=report,
        )

    def process_video(
        self,
        path: str | Path,
        *,
        max_frames: int | None = None,
        save_video: bool = True,
        keep_frames: bool = False,
        progress_callback: ProgressCallback | None = None,
    ) -> PipelineResult:
        self.reset()
        source = open_source("video", path=path, max_frames=max_frames)
        assert isinstance(source, VideoSource)
        return self._run_sequence(
            source,
            mode="video",
            save_video=save_video,
            keep_frames=keep_frames,
            progress_callback=progress_callback,
            enable_tracking=True,
            enable_unattended=True,
        )

    def iter_webcam(
        self,
        *,
        webcam_index: int | None = None,
        max_frames: int | None = None,
    ) -> Iterator[tuple[np.ndarray, dict]]:
        """Yield annotated frames and live stats for Streamlit webcam mode."""
        self.reset()
        idx = self.settings.webcam_index if webcam_index is None else webcam_index
        source = open_source("webcam", webcam_index=idx, max_frames=max_frames)
        assert isinstance(source, VideoSource)
        fps = source.meta.fps or 30.0
        frame_start = time.perf_counter()

        try:
            for frame_index, raw in source.frames():
                frame = process_frame(raw, self.settings.preprocess)
                timestamp_sec = frame_index / fps
                # Prefer wall clock for webcam duration accuracy
                timestamp_sec = time.perf_counter() - frame_start

                t0 = time.perf_counter()
                frame_dets, _active = self.tracker.process_frame(frame, frame_index, timestamp_sec)
                monitor_result = self.monitor.update(
                    frame_dets.detections,
                    self.tracker.manager,
                    frame_index,
                    timestamp_sec,
                )
                e2e = (time.perf_counter() - t0) * 1000.0
                self.perf.mark_frame(frame_dets.inference_ms, e2e)

                self.track_metrics.update_frame(
                    num_detections=len(frame_dets.detections),
                    track_ids=[d.track_id for d in frame_dets.detections],
                )
                self._class_count_frames.append(count_by_class(frame_dets.detections))

                display = apply_display_filter(frame_dets.detections, self.display_classes)
                trails = {
                    d.track_id: self.tracker.manager.trail(d.track_id)
                    for d in display
                    if d.track_id is not None
                }
                annotated = draw_detections(
                    frame,
                    display,
                    watches=monitor_result.watches,
                    trails=trails,
                )
                annotated = draw_hud(
                    annotated,
                    fps=self.perf.fps,
                    frame_index=frame_index,
                    num_objects=len(display),
                    num_tracks=len(self.tracker.manager.active_tracks()),
                    num_alerts=len(self.monitor.events.alerts),
                )
                if monitor_result.new_alerts:
                    latest = monitor_result.new_alerts[-1]
                    annotated = draw_alert_banner(
                        annotated,
                        f"{latest.event_id}: potential unattended {latest.object_class} (ID {latest.track_id})",
                    )

                stats = {
                    "frame_index": frame_index,
                    "fps": self.perf.fps,
                    "performance": self.perf.summary(),
                    "tracking": self.tracker.manager.summary(),
                    "alerts": self.monitor.events.as_dicts(),
                    "watches": [
                        {
                            "track_id": w.track_id,
                            "class_name": w.class_name,
                            "status": w.status,
                            "unattended_duration_sec": w.unattended_duration_sec,
                            "person_nearby": w.person_nearby,
                        }
                        for w in monitor_result.watches
                    ],
                    "class_counts": aggregate_detection_counts(self._class_count_frames),
                }
                yield annotated, stats
        finally:
            source.release()

    def finalize_webcam_run(self) -> PipelineResult:
        alerts = self.monitor.events.as_dicts()
        save_alerts_json(alerts)
        save_alerts_csv(alerts)
        class_counts = aggregate_detection_counts(self._class_count_frames)
        report = build_report(
            performance=self.perf.summary(),
            tracking={**self.tracker.manager.summary(), **self.track_metrics.summary()},
            class_counts=class_counts,
            alerts=alerts,
            extra={"mode": "webcam"},
        )
        return PipelineResult(
            mode="webcam",
            alerts=alerts,
            class_counts=class_counts,
            performance=self.perf.summary(),
            tracking=self.track_metrics.summary(),
            report=report,
        )

    def _run_sequence(
        self,
        source: VideoSource,
        *,
        mode: str,
        save_video: bool,
        keep_frames: bool,
        progress_callback: ProgressCallback | None,
        enable_tracking: bool,
        enable_unattended: bool,
    ) -> PipelineResult:
        fps = source.meta.fps or 30.0
        writer: AnnotatedVideoWriter | None = None
        out_path: Path | None = None
        annotated_frames: list[np.ndarray] = []
        last_frame: np.ndarray | None = None
        total = source.meta.frame_count or 0

        try:
            for frame_index, raw in source.frames():
                frame = process_frame(raw, self.settings.preprocess)
                timestamp_sec = frame_index / fps

                t0 = time.perf_counter()
                if enable_tracking:
                    frame_dets, _ = self.tracker.process_frame(frame, frame_index, timestamp_sec)
                else:
                    frame_dets = self.detector.predict(frame)
                    frame_dets.frame_index = frame_index

                monitor_result = None
                if enable_unattended and enable_tracking:
                    monitor_result = self.monitor.update(
                        frame_dets.detections,
                        self.tracker.manager,
                        frame_index,
                        timestamp_sec,
                    )
                e2e = (time.perf_counter() - t0) * 1000.0
                self.perf.mark_frame(frame_dets.inference_ms, e2e)

                if enable_tracking:
                    self.track_metrics.update_frame(
                        num_detections=len(frame_dets.detections),
                        track_ids=[d.track_id for d in frame_dets.detections],
                        newly_lost=0,
                    )

                self._class_count_frames.append(count_by_class(frame_dets.detections))
                display = apply_display_filter(frame_dets.detections, self.display_classes)
                trails = None
                if enable_tracking:
                    trails = {
                        d.track_id: self.tracker.manager.trail(d.track_id)
                        for d in display
                        if d.track_id is not None
                    }
                watches = monitor_result.watches if monitor_result else []
                annotated = draw_detections(frame, display, watches=watches, trails=trails)
                annotated = draw_hud(
                    annotated,
                    fps=self.perf.fps,
                    frame_index=frame_index,
                    num_objects=len(display),
                    num_tracks=len(self.tracker.manager.active_tracks()) if enable_tracking else 0,
                    num_alerts=len(self.monitor.events.alerts),
                )
                if monitor_result and monitor_result.new_alerts:
                    latest = monitor_result.new_alerts[-1]
                    annotated = draw_alert_banner(
                        annotated,
                        f"{latest.event_id}: potential unattended {latest.object_class} (ID {latest.track_id})",
                    )

                if save_video:
                    if writer is None:
                        h, w = annotated.shape[:2]
                        out_path = VIDEO_RESULTS_DIR / f"annotated_{mode}_{int(time.time())}.mp4"
                        writer = AnnotatedVideoWriter(out_path, fps=fps, frame_size=(w, h))
                    writer.write(annotated)

                if keep_frames:
                    annotated_frames.append(annotated)
                last_frame = annotated

                if progress_callback is not None:
                    progress_callback(
                        {
                            "frame_index": frame_index,
                            "total": total,
                            "fps": self.perf.fps,
                            "alerts": len(self.monitor.events.alerts),
                        }
                    )
        finally:
            source.release()
            if writer is not None:
                writer.release()

        alerts = self.monitor.events.as_dicts()
        save_alerts_json(alerts)
        save_alerts_csv(alerts)
        class_counts = aggregate_detection_counts(self._class_count_frames)
        tracking_summary = {
            **self.tracker.manager.summary(),
            **self.track_metrics.summary(),
        }
        report = build_report(
            performance=self.perf.summary(),
            tracking=tracking_summary,
            class_counts=class_counts,
            alerts=alerts,
            extra={"mode": mode, "output_video": str(out_path) if out_path else None},
        )
        return PipelineResult(
            mode=mode,
            annotated_frames=annotated_frames,
            output_video_path=str(out_path) if out_path else None,
            alerts=alerts,
            class_counts=class_counts,
            performance=self.perf.summary(),
            tracking=tracking_summary,
            report=report,
            last_frame=last_frame,
        )


def save_upload_to_temp(file_bytes: bytes, suffix: str) -> Path:
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(file_bytes)
    tmp.flush()
    tmp.close()
    return Path(tmp.name)


def bgr_to_rgb(frame: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
