"""CLI batch runner for video surveillance analysis."""

from __future__ import annotations

import argparse
from pathlib import Path

from autonomous_surveillance.config.settings import AppSettings, DetectionSettings, UnattendedSettings
from autonomous_surveillance.pipeline import SurveillancePipeline


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Autonomous multi-class surveillance pipeline")
    p.add_argument("--mode", choices=["image", "video", "webcam"], required=True)
    p.add_argument("--source", type=str, help="Image/video path (not required for webcam)")
    p.add_argument("--model", type=str, default="yolov8n.pt")
    p.add_argument("--conf", type=float, default=0.40)
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--enhance", action="store_true")
    p.add_argument("--stationary-sec", type=float, default=30.0)
    p.add_argument("--proximity-px", type=float, default=150.0)
    p.add_argument("--webcam-index", type=int, default=0)
    return p


def main() -> None:
    args = build_parser().parse_args()
    settings = AppSettings(
        detection=DetectionSettings(model_name=args.model, confidence=args.conf),
        unattended=UnattendedSettings(
            stationary_duration_sec=args.stationary_sec,
            person_proximity_px=args.proximity_px,
        ),
        webcam_index=args.webcam_index,
    )
    settings.preprocess.enable_enhancement = bool(args.enhance)
    pipeline = SurveillancePipeline(settings)

    if args.mode == "image":
        if not args.source:
            raise SystemExit("--source is required for image mode")
        result = pipeline.process_image(args.source)
        print("Mode: image")
        print("Performance:", result.performance)
        print("Class counts:", result.class_counts)
        return

    if args.mode == "video":
        if not args.source:
            raise SystemExit("--source is required for video mode")
        path = Path(args.source)
        if not path.exists():
            raise SystemExit(f"File not found: {path}")

        def _progress(info: dict) -> None:
            total = info.get("total") or "?"
            print(
                f"\rFrame {info['frame_index']}/{total} | FPS {info['fps']:.1f} | Alerts {info['alerts']}",
                end="",
                flush=True,
            )

        result = pipeline.process_video(
            path,
            max_frames=args.max_frames,
            progress_callback=_progress,
        )
        print()
        print("Output video:", result.output_video_path)
        print("Alerts:", len(result.alerts))
        print("Performance:", result.performance)
        return

    # webcam: process limited frames then exit
    count = 0
    for _frame, stats in pipeline.iter_webcam(max_frames=args.max_frames or 100):
        count += 1
        if count % 10 == 0:
            print(f"Webcam frame {stats['frame_index']} | FPS {stats['fps']:.1f}")
    result = pipeline.finalize_webcam_run()
    print("Alerts:", len(result.alerts))
    print("Performance:", result.performance)


if __name__ == "__main__":
    main()
