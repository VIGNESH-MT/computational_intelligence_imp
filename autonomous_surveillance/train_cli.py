"""CLI for custom YOLO fine-tuning (additional module)."""

from __future__ import annotations

import argparse
import json

from autonomous_surveillance.training.dataset_prep import (
    CUSTOM_DETECT_ROOT,
    count_dataset_samples,
    ensure_yolo_dataset_layout,
    suggested_surveillance_classes,
    write_data_yaml,
)
from autonomous_surveillance.training.trainer import TrainSettings, train_yolo


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Fine-tune YOLO on a custom surveillance dataset")
    p.add_argument("--init-dataset", action="store_true", help="Create dataset folders + data.yaml")
    p.add_argument(
        "--classes",
        type=str,
        default=",".join(suggested_surveillance_classes()),
        help="Comma-separated class names for data.yaml when using --init-dataset",
    )
    p.add_argument("--data", type=str, default="", help="Path to data.yaml")
    p.add_argument("--model", type=str, default="yolov8n.pt", help="Base pretrained checkpoint")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", type=str, default="", help="cuda:0 / cpu / empty=auto")
    p.add_argument("--name", type=str, default="custom_surveillance")
    p.add_argument("--freeze", type=int, default=None, help="Optional layers to freeze")
    return p


def main() -> None:
    args = build_parser().parse_args()

    if args.init_dataset:
        root = ensure_yolo_dataset_layout(CUSTOM_DETECT_ROOT)
        names = [c.strip() for c in args.classes.split(",") if c.strip()]
        yaml_path = write_data_yaml(root=root, class_names=names)
        counts = count_dataset_samples(root)
        print(f"Dataset scaffold: {root}")
        print(f"Wrote: {yaml_path}")
        print(f"Classes ({len(names)}): {names}")
        print(f"Current images: {counts}")
        print("Add YOLO-format images/labels under images/{train,val} and labels/{train,val}")
        return

    settings = TrainSettings(
        base_model=args.model,
        data_yaml=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        run_name=args.name,
        freeze=args.freeze,
    )

    def _progress(info: dict) -> None:
        stage = info.get("stage")
        if stage == "validate":
            print(info.get("message"))
        elif stage == "train_start":
            print("Starting training...")
        elif stage == "done":
            print("Training finished.")

    result = train_yolo(settings, progress_callback=_progress)
    print(json.dumps({
        "success": result.success,
        "message": result.message,
        "best_weights": result.best_weights,
        "exported_model": result.exported_model,
        "run_dir": result.run_dir,
        "metrics": result.metrics,
    }, indent=2))
    if not result.success:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
