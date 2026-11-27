"""Fine-tune / train YOLO models on a custom dataset (additional project module)."""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from ultralytics import YOLO

from autonomous_surveillance.config.settings import MODELS_DIR, PROJECT_ROOT, ensure_result_dirs
from autonomous_surveillance.training.dataset_prep import resolve_data_yaml, validate_dataset

ProgressCallback = Callable[[dict[str, Any]], None]


@dataclass
class TrainSettings:
    """Experimental fine-tuning defaults — adjust for your hardware/dataset size."""

    base_model: str = "yolov8n.pt"
    data_yaml: str = ""
    epochs: int = 50
    imgsz: int = 640
    batch: int = 8
    device: str = ""  # "" = auto
    workers: int = 2
    patience: int = 20
    project: str = "runs/detect"
    run_name: str = "custom_surveillance"
    pretrained: bool = True
    freeze: int | None = None  # optional backbone freeze layers
    export_to_models: bool = True
    notes: str = ""


@dataclass
class TrainResult:
    success: bool
    best_weights: str | None = None
    last_weights: str | None = None
    exported_model: str | None = None
    run_dir: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    message: str = ""


def _resolve_base_model(name: str) -> str:
    local = MODELS_DIR / name
    if local.exists():
        return str(local)
    custom = MODELS_DIR / "custom" / name
    if custom.exists():
        return str(custom)
    return name


def train_yolo(
    settings: TrainSettings,
    *,
    progress_callback: ProgressCallback | None = None,
) -> TrainResult:
    """Train / fine-tune YOLO and optionally copy best.pt into models/custom/."""
    ensure_result_dirs()
    (MODELS_DIR / "custom").mkdir(parents=True, exist_ok=True)

    data_yaml = resolve_data_yaml(settings.data_yaml or None)
    issues = validate_dataset(data_yaml)
    if issues:
        return TrainResult(success=False, message="; ".join(issues))

    if progress_callback:
        progress_callback({"stage": "validate", "message": f"Dataset OK: {data_yaml}"})

    model = YOLO(_resolve_base_model(settings.base_model))
    train_kwargs: dict[str, Any] = {
        "data": str(data_yaml),
        "epochs": int(settings.epochs),
        "imgsz": int(settings.imgsz),
        "batch": int(settings.batch),
        "workers": int(settings.workers),
        "patience": int(settings.patience),
        "project": str(PROJECT_ROOT / settings.project),
        "name": settings.run_name,
        "exist_ok": True,
        "pretrained": bool(settings.pretrained),
        "verbose": True,
    }
    if settings.device:
        train_kwargs["device"] = settings.device
    if settings.freeze is not None:
        train_kwargs["freeze"] = settings.freeze

    if progress_callback:
        progress_callback({"stage": "train_start", "settings": asdict(settings)})

    try:
        results = model.train(**train_kwargs)
    except Exception as exc:  # noqa: BLE001
        return TrainResult(success=False, message=f"Training failed: {exc}")

    run_dir = Path(getattr(model.trainer, "save_dir", PROJECT_ROOT / settings.project / settings.run_name))
    best = run_dir / "weights" / "best.pt"
    last = run_dir / "weights" / "last.pt"

    exported: Path | None = None
    if settings.export_to_models and best.exists():
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        exported = MODELS_DIR / "custom" / f"{settings.run_name}_{stamp}_best.pt"
        shutil.copy2(best, exported)
        # Also keep a stable "latest" pointer
        latest = MODELS_DIR / "custom" / f"{settings.run_name}_latest.pt"
        shutil.copy2(best, latest)

    metrics: dict[str, Any] = {}
    try:
        # Ultralytics stores useful scalars on trainer
        if hasattr(model, "trainer") and getattr(model.trainer, "metrics", None):
            raw = model.trainer.metrics
            metrics = {str(k): float(v) for k, v in dict(raw).items() if _is_number(v)}
    except Exception:  # noqa: BLE001
        metrics = {}

    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "settings": asdict(settings),
        "data_yaml": str(data_yaml),
        "run_dir": str(run_dir),
        "best_weights": str(best) if best.exists() else None,
        "exported_model": str(exported) if exported else None,
        "metrics": metrics,
        "results_type": type(results).__name__,
    }
    summary_path = MODELS_DIR / "custom" / f"{settings.run_name}_last_train.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if progress_callback:
        progress_callback({"stage": "done", "summary": summary})

    return TrainResult(
        success=True,
        best_weights=str(best) if best.exists() else None,
        last_weights=str(last) if last.exists() else None,
        exported_model=str(exported) if exported else None,
        run_dir=str(run_dir),
        metrics=metrics,
        message="Training completed",
    )


def list_custom_models() -> list[Path]:
    custom_dir = MODELS_DIR / "custom"
    if not custom_dir.exists():
        return []
    return sorted(custom_dir.glob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)


def list_available_models() -> list[str]:
    """Builtin pretrained names + any local / custom weights."""
    out: list[str] = ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt"]
    seen = set(out)

    if MODELS_DIR.exists():
        for pt in sorted(MODELS_DIR.glob("*.pt")):
            if pt.name not in seen:
                out.append(pt.name)
                seen.add(pt.name)

    custom_dir = MODELS_DIR / "custom"
    if custom_dir.exists():
        for pt in sorted(custom_dir.glob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True):
            label = f"custom/{pt.name}"
            if label not in seen:
                out.append(label)
                seen.add(label)
    return out


def _is_number(v: Any) -> bool:
    try:
        float(v)
        return True
    except Exception:  # noqa: BLE001
        return False
