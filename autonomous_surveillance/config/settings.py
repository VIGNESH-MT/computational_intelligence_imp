"""Default runtime settings for the surveillance pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
DATASET_DIR = PROJECT_ROOT / "dataset"

VIDEO_RESULTS_DIR = RESULTS_DIR / "videos"
ALERT_RESULTS_DIR = RESULTS_DIR / "alerts"
METRICS_RESULTS_DIR = RESULTS_DIR / "metrics"
GRAPH_RESULTS_DIR = RESULTS_DIR / "graphs"


@dataclass
class DetectionSettings:
    model_name: str = "yolov8n.pt"
    confidence: float = 0.40
    iou: float = 0.45
    device: str = ""  # auto: "" lets Ultralytics pick CUDA/CPU
    imgsz: int = 640


@dataclass
class TrackingSettings:
    tracker_config: str = "bytetrack.yaml"
    persist: bool = True
    history_length: int = 60


@dataclass
class UnattendedSettings:
    """Experimental defaults — not universal security thresholds.

    Proximity uses pixel distance (approximation). Real-world metres
    require camera calibration.
    """

    stationary_duration_sec: float = 30.0
    person_proximity_px: float = 150.0
    stationary_displacement_px: float = 25.0
    stationary_window_frames: int = 15
    min_confidence: float = 0.40
    alert_cooldown_sec: float = 10.0


@dataclass
class PreprocessSettings:
    enable_enhancement: bool = False
    use_clahe: bool = True
    gamma: float = 1.0
    max_width: int = 1280


@dataclass
class AppSettings:
    detection: DetectionSettings = field(default_factory=DetectionSettings)
    tracking: TrackingSettings = field(default_factory=TrackingSettings)
    unattended: UnattendedSettings = field(default_factory=UnattendedSettings)
    preprocess: PreprocessSettings = field(default_factory=PreprocessSettings)
    webcam_index: int = 0
    show_all_classes: bool = True


def ensure_result_dirs() -> None:
    for path in (
        VIDEO_RESULTS_DIR,
        ALERT_RESULTS_DIR,
        METRICS_RESULTS_DIR,
        GRAPH_RESULTS_DIR,
        MODELS_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)


def model_path(model_name: str) -> str:
    """Resolve pretrained, local, or custom fine-tuned weights.

    Accepts:
    - yolov8n.pt (Ultralytics download / models/)
    - custom/my_run_best.pt
    - absolute / relative filesystem paths
    """
    name = model_name.replace("\\", "/")
    candidates = [
        Path(name),
        MODELS_DIR / name,
        MODELS_DIR / "custom" / Path(name).name,
    ]
    if name.startswith("custom/"):
        candidates.insert(0, MODELS_DIR / name)
    for path in candidates:
        if path.exists() and path.is_file():
            return str(path.resolve())
    return model_name
