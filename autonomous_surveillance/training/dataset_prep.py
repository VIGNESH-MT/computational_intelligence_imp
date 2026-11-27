"""Helpers for preparing YOLO-format custom training datasets."""

from __future__ import annotations

import shutil
from pathlib import Path

import yaml

from autonomous_surveillance.config.settings import DATASET_DIR, PROJECT_ROOT


DEFAULT_DETECT_ROOT = DATASET_DIR / "object_detection"
CUSTOM_DETECT_ROOT = DATASET_DIR / "custom_detection"


def ensure_yolo_dataset_layout(root: Path | None = None) -> Path:
    """Create train/val image+label folders for a custom YOLO dataset."""
    root = root or CUSTOM_DETECT_ROOT
    for split in ("train", "val"):
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)
    return root


def write_data_yaml(
    *,
    root: Path | None = None,
    class_names: list[str],
    filename: str = "data.yaml",
) -> Path:
    """Write Ultralytics data.yaml for the custom dataset."""
    root = ensure_yolo_dataset_layout(root)
    payload = {
        "path": str(root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "nc": len(class_names),
        "names": {i: name for i, name in enumerate(class_names)},
    }
    out = root / filename
    out.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return out


def load_data_yaml(path: Path | str) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def count_dataset_samples(root: Path | None = None) -> dict[str, int]:
    root = root or CUSTOM_DETECT_ROOT
    counts: dict[str, int] = {}
    for split in ("train", "val"):
        img_dir = root / "images" / split
        if not img_dir.exists():
            counts[split] = 0
            continue
        counts[split] = sum(
            1
            for p in img_dir.rglob("*")
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        )
    return counts


def validate_dataset(data_yaml: Path | str) -> list[str]:
    """Return a list of human-readable problems (empty if OK)."""
    path = Path(data_yaml)
    issues: list[str] = []
    if not path.exists():
        return [f"data.yaml not found: {path}"]

    try:
        cfg = load_data_yaml(path)
    except Exception as exc:  # noqa: BLE001
        return [f"Could not parse data.yaml: {exc}"]

    root = Path(cfg.get("path") or path.parent)
    names = cfg.get("names")
    if not names:
        issues.append("No class names defined in data.yaml")

    for split_key in ("train", "val"):
        rel = cfg.get(split_key)
        if not rel:
            issues.append(f"Missing '{split_key}' path in data.yaml")
            continue
        split_dir = root / rel if not Path(rel).is_absolute() else Path(rel)
        if not split_dir.exists():
            issues.append(f"{split_key} folder missing: {split_dir}")
            continue
        n_img = sum(
            1
            for p in split_dir.rglob("*")
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        )
        if n_img == 0:
            issues.append(f"No images found in {split_dir}")

    return issues


def suggested_surveillance_classes() -> list[str]:
    """Focused class set useful for unattended-object surveillance fine-tuning."""
    return ["person", "backpack", "handbag", "suitcase"]


def copy_example_structure_readme(root: Path | None = None) -> Path:
    root = ensure_yolo_dataset_layout(root)
    readme = root / "README.md"
    readme.write_text(
        """# Custom YOLO detection dataset

Place images and YOLO-format labels here:

```
custom_detection/
  images/train/   *.jpg
  images/val/     *.jpg
  labels/train/   *.txt   (same stem as image)
  labels/val/     *.txt
  data.yaml
```

Each label line:
```
class_id x_center y_center width height
```
All values except class_id are normalised to 0–1.

Recommended starter classes for this project:
- 0 person
- 1 backpack
- 2 handbag
- 3 suitcase

You can also keep all 80 COCO classes if your annotations use COCO indices.
""",
        encoding="utf-8",
    )
    return readme


def resolve_data_yaml(path: str | Path | None = None) -> Path:
    if path:
        return Path(path)
    custom = CUSTOM_DETECT_ROOT / "data.yaml"
    if custom.exists():
        return custom
    fallback = DEFAULT_DETECT_ROOT / "data.yaml"
    return fallback


def project_relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)
