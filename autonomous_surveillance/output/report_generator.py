"""Generate metrics JSON and Matplotlib charts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from autonomous_surveillance.config.settings import GRAPH_RESULTS_DIR, METRICS_RESULTS_DIR


def save_metrics_json(metrics: dict[str, Any], path: str | Path | None = None) -> Path:
    METRICS_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = Path(path) if path else METRICS_RESULTS_DIR / "run_metrics.json"
    out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return out


def save_metrics_csv(metrics: dict[str, Any], path: str | Path | None = None) -> Path:
    METRICS_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = Path(path) if path else METRICS_RESULTS_DIR / "run_metrics.csv"
    flat = _flatten(metrics)
    pd.DataFrame([flat]).to_csv(out, index=False)
    return out


def plot_class_counts(class_counts: dict[str, int], path: str | Path | None = None) -> Path | None:
    if not class_counts:
        return None
    GRAPH_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = Path(path) if path else GRAPH_RESULTS_DIR / "class_counts.png"
    items = sorted(class_counts.items(), key=lambda x: x[1], reverse=True)[:20]
    labels = [k for k, _ in items]
    values = [v for _, v in items]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(labels, values, color="#2a9d8f")
    ax.set_title("Detected object counts (top 20)")
    ax.set_ylabel("Count")
    plt.xticks(rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def plot_performance(perf: dict[str, float], path: str | Path | None = None) -> Path | None:
    if not perf:
        return None
    GRAPH_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = Path(path) if path else GRAPH_RESULTS_DIR / "performance.png"
    keys = ["fps", "inference_latency_ms", "end_to_end_latency_ms", "cpu_percent", "ram_mb"]
    labels = [k for k in keys if k in perf]
    values = [perf[k] for k in labels]
    if not labels:
        return None
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(labels, values, color="#264653")
    ax.set_title("Computational performance")
    plt.xticks(rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def build_report(
    *,
    performance: dict[str, Any],
    tracking: dict[str, Any],
    class_counts: dict[str, int],
    alerts: list[dict[str, Any]],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    report: dict[str, Any] = {
        "performance": performance,
        "tracking": tracking,
        "class_counts": class_counts,
        "alert_count": len(alerts),
        "alerts": alerts,
    }
    if extra:
        report.update(extra)
    save_metrics_json(report)
    save_metrics_csv(
        {
            **performance,
            **{f"track_{k}": v for k, v in tracking.items() if not isinstance(v, (dict, list))},
            "alert_count": len(alerts),
        }
    )
    plot_class_counts(class_counts)
    plot_performance({k: float(v) for k, v in performance.items() if isinstance(v, (int, float))})
    return report


def _flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}" if not prefix else f"{prefix}.{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key))
        elif isinstance(v, (list, tuple)):
            out[key] = json.dumps(v)
        else:
            out[key] = v
    return out
