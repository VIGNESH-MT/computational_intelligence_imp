"""Persist unattended-object alerts to JSON/CSV."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from autonomous_surveillance.config.settings import ALERT_RESULTS_DIR


def save_alerts_json(alerts: list[dict[str, Any]], path: str | Path | None = None) -> Path:
    ALERT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = Path(path) if path else ALERT_RESULTS_DIR / "alerts.json"
    out.write_text(json.dumps(alerts, indent=2), encoding="utf-8")
    return out


def save_alerts_csv(alerts: list[dict[str, Any]], path: str | Path | None = None) -> Path:
    ALERT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = Path(path) if path else ALERT_RESULTS_DIR / "alerts.csv"
    if not alerts:
        pd.DataFrame().to_csv(out, index=False)
    else:
        rows = []
        for a in alerts:
            row = dict(a)
            if isinstance(row.get("bbox"), (list, tuple)):
                row["bbox"] = json.dumps(row["bbox"])
            rows.append(row)
        pd.DataFrame(rows).to_csv(out, index=False)
    return out


def format_alert_table(alerts: list[dict[str, Any]]) -> pd.DataFrame:
    if not alerts:
        return pd.DataFrame(
            columns=[
                "event_id",
                "object_class",
                "track_id",
                "event_status",
                "stationary_duration_sec",
                "last_associated_person",
                "event_timestamp_sec",
                "alert_confidence",
            ]
        )
    df = pd.DataFrame(alerts)
    cols = [
        c
        for c in [
            "event_id",
            "object_class",
            "track_id",
            "event_status",
            "stationary_duration_sec",
            "last_associated_person",
            "event_timestamp_sec",
            "alert_confidence",
            "frame_index",
        ]
        if c in df.columns
    ]
    return df[cols]
