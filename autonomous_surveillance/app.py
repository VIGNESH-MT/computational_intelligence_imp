"""Streamlit UI: image upload, video upload, and live webcam surveillance."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autonomous_surveillance.config.class_config import COCO_CLASS_NAMES, CLASS_GROUPS
from autonomous_surveillance.config.settings import (
    AppSettings,
    DetectionSettings,
    PreprocessSettings,
    TrackingSettings,
    UnattendedSettings,
    ALERT_RESULTS_DIR,
    GRAPH_RESULTS_DIR,
    METRICS_RESULTS_DIR,
    ensure_result_dirs,
)
from autonomous_surveillance.output.alert_generator import format_alert_table
from autonomous_surveillance.pipeline import SurveillancePipeline, bgr_to_rgb, save_upload_to_temp
from autonomous_surveillance.training.dataset_prep import (
    CUSTOM_DETECT_ROOT,
    count_dataset_samples,
    ensure_yolo_dataset_layout,
    suggested_surveillance_classes,
    validate_dataset,
    write_data_yaml,
)
from autonomous_surveillance.training.trainer import (
    TrainSettings,
    list_available_models,
    list_custom_models,
    train_yolo,
)


st.set_page_config(
    page_title="Surveillance Console",
    page_icon="▣",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_layout_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@500;600&display=swap');

        html, body, [class*="css"] {
            font-family: 'IBM Plex Sans', sans-serif;
        }
        .block-container {
            padding-top: 1rem !important;
            padding-bottom: 1.2rem !important;
            padding-left: 1.4rem !important;
            padding-right: 1.4rem !important;
            max-width: 1400px !important;
        }
        /* Keep header visible — it owns the sidebar open/close control */
        #MainMenu { visibility: hidden; }
        footer { visibility: hidden; }
        [data-testid="stHeader"] {
            background: transparent;
        }
        /* Ensure collapsed-sidebar chevron stays clickable */
        [data-testid="stSidebarCollapsedControl"] {
            visibility: visible !important;
            display: flex !important;
            z-index: 1000 !important;
        }

        .app-header {
            display: flex;
            align-items: flex-end;
            justify-content: space-between;
            gap: 1rem;
            margin-bottom: 0.85rem;
            padding-bottom: 0.75rem;
            border-bottom: 1px solid #D7DEE7;
        }
        .app-kicker {
            font-size: 0.72rem;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            color: #6B7A8D;
            font-weight: 600;
            margin-bottom: 0.2rem;
        }
        .app-title {
            font-size: 1.55rem;
            font-weight: 700;
            color: #1A2332;
            line-height: 1.15;
            margin: 0;
        }
        .app-sub {
            color: #5A6A7D;
            font-size: 0.92rem;
            margin-top: 0.25rem;
        }
        .status-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            padding: 0.4rem 0.75rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            white-space: nowrap;
            border: 1px solid transparent;
        }
        .status-live {
            background: #E8F7EE;
            color: #1F7A45;
            border-color: #B7E0C5;
        }
        .status-idle {
            background: #EEF2F6;
            color: #5A6A7D;
            border-color: #D7DEE7;
        }
        .status-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: currentColor;
        }
        .status-live .status-dot {
            box-shadow: 0 0 0 3px rgba(31,122,69,0.18);
        }

        .panel {
            background: #FFFFFF;
            border: 1px solid #D7DEE7;
            border-radius: 12px;
            padding: 0.85rem 0.95rem;
            box-shadow: 0 1px 2px rgba(26, 35, 50, 0.04);
        }
        .panel-title {
            font-size: 0.72rem;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: #6B7A8D;
            font-weight: 700;
            margin-bottom: 0.65rem;
        }
        .stat-row {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            padding: 0.42rem 0;
            border-bottom: 1px solid #EEF2F6;
        }
        .stat-row:last-child { border-bottom: none; }
        .stat-label {
            color: #5A6A7D;
            font-size: 0.86rem;
        }
        .stat-value {
            font-family: 'IBM Plex Mono', monospace;
            font-weight: 600;
            color: #1A2332;
            font-size: 0.95rem;
        }
        .alert-card {
            margin-top: 0.75rem;
            border-radius: 10px;
            padding: 0.7rem 0.8rem;
            font-size: 0.86rem;
            line-height: 1.35;
            border: 1px solid;
        }
        .alert-ok {
            background: #F3F7FB;
            border-color: #D7DEE7;
            color: #3D4C5F;
        }
        .alert-watch {
            background: #FFF6E8;
            border-color: #F0D2A0;
            color: #8A5A12;
        }
        .alert-hot {
            background: #FDECEC;
            border-color: #F0B4B4;
            color: #9B1C1C;
        }
        .empty-hero {
            background: linear-gradient(160deg, #FFFFFF 0%, #F0F4F8 100%);
            border: 1px dashed #C5D0DC;
            border-radius: 12px;
            padding: 2.4rem 1.5rem;
            text-align: center;
            color: #5A6A7D;
        }
        .empty-hero strong {
            display: block;
            color: #1A2332;
            font-size: 1.05rem;
            margin-bottom: 0.35rem;
        }

        [data-testid="stImage"] img,
        [data-testid="stVideo"] video {
            max-height: 68vh !important;
            width: auto !important;
            max-width: 100% !important;
            object-fit: contain !important;
            display: block;
            margin: 0 auto;
            border-radius: 10px;
        }
        [data-testid="stSidebar"] {
            background: #FFFFFF;
            border-right: 1px solid #D7DEE7;
        }
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3 {
            font-size: 0.95rem !important;
        }
        div[data-testid="stFileUploader"] {
            background: #FFFFFF;
            border: 1px solid #D7DEE7;
            border-radius: 12px;
            padding: 0.6rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _init_state() -> None:
    defaults = {
        "pipeline": None,
        "webcam_running": False,
        "last_result": None,
        "webcam_stats": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def render_header(mode: str, live: bool = False) -> None:
    mode_label = {
        "Image upload": "Image analysis",
        "Video upload": "Video analysis",
        "Live webcam": "Live camera",
    }.get(mode, mode)
    pill_class = "status-live" if live else "status-idle"
    pill_text = "LIVE" if live else "READY"
    st.markdown(
        f"""
        <div class="app-header">
          <div>
            <div class="app-kicker">Computational intelligence</div>
            <h1 class="app-title">Surveillance Console</h1>
            <div class="app-sub">80-class YOLO · ByteTrack · Unattended-object monitoring · {mode_label}</div>
          </div>
          <div class="status-pill {pill_class}"><span class="status-dot"></span>{pill_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def sidebar_settings() -> tuple[AppSettings, list[str] | None, dict]:
    st.sidebar.markdown("### Source")
    mode = st.sidebar.radio(
        "Input",
        ["Image upload", "Video upload", "Live webcam"],
        index=0,
        label_visibility="collapsed",
    )

    st.sidebar.markdown("### Detection")
    model_options = list_available_models()
    model_size = st.sidebar.selectbox(
        "Model weights",
        model_options,
        index=0,
        help="Pretrained COCO weights or your fine-tuned models under models/custom/",
    )
    conf = st.sidebar.slider("Confidence", 0.1, 0.9, 0.40, 0.05)
    iou = st.sidebar.slider("IoU", 0.1, 0.9, 0.45, 0.05)

    with st.sidebar.expander("Enhancement", expanded=False):
        enhance = st.checkbox("CLAHE low-light boost", value=False)
        gamma = st.slider("Gamma", 0.4, 2.5, 1.0, 0.1)

    with st.sidebar.expander("Unattended object rules", expanded=True):
        st.caption("Potential alerts only — not ownership.")
        stationary_sec = st.slider("Stationary time (s)", 5.0, 120.0, 30.0, 5.0)
        proximity_px = st.slider("Person radius (px)", 50.0, 400.0, 150.0, 10.0)
        displace_px = st.slider("Max drift (px)", 5.0, 80.0, 25.0, 5.0)

    with st.sidebar.expander("Display classes", expanded=False):
        focus = st.checkbox("Person + bags only", value=False)
        if focus:
            selected = ["person", "backpack", "handbag", "suitcase"]
        else:
            group = st.selectbox("Group", ["All 80 COCO classes", *CLASS_GROUPS.keys()])
            if group == "All 80 COCO classes":
                selected = list(COCO_CLASS_NAMES)
            else:
                selected = CLASS_GROUPS[group]
            selected = st.multiselect("Classes", COCO_CLASS_NAMES, default=selected)

    with st.sidebar.expander("Device / limits", expanded=False):
        webcam_index = st.number_input("Webcam index", min_value=0, max_value=5, value=0, step=1)
        max_frames = st.number_input("Max frames (0 = all)", min_value=0, max_value=100000, value=0, step=50)

    settings = AppSettings(
        detection=DetectionSettings(model_name=model_size, confidence=conf, iou=iou),
        tracking=TrackingSettings(),
        unattended=UnattendedSettings(
            stationary_duration_sec=float(stationary_sec),
            person_proximity_px=float(proximity_px),
            stationary_displacement_px=float(displace_px),
            min_confidence=float(conf),
        ),
        preprocess=PreprocessSettings(
            enable_enhancement=enhance,
            use_clahe=True,
            gamma=float(gamma),
        ),
        webcam_index=int(webcam_index),
    )
    ui = {
        "mode": mode,
        "max_frames": None if int(max_frames) == 0 else int(max_frames),
    }
    return settings, selected, ui


def get_pipeline(settings: AppSettings) -> SurveillancePipeline:
    key = (
        settings.detection.model_name,
        settings.detection.confidence,
        settings.detection.iou,
        settings.unattended.stationary_duration_sec,
        settings.unattended.person_proximity_px,
        settings.unattended.stationary_displacement_px,
        settings.preprocess.enable_enhancement,
        settings.preprocess.gamma,
        settings.webcam_index,
    )
    if st.session_state.pipeline is None or st.session_state.get("_settings_key") != key:
        with st.spinner(f"Loading {settings.detection.model_name}..."):
            st.session_state.pipeline = SurveillancePipeline(settings)
        st.session_state._settings_key = key
    else:
        st.session_state.pipeline.settings = settings
        st.session_state.pipeline.monitor.settings = settings.unattended
        st.session_state.pipeline.detector.settings = settings.detection
    return st.session_state.pipeline


def stats_html(result_or_stats: dict) -> str:
    perf = result_or_stats.get("performance") or {}
    tracking = result_or_stats.get("tracking") or {}
    rows = [
        ("FPS", f"{perf.get('fps', 0):.1f}"),
        ("Inference", f"{perf.get('inference_latency_ms', 0):.0f} ms"),
        ("CPU", f"{perf.get('cpu_percent', 0):.0f}%"),
        ("RAM", f"{perf.get('ram_mb', 0):.0f} MB"),
        ("Tracks", str(tracking.get("active_tracks", tracking.get("unique_track_ids", 0)))),
        ("Objects", str(sum((result_or_stats.get("class_counts") or {}).values()))),
        ("Alerts", str(result_or_stats.get("alert_count", len(result_or_stats.get("alerts", []))))),
    ]
    body = "".join(
        f'<div class="stat-row"><span class="stat-label">{label}</span>'
        f'<span class="stat-value">{value}</span></div>'
        for label, value in rows
    )
    return f'<div class="panel"><div class="panel-title">Live telemetry</div>{body}</div>'


def alert_html(message: str, level: str = "ok") -> str:
    cls = {"ok": "alert-ok", "watch": "alert-watch", "hot": "alert-hot"}.get(level, "alert-ok")
    return f'<div class="alert-card {cls}">{message}</div>'


def show_side_panel(result_or_stats: dict, alert_message: str | None = None, alert_level: str = "ok") -> None:
    html = stats_html(result_or_stats)
    if alert_message:
        html += alert_html(alert_message, alert_level)
    st.markdown(html, unsafe_allow_html=True)


def empty_state(title: str, body: str) -> None:
    st.markdown(
        f'<div class="empty-hero"><strong>{title}</strong>{body}</div>',
        unsafe_allow_html=True,
    )


def show_class_and_alerts(class_counts: dict, alerts: list) -> None:
    left, right = st.columns(2)
    with left:
        st.markdown("**Detected classes**")
        if class_counts:
            df = pd.DataFrame(
                [{"class": k, "count": v} for k, v in sorted(class_counts.items(), key=lambda x: -x[1])]
            )
            st.dataframe(df, use_container_width=True, height=200)
        else:
            st.caption("No detections yet.")
    with right:
        st.markdown("**Potential unattended alerts**")
        st.caption("Stationarity + proximity heuristic only.")
        st.dataframe(format_alert_table(alerts), use_container_width=True, height=200)


def download_outputs(result) -> None:
    cols = st.columns(3)
    alerts_json = ALERT_RESULTS_DIR / "alerts.json"
    metrics_json = METRICS_RESULTS_DIR / "run_metrics.json"
    if alerts_json.exists():
        cols[0].download_button(
            "Download alerts",
            data=alerts_json.read_bytes(),
            file_name="alerts.json",
            mime="application/json",
        )
    if metrics_json.exists():
        cols[1].download_button(
            "Download metrics",
            data=metrics_json.read_bytes(),
            file_name="run_metrics.json",
            mime="application/json",
        )
    if getattr(result, "output_video_path", None) and Path(result.output_video_path).exists():
        cols[2].download_button(
            "Download video",
            data=Path(result.output_video_path).read_bytes(),
            file_name=Path(result.output_video_path).name,
            mime="video/mp4",
        )
    graph = GRAPH_RESULTS_DIR / "class_counts.png"
    if graph.exists():
        st.image(str(graph), caption="Class distribution", use_container_width=True)


def show_media(frame_rgb: np.ndarray | None = None, video_path: str | None = None) -> None:
    if video_path:
        st.video(video_path)
    elif frame_rgb is not None:
        st.image(frame_rgb, use_container_width=True)


def _watch_message(stats: dict) -> tuple[str, str]:
    alerts = stats.get("alerts") or []
    watches = stats.get("watches") or []
    watching = [w for w in watches if w.get("status") in {"watching", "alerted"}]
    if alerts:
        latest = alerts[-1]
        return (
            f"<strong>{latest.get('event_id')}</strong><br/>Potential unattended "
            f"{latest.get('object_class')} · track {latest.get('track_id')}",
            "hot",
        )
    if watching:
        w = watching[0]
        return (
            f"<strong>Watching</strong><br/>{w['class_name']} ID {w['track_id']} · "
            f"{w['unattended_duration_sec']:.0f}s stationary",
            "watch",
        )
    return ("<strong>All clear</strong><br/>No unattended-object watch active.", "ok")


def run_image_mode(pipeline: SurveillancePipeline, selected_classes: list[str] | None) -> None:
    upload = st.file_uploader("Drop an image", type=["jpg", "jpeg", "png", "bmp", "webp"])
    if upload is None:
        empty_state("Waiting for an image", "Upload a still frame to run 80-class detection.")
        return

    file_bytes = np.frombuffer(upload.read(), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if image is None:
        st.error("Could not decode image.")
        return

    pipeline.display_classes = selected_classes
    with st.spinner("Running detection..."):
        result = pipeline.process_image(image)
    st.session_state.last_result = result

    media_col, side_col = st.columns([3.1, 1.05], gap="medium")
    with media_col:
        show_media(frame_rgb=bgr_to_rgb(result.last_frame))
    with side_col:
        show_side_panel(
            {
                "performance": result.performance,
                "tracking": {},
                "alerts": [],
                "alert_count": 0,
                "class_counts": result.class_counts,
            },
            alert_message="<strong>Image mode</strong><br/>Tracking and unattended logic require video or webcam.",
            alert_level="ok",
        )

    with st.expander("Detections & exports", expanded=False):
        show_class_and_alerts(result.class_counts, [])
        download_outputs(result)


def run_video_mode(
    pipeline: SurveillancePipeline,
    selected_classes: list[str] | None,
    max_frames: int | None,
) -> None:
    upload = st.file_uploader("Drop a surveillance video", type=["mp4", "avi", "mov", "mkv"])
    if upload is None:
        empty_state(
            "Waiting for a video",
            "Upload footage to run detection, tracking, and unattended-object analysis.",
        )
        return

    suffix = Path(upload.name).suffix or ".mp4"
    temp_path = save_upload_to_temp(upload.read(), suffix)
    pipeline.display_classes = selected_classes

    progress = st.progress(0.0, text="Processing video...")
    status = st.empty()

    def on_progress(info: dict) -> None:
        total = info.get("total") or 0
        idx = info.get("frame_index", 0)
        if total:
            progress.progress(min(1.0, (idx + 1) / total), text=f"Frame {idx + 1} / {total}")
        status.caption(f"{info.get('fps', 0):.1f} FPS · {info.get('alerts', 0)} alerts")

    with st.spinner("Analysing video..."):
        result = pipeline.process_video(
            temp_path,
            max_frames=max_frames,
            save_video=True,
            keep_frames=False,
            progress_callback=on_progress,
        )
    progress.empty()
    status.empty()
    st.session_state.last_result = result

    alert_msg = (
        f"<strong>{len(result.alerts)} potential alert(s)</strong><br/>Review the table below."
        if result.alerts
        else "<strong>All clear</strong><br/>No potential unattended-object alerts."
    )
    alert_level = "hot" if result.alerts else "ok"

    media_col, side_col = st.columns([3.1, 1.05], gap="medium")
    with media_col:
        if result.output_video_path:
            show_media(video_path=result.output_video_path)
        elif result.last_frame is not None:
            show_media(frame_rgb=bgr_to_rgb(result.last_frame))
    with side_col:
        show_side_panel(
            {
                "performance": result.performance,
                "tracking": result.tracking,
                "alerts": result.alerts,
                "alert_count": len(result.alerts),
                "class_counts": result.class_counts,
            },
            alert_message=alert_msg,
            alert_level=alert_level,
        )

    with st.expander("Detections, alerts & exports", expanded=bool(result.alerts)):
        show_class_and_alerts(result.class_counts, result.alerts)
        download_outputs(result)


def run_webcam_mode(
    pipeline: SurveillancePipeline,
    selected_classes: list[str] | None,
    max_frames: int | None,
) -> None:
    controls, _ = st.columns([1.2, 3.0])
    with controls:
        b1, b2 = st.columns(2)
        start = b1.button(
            "Start camera",
            type="primary",
            use_container_width=True,
            disabled=st.session_state.webcam_running,
        )
        stop = b2.button(
            "Stop",
            use_container_width=True,
            disabled=not st.session_state.webcam_running,
        )

    if stop:
        st.session_state.webcam_running = False
    if start:
        st.session_state.webcam_running = True

    media_col, side_col = st.columns([3.1, 1.05], gap="medium")
    with media_col:
        frame_slot = st.empty()
        if not st.session_state.webcam_running and st.session_state.webcam_stats is None:
            with frame_slot:
                empty_state("Camera idle", "Press Start camera to begin live monitoring.")
    with side_col:
        metrics_slot = st.empty()
        if not st.session_state.webcam_running and st.session_state.webcam_stats is None:
            with metrics_slot:
                show_side_panel(
                    {"performance": {}, "tracking": {}, "alerts": [], "alert_count": 0, "class_counts": {}},
                    alert_message="<strong>Standby</strong><br/>Telemetry appears once the camera is running.",
                    alert_level="ok",
                )

    details = st.expander("Detections, alerts & exports", expanded=False)
    details_slot = details.empty()

    if st.session_state.webcam_running:
        pipeline.display_classes = selected_classes
        processed = 0
        try:
            for annotated, stats in pipeline.iter_webcam(
                webcam_index=pipeline.settings.webcam_index,
                max_frames=max_frames,
            ):
                if not st.session_state.webcam_running:
                    break
                frame_slot.image(bgr_to_rgb(annotated), channels="RGB", use_container_width=True)
                st.session_state.webcam_stats = stats
                msg, level = _watch_message(stats)
                with metrics_slot:
                    show_side_panel(
                        {
                            "performance": stats["performance"],
                            "tracking": stats["tracking"],
                            "alerts": stats["alerts"],
                            "alert_count": len(stats["alerts"]),
                            "class_counts": stats.get("class_counts", {}),
                        },
                        alert_message=msg,
                        alert_level=level,
                    )
                with details_slot.container():
                    show_class_and_alerts(stats.get("class_counts", {}), stats.get("alerts", []))
                processed += 1
                time.sleep(0.001)
        except Exception as exc:
            st.session_state.webcam_running = False
            st.error(f"Webcam error: {exc}")
        finally:
            result = pipeline.finalize_webcam_run()
            st.session_state.last_result = result
            st.session_state.webcam_running = False
            st.success(f"Session saved · {processed} frames processed")
            with details:
                download_outputs(result)
    elif st.session_state.webcam_stats:
        stats = st.session_state.webcam_stats
        msg, level = _watch_message(stats)
        with metrics_slot:
            show_side_panel(
                {
                    "performance": stats.get("performance", {}),
                    "tracking": stats.get("tracking", {}),
                    "alerts": stats.get("alerts", []),
                    "alert_count": len(stats.get("alerts", [])),
                    "class_counts": stats.get("class_counts", {}),
                },
                alert_message=msg,
                alert_level=level,
            )
        with details_slot.container():
            show_class_and_alerts(stats.get("class_counts", {}), stats.get("alerts", []))


def run_train_page() -> None:
    st.markdown("### Train / fine-tune your own YOLO model")
    st.caption(
        "Optional extra module. The console still runs on pretrained COCO weights if you skip this."
    )

    ensure_yolo_dataset_layout(CUSTOM_DETECT_ROOT)
    data_yaml = CUSTOM_DETECT_ROOT / "data.yaml"
    counts = count_dataset_samples(CUSTOM_DETECT_ROOT)

    left, right = st.columns([1.2, 1.0], gap="large")
    with left:
        st.markdown("#### Dataset")
        st.code(str(CUSTOM_DETECT_ROOT))
        c1, c2 = st.columns(2)
        c1.metric("Train images", counts.get("train", 0))
        c2.metric("Val images", counts.get("val", 0))

        if st.button("Create / refresh dataset scaffold", use_container_width=True):
            names = suggested_surveillance_classes()
            path = write_data_yaml(root=CUSTOM_DETECT_ROOT, class_names=names)
            st.success(f"Wrote {path} with classes: {', '.join(names)}")

        custom_names = st.text_input(
            "Classes for data.yaml (comma-separated)",
            value=",".join(suggested_surveillance_classes()),
        )
        if st.button("Update data.yaml class list", use_container_width=True):
            names = [n.strip() for n in custom_names.split(",") if n.strip()]
            path = write_data_yaml(root=CUSTOM_DETECT_ROOT, class_names=names)
            st.success(f"Updated {path}")

        issues = validate_dataset(data_yaml) if data_yaml.exists() else ["data.yaml missing — create scaffold first"]
        if issues:
            st.warning("Dataset not ready:\n- " + "\n- ".join(issues))
        else:
            st.success("Dataset looks ready to train.")

        st.markdown(
            """
**Label format** (`labels/train/img001.txt`):
```
0 0.50 0.50 0.20 0.40
```
`class_id x_center y_center width height` (normalised 0–1)
            """
        )

    with right:
        st.markdown("#### Training settings")
        base_model = st.selectbox("Base model", ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt"], index=0)
        epochs = st.slider("Epochs", 5, 200, 50, 5)
        batch = st.select_slider("Batch size", options=[2, 4, 8, 16, 32], value=8)
        imgsz = st.select_slider("Image size", options=[416, 512, 640, 800], value=640)
        device = st.selectbox("Device", ["", "cpu", "0"], format_func=lambda x: "auto" if x == "" else x)
        run_name = st.text_input("Run name", value="custom_surveillance")
        freeze = st.number_input("Freeze layers (0 = none)", min_value=0, max_value=22, value=0, step=1)

        start = st.button("Start training", type="primary", use_container_width=True)
        if start:
            settings = TrainSettings(
                base_model=base_model,
                data_yaml=str(data_yaml),
                epochs=int(epochs),
                batch=int(batch),
                imgsz=int(imgsz),
                device=str(device),
                run_name=run_name.strip() or "custom_surveillance",
                freeze=None if int(freeze) == 0 else int(freeze),
            )
            with st.spinner("Training in progress — this can take a while..."):
                result = train_yolo(settings)
            if result.success:
                st.success(result.message)
                st.write(
                    {
                        "best_weights": result.best_weights,
                        "exported_model": result.exported_model,
                        "run_dir": result.run_dir,
                        "metrics": result.metrics,
                    }
                )
                st.info("Select the exported weights under **Model weights** in the Analyze sidebar.")
            else:
                st.error(result.message)

    st.markdown("#### Available custom models")
    customs = list_custom_models()
    if customs:
        st.dataframe(
            [{"file": p.name, "path": str(p), "modified": p.stat().st_mtime} for p in customs],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.caption("No custom weights yet. After training, `.pt` files appear in `models/custom/`.")


def main() -> None:
    ensure_result_dirs()
    _init_state()
    inject_layout_css()

    page = st.sidebar.radio("Workspace", ["Analyze", "Train model"], index=0)

    if page == "Train model":
        render_header("Train model", live=False)
        run_train_page()
        return

    settings, selected_classes, ui = sidebar_settings()
    render_header(ui["mode"], live=st.session_state.webcam_running)
    pipeline = get_pipeline(settings)

    mode = ui["mode"]
    if mode == "Image upload":
        run_image_mode(pipeline, selected_classes)
    elif mode == "Video upload":
        run_video_mode(pipeline, selected_classes, ui["max_frames"])
    else:
        run_webcam_mode(pipeline, selected_classes, ui["max_frames"])

    with st.expander("Limitations", expanded=False):
        st.markdown(
            """
- Detecting all 80 COCO classes does not mean equal reliability for each class.
- A detected bag is not automatically an unattended bag.
- Proximity tracking is not ownership recognition.
- Pixel distance is an approximation; metres need camera calibration.
- Custom training improves detection for *your* scenes/classes; unattended logic still needs temporal tracking.
            """
        )


if __name__ == "__main__":
    main()

