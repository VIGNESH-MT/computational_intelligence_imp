"""Streamlit UI: image upload, video upload, and live webcam surveillance."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

# Allow `streamlit run autonomous_surveillance/app.py` from repo root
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


st.set_page_config(
    page_title="Autonomous Multi-Class Surveillance",
    page_icon="📷",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_layout_css() -> None:
    """Keep the media stage visible without page scrolling."""
    st.markdown(
        """
        <style>
        /* Tighten vertical chrome so the video fits on one screen */
        .block-container {
            padding-top: 0.6rem !important;
            padding-bottom: 0.6rem !important;
            max-width: 100% !important;
        }
        h1 { font-size: 1.35rem !important; margin-bottom: 0.15rem !important; }
        [data-testid="stSidebar"] { min-width: 280px; }
        div[data-testid="stMetricValue"] { font-size: 1.05rem !important; }
        div[data-testid="stMetricLabel"] { font-size: 0.75rem !important; }

        /* Cap annotated image / video height to the viewport */
        .media-stage img,
        .media-stage video,
        [data-testid="stImage"] img,
        [data-testid="stVideo"] video {
            max-height: 72vh !important;
            width: auto !important;
            max-width: 100% !important;
            object-fit: contain !important;
            display: block;
            margin-left: auto;
            margin-right: auto;
        }
        [data-testid="stVideo"] {
            max-height: 72vh;
        }
        .media-stage {
            background: #111;
            border-radius: 8px;
            padding: 0.35rem;
            min-height: 40vh;
            display: flex;
            align-items: center;
            justify-content: center;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _init_state() -> None:
    if "pipeline" not in st.session_state:
        st.session_state.pipeline = None
    if "webcam_running" not in st.session_state:
        st.session_state.webcam_running = False
    if "last_result" not in st.session_state:
        st.session_state.last_result = None
    if "webcam_stats" not in st.session_state:
        st.session_state.webcam_stats = None


def sidebar_settings() -> tuple[AppSettings, list[str] | None, dict]:
    st.sidebar.title("Controls")
    mode = st.sidebar.radio("Input mode", ["Image upload", "Video upload", "Live webcam"], index=0)

    model_size = st.sidebar.selectbox("YOLO model", ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt"], index=0)
    conf = st.sidebar.slider("Confidence threshold", 0.1, 0.9, 0.40, 0.05)
    iou = st.sidebar.slider("IoU threshold", 0.1, 0.9, 0.45, 0.05)
    enhance = st.sidebar.checkbox("Low-light enhancement (CLAHE)", value=False)
    gamma = st.sidebar.slider("Gamma", 0.4, 2.5, 1.0, 0.1)

    st.sidebar.markdown("### Unattended-object parameters")
    st.sidebar.caption("Experimental defaults — potential alerts only.")
    stationary_sec = st.sidebar.slider("Stationary duration (sec)", 5.0, 120.0, 30.0, 5.0)
    proximity_px = st.sidebar.slider("Person proximity radius (px)", 50.0, 400.0, 150.0, 10.0)
    displace_px = st.sidebar.slider("Stationary displacement (px)", 5.0, 80.0, 25.0, 5.0)

    st.sidebar.markdown("### Display classes")
    focus = st.sidebar.checkbox("Focus: person + bags only", value=False)
    if focus:
        selected = ["person", "backpack", "handbag", "suitcase"]
    else:
        group = st.sidebar.selectbox("Quick group filter", ["All 80 COCO classes", *CLASS_GROUPS.keys()])
        if group == "All 80 COCO classes":
            selected = list(COCO_CLASS_NAMES)
        else:
            selected = CLASS_GROUPS[group]
        selected = st.sidebar.multiselect("Classes to display", COCO_CLASS_NAMES, default=selected)

    webcam_index = st.sidebar.number_input("Webcam index", min_value=0, max_value=5, value=0, step=1)
    max_frames = st.sidebar.number_input(
        "Max frames (0 = all / unlimited)",
        min_value=0,
        max_value=100000,
        value=0,
        step=50,
    )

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
        with st.spinner(f"Loading model {settings.detection.model_name}..."):
            st.session_state.pipeline = SurveillancePipeline(settings)
        st.session_state._settings_key = key
    else:
        st.session_state.pipeline.settings = settings
        st.session_state.pipeline.monitor.settings = settings.unattended
        st.session_state.pipeline.detector.settings = settings.detection
    return st.session_state.pipeline


def show_compact_metrics(result_or_stats: dict) -> None:
    """Single compact metric row — stays beside the video."""
    perf = result_or_stats.get("performance") or {}
    tracking = result_or_stats.get("tracking") or {}
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("FPS", f"{perf.get('fps', 0):.1f}")
    c2.metric("Infer ms", f"{perf.get('inference_latency_ms', 0):.0f}")
    c3.metric("CPU %", f"{perf.get('cpu_percent', 0):.0f}")
    c4.metric("Tracks", tracking.get("active_tracks", tracking.get("unique_track_ids", 0)))
    c5.metric("Objects", sum((result_or_stats.get("class_counts") or {}).values()))
    c6.metric("Alerts", result_or_stats.get("alert_count", len(result_or_stats.get("alerts", []))))


def show_class_and_alerts(class_counts: dict, alerts: list) -> None:
    left, right = st.columns(2)
    with left:
        st.markdown("**Object counts**")
        if class_counts:
            df = pd.DataFrame(
                [{"class": k, "count": v} for k, v in sorted(class_counts.items(), key=lambda x: -x[1])]
            )
            st.dataframe(df, use_container_width=True, height=180)
        else:
            st.caption("No detections yet.")
    with right:
        st.markdown("**Potential unattended alerts**")
        st.caption("Proximity/stationarity only — not ownership or intent.")
        st.dataframe(format_alert_table(alerts), use_container_width=True, height=180)


def download_outputs(result) -> None:
    cols = st.columns(3)
    alerts_json = ALERT_RESULTS_DIR / "alerts.json"
    metrics_json = METRICS_RESULTS_DIR / "run_metrics.json"
    if alerts_json.exists():
        cols[0].download_button(
            "Alerts JSON",
            data=alerts_json.read_bytes(),
            file_name="alerts.json",
            mime="application/json",
        )
    if metrics_json.exists():
        cols[1].download_button(
            "Metrics JSON",
            data=metrics_json.read_bytes(),
            file_name="run_metrics.json",
            mime="application/json",
        )
    if getattr(result, "output_video_path", None) and Path(result.output_video_path).exists():
        cols[2].download_button(
            "Annotated video",
            data=Path(result.output_video_path).read_bytes(),
            file_name=Path(result.output_video_path).name,
            mime="video/mp4",
        )
    graph = GRAPH_RESULTS_DIR / "class_counts.png"
    if graph.exists():
        st.image(str(graph), caption="Class count chart", use_container_width=True)


def show_media(frame_rgb: np.ndarray | None = None, video_path: str | None = None) -> None:
    """Render image/video inside a height-capped stage."""
    st.markdown('<div class="media-stage">', unsafe_allow_html=True)
    if frame_rgb is not None:
        st.image(frame_rgb, use_container_width=True)
    if video_path:
        st.video(video_path)
    st.markdown("</div>", unsafe_allow_html=True)


def run_image_mode(pipeline: SurveillancePipeline, selected_classes: list[str] | None) -> None:
    upload = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "bmp", "webp"])
    if upload is None:
        st.info("Upload an image to run 80-class YOLO detection.")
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

    media_col, side_col = st.columns([3.2, 1.0], gap="small")
    with media_col:
        show_media(frame_rgb=bgr_to_rgb(result.last_frame))
    with side_col:
        show_compact_metrics(
            {
                "performance": result.performance,
                "tracking": {},
                "alerts": [],
                "alert_count": 0,
                "class_counts": result.class_counts,
            }
        )

    with st.expander("Counts, alerts & exports", expanded=False):
        show_class_and_alerts(result.class_counts, [])
        download_outputs(result)


def run_video_mode(
    pipeline: SurveillancePipeline,
    selected_classes: list[str] | None,
    max_frames: int | None,
) -> None:
    upload = st.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv"])
    if upload is None:
        st.info("Upload recorded surveillance footage to run detection, tracking, and unattended monitoring.")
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
            progress.progress(min(1.0, (idx + 1) / total), text=f"Frame {idx + 1}/{total}")
        status.write(f"FPS {info.get('fps', 0):.1f} | Alerts {info.get('alerts', 0)}")

    with st.spinner("Analysing video (detection + ByteTrack + unattended logic)..."):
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

    media_col, side_col = st.columns([3.2, 1.0], gap="small")
    with media_col:
        # Prefer playable annotated video; fall back to last frame
        if result.output_video_path:
            show_media(video_path=result.output_video_path)
        elif result.last_frame is not None:
            show_media(frame_rgb=bgr_to_rgb(result.last_frame))
    with side_col:
        show_compact_metrics(
            {
                "performance": result.performance,
                "tracking": result.tracking,
                "alerts": result.alerts,
                "alert_count": len(result.alerts),
                "class_counts": result.class_counts,
            }
        )
        if result.alerts:
            st.warning(f"{len(result.alerts)} potential alert(s)")

    with st.expander("Counts, alerts & exports", expanded=False):
        show_class_and_alerts(result.class_counts, result.alerts)
        download_outputs(result)


def run_webcam_mode(
    pipeline: SurveillancePipeline,
    selected_classes: list[str] | None,
    max_frames: int | None,
) -> None:
    st.caption("Live webcam · tracking + unattended monitoring enabled")
    col_a, col_b, _ = st.columns([1, 1, 4])
    start = col_a.button("Start", type="primary", disabled=st.session_state.webcam_running)
    stop = col_b.button("Stop", disabled=not st.session_state.webcam_running)

    if stop:
        st.session_state.webcam_running = False
    if start:
        st.session_state.webcam_running = True

    media_col, side_col = st.columns([3.2, 1.0], gap="small")
    with media_col:
        st.markdown('<div class="media-stage">', unsafe_allow_html=True)
        frame_slot = st.empty()
        st.markdown("</div>", unsafe_allow_html=True)
    with side_col:
        metrics_slot = st.empty()
        alert_slot = st.empty()

    details = st.expander("Counts, alerts & exports", expanded=False)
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
                with metrics_slot.container():
                    show_compact_metrics(
                        {
                            "performance": stats["performance"],
                            "tracking": stats["tracking"],
                            "alerts": stats["alerts"],
                            "alert_count": len(stats["alerts"]),
                            "class_counts": stats.get("class_counts", {}),
                        }
                    )
                watches = stats.get("watches") or []
                watching = [w for w in watches if w.get("status") in {"watching", "alerted"}]
                if stats.get("alerts"):
                    latest = stats["alerts"][-1]
                    alert_slot.error(
                        f"{latest.get('event_id')}: potential unattended "
                        f"{latest.get('object_class')} (ID {latest.get('track_id')})"
                    )
                elif watching:
                    w = watching[0]
                    alert_slot.warning(
                        f"Watching {w['class_name']} ID {w['track_id']} · {w['unattended_duration_sec']:.0f}s"
                    )
                else:
                    alert_slot.info("No unattended watch active")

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
            st.success(f"Webcam session finished ({processed} frames).")
            with details:
                download_outputs(result)
    elif st.session_state.webcam_stats:
        stats = st.session_state.webcam_stats
        with metrics_slot.container():
            show_compact_metrics(
                {
                    "performance": stats.get("performance", {}),
                    "tracking": stats.get("tracking", {}),
                    "alerts": stats.get("alerts", []),
                    "alert_count": len(stats.get("alerts", [])),
                    "class_counts": stats.get("class_counts", {}),
                }
            )
        with details_slot.container():
            show_class_and_alerts(stats.get("class_counts", {}), stats.get("alerts", []))


def main() -> None:
    ensure_result_dirs()
    _init_state()
    inject_layout_css()

    st.title("Autonomous Multi-Class Surveillance")
    st.caption(
        "YOLO 80-class · ByteTrack · Potential unattended-object monitoring"
    )

    settings, selected_classes, ui = sidebar_settings()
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
- Detecting all 80 COCO classes does not guarantee reliable detection for every class in surveillance footage.
- Detecting a bag is not the same as detecting an unattended bag — temporal tracking and proximity are required.
- Tracking / proximity is **not** ownership recognition. Alerts are **potential** unattended objects only.
- Person proximity uses **pixel distance** (approximation). True metre distances need camera calibration.
            """
        )


if __name__ == "__main__":
    main()
