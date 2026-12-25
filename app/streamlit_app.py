"""Streamlit Dashboard for Smart Parking Space Occupancy Detection (Sujet 20)."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Ensure project root is importable when running `streamlit run app/streamlit_app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_loader import DatasetNotFoundError, inspect_dataset
from src.feature_extraction import get_feature_dimensions
from src.parking_space_detection import (
    ParkingSpace,
    create_grid_rois,
    load_parking_spaces,
    save_roi_json,
)
from src.predict import ParkingOccupancyPredictor
from src.utils import load_config, load_json, resolve_path

st.set_page_config(
    page_title="Smart Parking Space Occupancy Detection",
    page_icon="🅿️",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def inject_custom_css() -> None:
    """Apply dark-navy modern dashboard theme inspired by the UI design reference."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        /* Dark navy app background */
        .stApp {
            background: radial-gradient(circle at 18% 12%, #13203d 0%, #0b1120 48%, #070b16 100%);
            color: #e2e8f0;
        }

        /* Hide default Streamlit chrome */
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        header[data-testid="stHeader"] {background: transparent;}

        .block-container {
            padding-top: 1.1rem;
            padding-bottom: 1.6rem;
            max-width: 1480px;
        }

        /* Glassmorphic dark navy cards */
        .dash-card {
            background: linear-gradient(180deg, rgba(22, 33, 58, 0.92) 0%, rgba(15, 23, 42, 0.96) 100%);
            border: 1px solid rgba(148, 163, 184, 0.14);
            border-radius: 14px;
            padding: 16px 18px;
            box-shadow: 0 10px 28px rgba(2, 6, 23, 0.45);
            margin-bottom: 14px;
            transition: border-color 0.2s ease, transform 0.2s ease;
        }
        .dash-card:hover {
            border-color: rgba(59, 130, 246, 0.32);
        }

        .card-title {
            font-size: 0.98rem;
            font-weight: 700;
            color: #f8fafc;
            display: flex;
            align-items: center;
            gap: 8px;
            margin-bottom: 12px;
            letter-spacing: -0.01em;
        }

        /* Header bar */
        .top-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 6px 4px 14px 4px;
            border-bottom: 1px solid rgba(148, 163, 184, 0.12);
            margin-bottom: 16px;
        }
        .brand-wrap {
            display: flex;
            align-items: center;
            gap: 14px;
        }
        .brand-title {
            font-size: 1.48rem;
            font-weight: 800;
            line-height: 1.15;
            color: #f8fafc;
            margin: 0;
        }
        .brand-subtitle {
            font-size: 1.25rem;
            font-weight: 700;
            color: #3b82f6;
            margin: 0;
        }

        /* Navigation pill buttons */
        div[data-testid="stHorizontalBlock"] .nav-btn button {
            border-radius: 10px !important;
        }

        /* Summary Stat Tiles */
        .stat-tile {
            border-radius: 12px;
            padding: 12px 14px;
            display: flex;
            align-items: center;
            gap: 14px;
            margin-bottom: 10px;
            border: 1px solid rgba(148, 163, 184, 0.12);
            transition: transform 0.18s ease;
        }
        .stat-tile:hover { transform: translateY(-1px); }
        .stat-blue { background: linear-gradient(135deg, rgba(30, 58, 138, 0.55), rgba(15, 23, 42, 0.85)); border-color: rgba(59, 130, 246, 0.3); }
        .stat-green { background: linear-gradient(135deg, rgba(20, 83, 45, 0.55), rgba(15, 23, 42, 0.85)); border-color: rgba(34, 197, 94, 0.3); }
        .stat-red { background: linear-gradient(135deg, rgba(127, 29, 29, 0.55), rgba(15, 23, 42, 0.85)); border-color: rgba(239, 68, 68, 0.3); }

        .stat-icon {
            width: 38px;
            height: 38px;
            border-radius: 10px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.15rem;
            flex-shrink: 0;
        }
        .stat-label { font-size: 0.78rem; color: #cbd5e1; font-weight: 500; }
        .stat-value { font-size: 1.45rem; color: #ffffff; font-weight: 800; line-height: 1.1; }

        /* Model status pill */
        .status-box {
            border-radius: 11px;
            padding: 11px 13px;
            display: flex;
            align-items: center;
            gap: 11px;
        }
        .status-ok {
            background: rgba(22, 101, 52, 0.25);
            border: 1px solid rgba(34, 197, 94, 0.35);
        }
        .status-warn {
            background: rgba(146, 64, 14, 0.28);
            border: 1px solid rgba(245, 158, 11, 0.42);
        }

        /* Performance KPI mini-cards */
        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 10px;
            margin-bottom: 12px;
        }
        .kpi-card {
            background: rgba(15, 23, 42, 0.72);
            border: 1px solid rgba(148, 163, 184, 0.14);
            border-radius: 11px;
            padding: 10px 12px;
            display: flex;
            align-items: center;
            gap: 10px;
        }
        .kpi-dot {
            width: 30px;
            height: 30px;
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 0.9rem;
            font-weight: 700;
            flex-shrink: 0;
        }
        .kpi-lbl { font-size: 0.74rem; color: #94a3b8; }
        .kpi-val { font-size: 1.12rem; color: #f8fafc; font-weight: 800; }

        /* Bottom occupancy banner pill */
        .occ-pill {
            border-radius: 10px;
            padding: 10px 12px;
            font-size: 0.85rem;
            font-weight: 600;
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 8px;
            margin-top: 8px;
        }

        /* Streamlit native widgets tuning for dark navy */
        .stButton > button {
            background: linear-gradient(135deg, #2563eb, #1d4ed8);
            color: #ffffff;
            border: 1px solid rgba(96, 165, 250, 0.35);
            border-radius: 10px;
            font-weight: 600;
            transition: all 0.2s ease;
        }
        .stButton > button:hover {
            background: linear-gradient(135deg, #3b82f6, #2563eb);
            border-color: rgba(147, 197, 253, 0.65);
        }
        div[data-testid="stFileUploader"] section {
            background-color: rgba(15, 23, 42, 0.65);
            border: 1.5px dashed rgba(59, 130, 246, 0.4);
            border-radius: 12px;
        }
        .stSelectbox label, .stRadio label, .stSlider label, .stNumberInput label {
            color: #cbd5e1 !important;
            font-size: 0.84rem !important;
        }

        @media (max-width: 900px) {
            .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def get_model_paths(config: dict[str, Any]) -> tuple[Path, Path, Path]:
    paths_cfg = config.get("paths", {})
    models_dir = resolve_path(paths_cfg.get("models_dir", "models"))
    model_path = models_dir / paths_cfg.get("model_filename", "parking_svm_model.joblib")
    metadata_path = models_dir / paths_cfg.get("metadata_filename", "model_metadata.json")
    eval_path = resolve_path(paths_cfg.get("evaluation_dir", "outputs/evaluation")) / "evaluation_metrics.json"
    return model_path, metadata_path, eval_path


@st.cache_resource(show_spinner=False)
def load_predictor_cached(model_path_str: str, mtime: float) -> ParkingOccupancyPredictor:
    """Cache predictor by file modification time so retraining reloads cleanly."""
    _ = mtime
    return ParkingOccupancyPredictor(model_path=model_path_str)


def load_evaluation_metrics(eval_path: Path) -> dict[str, Any] | None:
    if eval_path.exists():
        try:
            return load_json(eval_path)
        except Exception:
            return None
    return None


def list_roi_presets(config: dict[str, Any]) -> list[Path]:
    roi_dir = resolve_path(config.get("paths", {}).get("roi_configs_dir", "data/roi_configs"))
    if not roi_dir.exists():
        return []
    files = list(roi_dir.glob("*.json")) + list(roi_dir.glob("*.xml"))
    return sorted(files)


def find_matching_xml_in_raw(image_name: str, config: dict[str, Any]) -> Path | None:
    raw_dir = resolve_path(config.get("paths", {}).get("raw_data_dir", "data/raw"))
    if not raw_dir.exists():
        return None
    stem = Path(image_name).stem
    matches = list(raw_dir.rglob(f"{stem}.xml"))
    return matches[0] if matches else None


def render_header(active_page: str) -> str:
    """Render top branding bar and navigation tabs."""
    col_brand, col_nav = st.columns([3.2, 2.3], vertical_alignment="center")

    with col_brand:
        st.markdown(
            """
            <div class="brand-wrap">
                <div style="background: linear-gradient(135deg, #1d4ed8, #0f172a); border: 1px solid rgba(96,165,250,0.35);
                            border-radius: 12px; width: 48px; height: 48px; display:flex; align-items:center; justify-content:center;
                            font-size: 1.55rem; box-shadow: 0 4px 14px rgba(37,99,235,0.35);">
                    🅿️
                </div>
                <div>
                    <div class="brand-title">Smart Parking Space</div>
                    <div class="brand-subtitle">Occupancy Detection</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_nav:
        nav_cols = st.columns(4)
        pages = [("Home", "🏠 Home"), ("About", "ℹ️ About"), ("Results", "📊 Results"), ("Settings", "⚙️ Settings")]
        for col, (key, label) in zip(nav_cols, pages):
            with col:
                btn_type = "primary" if active_page == key else "secondary"
                if st.button(label, key=f"nav_{key}", type=btn_type, width="stretch"):
                    st.session_state["active_page"] = key
                    st.rerun()

    st.markdown("<hr style='border-color: rgba(148,163,184,0.12); margin: 8px 0 16px 0;'>", unsafe_allow_html=True)
    return st.session_state.get("active_page", "Home")


def render_occupancy_ring(rate: float | None) -> str:
    """Generate clean SVG circular progress ring for occupancy percentage."""
    pct = 0.0 if rate is None else max(0.0, min(100.0, float(rate)))
    radius = 30
    circumference = 2 * 3.14159265 * radius
    dash_offset = circumference * (1.0 - pct / 100.0)
    ring_color = "#22c55e" if pct < 60 else ("#f59e0b" if pct < 85 else "#ef4444")
    label = f"{pct:.0f}%" if rate is not None else "--"

    return f"""
    <div style="display:flex; align-items:center; gap:14px; padding: 6px 4px;">
        <svg width="78" height="78" viewBox="0 0 78 78">
            <circle cx="39" cy="39" r="{radius}" fill="none" stroke="rgba(148,163,184,0.18)" stroke-width="8"/>
            <circle cx="39" cy="39" r="{radius}" fill="none" stroke="{ring_color}" stroke-width="8"
                    stroke-linecap="round" stroke-dasharray="{circumference:.2f}" stroke-dashoffset="{dash_offset:.2f}"
                    transform="rotate(-90 39 39)"/>
            <text x="39" y="44" text-anchor="middle" fill="#f8fafc" font-size="14" font-weight="800">{label}</text>
        </svg>
        <div>
            <div style="font-size:0.82rem; color:#94a3b8; font-weight:500;">Occupancy Rate</div>
            <div style="font-size:1.55rem; color:#ffffff; font-weight:800;">{f'{pct:.1f}%' if rate is not None else '--'}</div>
        </div>
    </div>
    """


def render_overview_donut(free_spaces: int | None, occupied_spaces: int | None) -> go.Figure:
    """Create Plotly donut/pie chart matching the Parking Spaces Overview card."""
    free_val = free_spaces or 0
    occ_val = occupied_spaces or 0
    if free_val == 0 and occ_val == 0:
        fig = go.Figure(
            data=[
                go.Pie(
                    labels=["No Prediction Yet"],
                    values=[1],
                    hole=0.45,
                    marker=dict(colors=["#1e293b"]),
                    textinfo="none",
                    hoverinfo="skip",
                )
            ]
        )
    else:
        fig = go.Figure(
            data=[
                go.Pie(
                    labels=["Free Spaces", "Occupied Spaces"],
                    values=[free_val, occ_val],
                    hole=0.0,
                    marker=dict(colors=["#22c55e", "#ef4444"], line=dict(color="#0f172a", width=2)),
                    textinfo="percent",
                    textfont=dict(color="#ffffff", size=14, family="Inter"),
                    sort=False,
                )
            ]
        )

    fig.update_layout(
        showlegend=True,
        legend=dict(
            orientation="v",
            yanchor="middle",
            y=0.5,
            xanchor="left",
            x=1.02,
            font=dict(color="#e2e8f0", size=12),
        ),
        margin=dict(l=6, r=6, t=6, b=6),
        height=195,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def render_confusion_matrix_plotly(cm: list[list[int]]) -> go.Figure:
    """Render an interactive dark-navy Plotly confusion matrix heatmap."""
    z = np.array(cm, dtype=int)
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=["Free", "Occupied"],
            y=["Free", "Occupied"],
            colorscale=[[0, "#0f172a"], [0.4, "#1d4ed8"], [1.0, "#60a5fa"]],
            text=z,
            texttemplate="<b>%{text}</b>",
            textfont=dict(size=16, color="#ffffff"),
            hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text="Confusion Matrix", x=0.5, font=dict(color="#f8fafc", size=14)),
        xaxis=dict(title="Predicted", color="#cbd5e1", side="bottom"),
        yaxis=dict(title="Actual", color="#cbd5e1", autorange="reversed"),
        height=230,
        margin=dict(l=20, r=20, t=38, b=30),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def resolve_rois_for_input(
    image_shape: tuple[int, int],
    source_filename: str | None,
    roi_mode: str,
    uploaded_roi_bytes: bytes | None,
    uploaded_roi_name: str | None,
    selected_preset: Path | None,
    grid_params: tuple[int, int, float, float],
    config: dict[str, Any],
) -> tuple[list[ParkingSpace], str]:
    """Resolve parking space coordinate masks from XML/JSON upload, auto-match, preset, or grid."""
    if roi_mode == "Upload ROI File (.xml / .json)" and uploaded_roi_bytes and uploaded_roi_name:
        suffix = Path(uploaded_roi_name).suffix.lower()
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded_roi_bytes)
            tmp_path = Path(tmp.name)
        try:
            spaces = load_parking_spaces(tmp_path, image_shape=image_shape)
            return spaces, f"Uploaded ROI ({uploaded_roi_name}, {len(spaces)} spaces)"
        finally:
            tmp_path.unlink(missing_ok=True)

    if roi_mode == "Auto-match PKLot XML" and source_filename:
        matched_xml = find_matching_xml_in_raw(source_filename, config)
        if matched_xml is not None:
            spaces = load_parking_spaces(matched_xml, image_shape=image_shape)
            return spaces, f"Matched PKLot XML ({matched_xml.name}, {len(spaces)} spaces)"

    if roi_mode == "Preset ROI Template" and selected_preset is not None:
        spaces = load_parking_spaces(selected_preset, image_shape=image_shape)
        return spaces, f"Preset ({selected_preset.name}, {len(spaces)} spaces)"

    rows, cols, margin_x, margin_y = grid_params
    spaces = create_grid_rois(
        image_shape=image_shape,
        rows=rows,
        cols=cols,
        margin_x=margin_x,
        margin_y=margin_y,
    )
    return spaces, f"Configurable Grid ({rows}x{cols} = {len(spaces)} spaces)"


def render_home_view(config: dict[str, Any]) -> None:
    model_path, metadata_path, eval_path = get_model_paths(config)
    model_ready = model_path.exists()
    model_meta = load_json(metadata_path) if metadata_path.exists() else {}
    eval_metrics = load_evaluation_metrics(eval_path)

    predictor: ParkingOccupancyPredictor | None = None
    if model_ready:
        try:
            predictor = load_predictor_cached(str(model_path), model_path.stat().st_mtime)
        except Exception as exc:
            st.error(f"Failed to load model from {model_path}: {exc}")
            model_ready = False

    left_col, center_col, right_col = st.columns([1.08, 2.32, 1.08], gap="medium")

    # ---------------- LEFT COLUMN ----------------
    with left_col:
        st.markdown('<div class="dash-card"><div class="card-title">📥 Input Source</div>', unsafe_allow_html=True)
        source_type = st.radio(
            "Input Mode",
            ["Image", "Video"],
            horizontal=True,
            label_visibility="collapsed",
        )

        uploaded_image = None
        uploaded_video = None
        if source_type == "Image":
            uploaded_image = st.file_uploader(
                "Drag & drop an image here",
                type=["jpg", "jpeg", "png", "bmp"],
                help="Upload a parking lot photo (PKLot or custom overhead image).",
            )
        else:
            uploaded_video = st.file_uploader(
                "Drag & drop a video here",
                type=["mp4", "avi", "mov", "mkv"],
                help="Upload a parking lot surveillance video for frame-by-frame analysis.",
            )

        st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
        roi_options = ["Auto-match PKLot XML", "Upload ROI File (.xml / .json)", "Preset ROI Template", "Quick Grid ROIs"]
        presets = list_roi_presets(config)
        default_roi_idx = 0
        roi_mode = st.selectbox("Parking Coordinate Mask (ROI)", roi_options, index=default_roi_idx)

        uploaded_roi = None
        selected_preset: Path | None = None
        grid_params = (2, 5, 0.08, 0.14)

        if roi_mode == "Upload ROI File (.xml / .json)":
            uploaded_roi = st.file_uploader("Upload ROI coordinates", type=["xml", "json"], key="roi_upload")
        elif roi_mode == "Preset ROI Template":
            if presets:
                preset_names = [p.name for p in presets]
                chosen_name = st.selectbox("Select ROI Preset", preset_names)
                selected_preset = presets[preset_names.index(chosen_name)]
            else:
                st.caption("No preset files in `data/roi_configs/`. Falling back to Grid ROIs.")
                roi_mode = "Quick Grid ROIs"

        if roi_mode == "Quick Grid ROIs":
            g1, g2 = st.columns(2)
            rows = int(g1.number_input("Rows", min_value=1, max_value=10, value=2))
            cols = int(g2.number_input("Cols", min_value=1, max_value=20, value=5))
            mx = float(st.slider("Horizontal Margin", 0.0, 0.30, 0.08, 0.02))
            my = float(st.slider("Vertical Margin", 0.0, 0.30, 0.14, 0.02))
            grid_params = (rows, cols, mx, my)

        view_mode = "Annotated Only"
        frame_skip = 5
        max_video_frames = 150
        if source_type == "Image":
            view_mode = st.radio("Display Mode", ["Annotated Only", "Original vs Annotated"], horizontal=True)
        else:
            frame_skip = int(st.slider("Video Frame Skip (classify every N frames)", 1, 30, 5))
            max_video_frames = int(st.slider("Max Video Frames to Process", 30, 600, 150, 30))

        st.markdown("</div>", unsafe_allow_html=True)

        # Model Status Card
        if model_ready:
            dims = model_meta.get("feature_dimensions", {})
            dim_str = f" | {dims.get('total_dim', '?')} dims" if dims else ""
            status_html = f"""
            <div class="dash-card">
                <div class="card-title">🤖 Model Status</div>
                <div class="status-box status-ok">
                    <span style="font-size:1.3rem;">✅</span>
                    <div>
                        <div style="font-weight:700; color:#86efac; font-size:0.9rem;">Model Loaded Successfully</div>
                        <div style="font-size:0.77rem; color:#cbd5e1;">LBP + HOG + Linear SVM{dim_str}</div>
                    </div>
                </div>
            </div>
            """
        else:
            status_html = """
            <div class="dash-card">
                <div class="card-title">🤖 Model Status</div>
                <div class="status-box status-warn">
                    <span style="font-size:1.3rem;">⚠️</span>
                    <div>
                        <div style="font-weight:700; color:#fcd34d; font-size:0.9rem;">Model Not Trained Yet</div>
                        <div style="font-size:0.77rem; color:#cbd5e1;">Run <code>python main.py train</code> with PKLot data</div>
                    </div>
                </div>
            </div>
            """
        st.markdown(status_html, unsafe_allow_html=True)

        # Quick Info Card
        st.markdown(
            """
            <div class="dash-card">
                <div class="card-title">💡 Quick Info</div>
                <div style="font-size:0.84rem; color:#cbd5e1; line-height:1.6;">
                    <div style="margin-bottom:6px; color:#94a3b8;">This system uses (Sujet 20):</div>
                    <div>• <strong style="color:#f8fafc;">LBP</strong> (Texture Features)</div>
                    <div>• <strong style="color:#f8fafc;">HOG</strong> (Gradient Features)</div>
                    <div>• <strong style="color:#f8fafc;">Linear SVM</strong> (Classification)</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ---------------- INFERENCE EXECUTION ----------------
    inference_result: dict[str, Any] | None = None
    video_result: dict[str, Any] | None = None
    roi_description = ""

    if source_type == "Image" and uploaded_image is not None:
        file_bytes = np.asarray(bytearray(uploaded_image.read()), dtype=np.uint8)
        bgr_img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        if bgr_img is not None:
            effective_roi_mode = roi_mode
            if roi_mode == "Auto-match PKLot XML" and find_matching_xml_in_raw(uploaded_image.name, config) is None:
                if presets:
                    effective_roi_mode = "Preset ROI Template"
                    selected_preset = presets[0]
                else:
                    effective_roi_mode = "Quick Grid ROIs"

            spaces, roi_description = resolve_rois_for_input(
                image_shape=bgr_img.shape[:2],
                source_filename=uploaded_image.name,
                roi_mode=effective_roi_mode,
                uploaded_roi_bytes=uploaded_roi.getvalue() if uploaded_roi else None,
                uploaded_roi_name=uploaded_roi.name if uploaded_roi else None,
                selected_preset=selected_preset,
                grid_params=grid_params,
                config=config,
            )

            if predictor is not None and spaces:
                inference_result = predictor.predict_image(bgr_img, spaces, draw_overlay_banner=False)
                inference_result["source_filename"] = uploaded_image.name
                st.session_state["last_prediction"] = inference_result
            else:
                inference_result = {
                    "original_image": bgr_img,
                    "annotated_image": None,
                    "total_spaces": len(spaces),
                    "free_spaces": None,
                    "occupied_spaces": None,
                    "occupancy_rate": None,
                    "per_space": [],
                }

    elif source_type == "Video" and uploaded_video is not None and predictor is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_video.name).suffix) as tmp_vid:
            tmp_vid.write(uploaded_video.getvalue())
            tmp_vid_path = Path(tmp_vid.name)

        cap_probe = cv2.VideoCapture(str(tmp_vid_path))
        ok_probe, first_frame = cap_probe.read()
        cap_probe.release()

        if ok_probe and first_frame is not None:
            effective_roi_mode = roi_mode
            if roi_mode == "Auto-match PKLot XML" and find_matching_xml_in_raw(uploaded_video.name, config) is None:
                effective_roi_mode = "Preset ROI Template" if presets else "Quick Grid ROIs"
                if presets and selected_preset is None:
                    selected_preset = presets[0]

            spaces, roi_description = resolve_rois_for_input(
                image_shape=first_frame.shape[:2],
                source_filename=uploaded_video.name,
                roi_mode=effective_roi_mode,
                uploaded_roi_bytes=uploaded_roi.getvalue() if uploaded_roi else None,
                uploaded_roi_name=uploaded_roi.name if uploaded_roi else None,
                selected_preset=selected_preset,
                grid_params=grid_params,
                config=config,
            )
            out_video_dir = resolve_path(config.get("paths", {}).get("predictions_dir", "outputs/predictions"))
            out_video_dir.mkdir(parents=True, exist_ok=True)
            out_video_path = out_video_dir / f"{Path(uploaded_video.name).stem}_annotated.mp4"

            with st.spinner("Processing video frames with LBP + HOG + Linear SVM..."):
                video_result = predictor.predict_video(
                    video_path=tmp_vid_path,
                    roi_source=spaces,
                    output_path=out_video_path,
                    frame_skip=frame_skip,
                    max_frames=max_video_frames,
                    draw_overlay_banner=True,
                )
        tmp_vid_path.unlink(missing_ok=True)

    # ---------------- CENTER COLUMN ----------------
    with center_col:
        st.markdown('<div class="dash-card"><div class="card-title">🖼️ Detection Results</div>', unsafe_allow_html=True)

        if source_type == "Image" and inference_result is not None:
            if roi_description:
                st.caption(f"ROI Mask: {roi_description}")
            orig_rgb = cv2.cvtColor(inference_result["original_image"], cv2.COLOR_BGR2RGB)
            if inference_result["annotated_image"] is not None:
                ann_rgb = cv2.cvtColor(inference_result["annotated_image"], cv2.COLOR_BGR2RGB)
                if view_mode == "Original vs Annotated":
                    c1, c2 = st.columns(2)
                    c1.image(orig_rgb, caption="Original Image", width="stretch")
                    c2.image(ann_rgb, caption="Detected Spaces (Green = Free, Red = Occupied)", width="stretch")
                else:
                    st.image(ann_rgb, width="stretch")
            else:
                st.image(orig_rgb, caption="Original Image (Train the SVM model to classify occupancy)", width="stretch")
                st.warning("No trained SVM model found. Train the model first (`python main.py train`) to classify spaces.")

        elif source_type == "Video" and video_result is not None:
            st.caption(
                f"ROI Mask: {roi_description} | Processed {video_result['frames_written']} frames "
                f"({video_result['frames_classified']} classified) in {video_result['processing_time_sec']}s "
                f"({video_result['effective_fps']} fps)"
            )
            out_file = Path(video_result["output_path"])
            if out_file.exists():
                video_bytes = out_file.read_bytes()
                st.video(video_bytes)
                st.download_button(
                    "⬇️ Download Annotated Video",
                    data=video_bytes,
                    file_name=out_file.name,
                    mime="video/mp4",
                )
            if video_result.get("frame_stats"):
                df_vid = pd.DataFrame(video_result["frame_stats"])
                st.line_chart(df_vid.set_index("frame")[["free_spaces", "occupied_spaces"]], height=170)

        else:
            st.markdown(
                """
                <div style="border: 1px dashed rgba(148,163,184,0.25); border-radius: 12px; padding: 54px 24px; text-align:center; background: rgba(15,23,42,0.5);">
                    <div style="font-size: 2.3rem; margin-bottom: 10px;">🚗 🅿️ 🚙</div>
                    <div style="font-size: 1.05rem; font-weight: 700; color: #f8fafc; margin-bottom: 6px;">
                        Upload a Parking Lot Image or Video
                    </div>
                    <div style="font-size: 0.86rem; color: #94a3b8; max-width: 480px; margin: 0 auto;">
                        Select an image or video on the left panel. Each parking space ROI will be cropped,
                        described with <strong>LBP + HOG</strong> features, and classified as
                        <span style="color:#4ade80; font-weight:600;">FREE</span> or
                        <span style="color:#f87171; font-weight:600;">OCCUPIED</span> by the Linear SVM.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("</div>", unsafe_allow_html=True)

        # Model Performance Card
        st.markdown('<div class="dash-card"><div class="card-title">🏆 Model Performance</div>', unsafe_allow_html=True)
        if eval_metrics is not None:
            acc_pct = eval_metrics["accuracy"] * 100.0
            prec_pct = eval_metrics["precision"] * 100.0
            rec_pct = eval_metrics["recall"] * 100.0
            f1_pct = eval_metrics["f1_score"] * 100.0

            st.markdown(
                f"""
                <div class="kpi-grid">
                    <div class="kpi-card">
                        <div class="kpi-dot" style="background: rgba(59,130,246,0.2); color:#60a5fa;">◎</div>
                        <div><div class="kpi-lbl">Accuracy</div><div class="kpi-val">{acc_pct:.1f}%</div></div>
                    </div>
                    <div class="kpi-card">
                        <div class="kpi-dot" style="background: rgba(34,197,94,0.2); color:#4ade80;">✓</div>
                        <div><div class="kpi-lbl">Precision</div><div class="kpi-val">{prec_pct:.1f}%</div></div>
                    </div>
                    <div class="kpi-card">
                        <div class="kpi-dot" style="background: rgba(168,85,247,0.2); color:#c084fc;">↻</div>
                        <div><div class="kpi-lbl">Recall</div><div class="kpi-val">{rec_pct:.1f}%</div></div>
                    </div>
                    <div class="kpi-card">
                        <div class="kpi-dot" style="background: rgba(245,158,11,0.2); color:#fbbf24;">★</div>
                        <div><div class="kpi-lbl">F1-Score</div><div class="kpi-val">{f1_pct:.1f}%</div></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            cm = eval_metrics.get("confusion_matrix")
            if cm:
                st.plotly_chart(render_confusion_matrix_plotly(cm), width="stretch", config={"displayModeBar": False})
        else:
            st.info(
                "No evaluation metrics available yet. Run `python main.py train` after placing the PKLot dataset in `data/raw/` "
                "to populate real Accuracy, Precision, Recall, F1-Score, and Confusion Matrix results."
            )
        st.markdown("</div>", unsafe_allow_html=True)

    # ---------------- RIGHT COLUMN ----------------
    active_stats: dict[str, Any] = {}
    if inference_result is not None and inference_result.get("free_spaces") is not None:
        active_stats = inference_result
    elif video_result is not None and video_result.get("last_frame_stats"):
        active_stats = video_result["last_frame_stats"]

    total_sp = active_stats.get("total_spaces")
    free_sp = active_stats.get("free_spaces")
    occ_sp = active_stats.get("occupied_spaces")
    occ_rate = active_stats.get("occupancy_rate")

    with right_col:
        st.markdown('<div class="dash-card"><div class="card-title">📊 Parking Summary</div>', unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="stat-tile stat-blue">
                <div class="stat-icon" style="background: rgba(59,130,246,0.25); color:#60a5fa;">🚗</div>
                <div>
                    <div class="stat-label">Total Spaces</div>
                    <div class="stat-value">{total_sp if total_sp is not None else '--'}</div>
                </div>
            </div>
            <div class="stat-tile stat-green">
                <div class="stat-icon" style="background: rgba(34,197,94,0.25); color:#4ade80;">●</div>
                <div>
                    <div class="stat-label">Free Spaces</div>
                    <div class="stat-value">{free_sp if free_sp is not None else '--'}</div>
                </div>
            </div>
            <div class="stat-tile stat-red">
                <div class="stat-icon" style="background: rgba(239,68,68,0.25); color:#f87171;">●</div>
                <div>
                    <div class="stat-label">Occupied Spaces</div>
                    <div class="stat-value">{occ_sp if occ_sp is not None else '--'}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(render_occupancy_ring(occ_rate), unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

        # Parking Spaces Overview Card
        st.markdown('<div class="dash-card"><div class="card-title">🥧 Parking Spaces Overview</div>', unsafe_allow_html=True)
        st.plotly_chart(
            render_overview_donut(free_sp, occ_sp),
            width="stretch",
            config={"displayModeBar": False},
        )
        if occ_rate is not None:
            pill_bg = "rgba(22, 101, 52, 0.28)" if occ_rate < 80 else "rgba(153, 27, 27, 0.35)"
            pill_border = "rgba(34, 197, 94, 0.38)" if occ_rate < 80 else "rgba(239, 68, 68, 0.45)"
            pill_icon = "✅" if occ_rate < 80 else "🚨"
            st.markdown(
                f"""
                <div class="occ-pill" style="background:{pill_bg}; border: 1px solid {pill_border}; color:#e2e8f0;">
                    <span>{pill_icon}</span>
                    <span>Parking is {occ_rate:.1f}% occupied</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="occ-pill" style="background:rgba(30,41,59,0.5); border:1px solid rgba(148,163,184,0.18); color:#94a3b8;">
                    <span>Awaiting image or video input</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)


def render_about_view(config: dict[str, Any]) -> None:
    dims = get_feature_dimensions(config)
    st.markdown('<div class="dash-card">', unsafe_allow_html=True)
    st.subheader("🎓 Sujet 20 — Parking Space Occupancy Detection (Image / Vidéo)")
    st.write(
        "This application implements the complete classical Computer Vision & Machine Learning pipeline "
        "specified in **Cahiers_de_Charges_Pipelines_Complets.docx (Page 7–8, Sujet 20)**."
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.info("**1. Preprocessing**\n\nFixed coordinate masks (PKLot XML / JSON ROIs) crop each parking stall, resize to canonical patches, and normalize illumination with CLAHE.")
    c2.info(f"**2. Feature Extraction**\n\nExtracts spatial **LBP** texture histograms ({dims['lbp_dim']} dims) + **HOG** gradient descriptors ({dims['hog_dim']} dims) = **{dims['total_dim']} features**.")
    c3.info("**3. Linear SVM Training**\n\nTrains a lightweight `StandardScaler + LinearSVC` classifier on **FREE (0)** vs **OCCUPIED (1)** crops with sequence-grouped splitting to prevent data leakage.")
    c4.info("**4. Inference & UI**\n\nDraws **green** (FREE) and **red** (OCCUPIED) rectangles on images & video frames and computes live occupancy statistics.")
    st.markdown("</div>", unsafe_allow_html=True)


def render_results_view(config: dict[str, Any]) -> None:
    _, metadata_path, eval_path = get_model_paths(config)
    eval_metrics = load_evaluation_metrics(eval_path)
    model_meta = load_json(metadata_path) if metadata_path.exists() else None

    st.markdown('<div class="dash-card">', unsafe_allow_html=True)
    st.subheader("📊 Detailed Evaluation Results")

    if eval_metrics is None:
        st.warning("No evaluation report found at `outputs/evaluation/evaluation_metrics.json`. Train and evaluate the model first.")
        st.markdown("</div>", unsafe_allow_html=True)
        return

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Accuracy", f"{eval_metrics['accuracy']*100:.2f}%")
    c2.metric("Precision", f"{eval_metrics['precision']*100:.2f}%")
    c3.metric("Recall", f"{eval_metrics['recall']*100:.2f}%")
    c4.metric("F1-Score", f"{eval_metrics['f1_score']*100:.2f}%")
    roc = eval_metrics.get("roc_auc")
    c5.metric("ROC-AUC", f"{roc:.4f}" if roc is not None else "N/A")

    if model_meta:
        st.caption(
            f"Split strategy: `{model_meta.get('split_strategy')}` | "
            f"Train samples: `{model_meta.get('train_samples')}` | "
            f"Test samples: `{model_meta.get('test_samples')}` | "
            f"Fit duration: `{model_meta.get('fit_duration_sec')}s`"
        )

    p1, p2 = st.columns(2)
    cm_img = eval_metrics.get("plots", {}).get("confusion_matrix")
    sum_img = eval_metrics.get("plots", {}).get("metrics_summary")
    if cm_img and Path(cm_img).exists():
        p1.image(cm_img, caption="Confusion Matrix", width="stretch")
    if sum_img and Path(sum_img).exists():
        p2.image(sum_img, caption="Classification Metrics Summary", width="stretch")

    breakdown = eval_metrics.get("condition_breakdown") or []
    if breakdown:
        st.subheader("🌦️ Performance by Weather / Parking Lot")
        st.dataframe(pd.DataFrame(breakdown), width="stretch")

    if st.session_state.get("last_prediction") and st.session_state["last_prediction"].get("per_space"):
        st.subheader("🅿️ Last Image Per-Space Predictions")
        st.dataframe(pd.DataFrame(st.session_state["last_prediction"]["per_space"]), width="stretch")

    st.markdown("</div>", unsafe_allow_html=True)


def render_settings_view(config: dict[str, Any]) -> None:
    st.markdown('<div class="dash-card">', unsafe_allow_html=True)
    st.subheader("⚙️ Pipeline Configuration & Dataset Inspection")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Active `config.yaml` Parameters**")
        st.json(
            {
                "preprocessing": config.get("preprocessing", {}),
                "features": config.get("features", {}),
                "model": config.get("model", {}),
                "feature_dimensions": get_feature_dimensions(config),
            }
        )
    with c2:
        st.markdown("**PKLot Dataset Status (`data/raw`)**")
        try:
            info = inspect_dataset(config.get("paths", {}).get("raw_data_dir", "data/raw"))
            st.json(info.to_dict())
        except DatasetNotFoundError as exc:
            st.warning(str(exc))

        st.markdown("**Generate & Save a Custom Grid ROI JSON**")
        with st.form("grid_roi_form"):
            name = st.text_input("Preset Name", value="custom_grid_10")
            img_w = int(st.number_input("Reference Width", 320, 3840, 1280))
            img_h = int(st.number_input("Reference Height", 240, 2160, 720))
            rows = int(st.number_input("Rows", 1, 12, 2))
            cols = int(st.number_input("Columns", 1, 24, 5))
            if st.form_submit_button("Save ROI Preset"):
                spaces = create_grid_rois((img_h, img_w), rows=rows, cols=cols)
                out_dir = resolve_path(config.get("paths", {}).get("roi_configs_dir", "data/roi_configs"))
                saved = save_roi_json(spaces, out_dir / f"{name}.json", image_size=(img_w, img_h), name=name)
                st.success(f"Saved {len(spaces)} spaces to {saved}")

    st.markdown("</div>", unsafe_allow_html=True)


def main() -> None:
    inject_custom_css()
    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "Home"

    config = load_config("config.yaml")
    active_page = render_header(st.session_state["active_page"])

    if active_page == "Home":
        render_home_view(config)
    elif active_page == "About":
        render_about_view(config)
    elif active_page == "Results":
        render_results_view(config)
    elif active_page == "Settings":
        render_settings_view(config)


if __name__ == "__main__":
    main()
