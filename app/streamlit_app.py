"""Streamlit Dashboard for Smart Parking Space Occupancy Detection (Sujet 20)."""

from __future__ import annotations

import base64
import re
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
    """Apply dark-navy modern dashboard theme matching the UI design reference."""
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
            padding-top: 1.0rem;
            padding-bottom: 1.5rem;
            max-width: 1500px;
        }

        /* Style native st.container(border=True, key="card_*") wrappers as dark-navy cards */
        div[class*="st-key-card_"] {
            background: linear-gradient(180deg, rgba(22, 33, 58, 0.92) 0%, rgba(15, 23, 42, 0.96) 100%) !important;
            border: 1px solid rgba(148, 163, 184, 0.16) !important;
            border-radius: 14px !important;
            padding: 14px 16px !important;
            box-shadow: 0 10px 28px rgba(2, 6, 23, 0.45) !important;
            margin-bottom: 12px !important;
            transition: border-color 0.2s ease !important;
        }
        div[class*="st-key-card_"]:hover {
            border-color: rgba(59, 130, 246, 0.36) !important;
        }

        .card-title {
            font-size: 0.96rem;
            font-weight: 700;
            color: #f8fafc;
            display: flex;
            align-items: center;
            gap: 8px;
            margin-bottom: 8px;
            letter-spacing: -0.01em;
        }

        /* Brand Header */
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
            font-size: 1.22rem;
            font-weight: 700;
            color: #3b82f6;
            margin: 0;
        }

        /* Primary vs Secondary buttons (Nav pills + actions) */
        button[data-testid="stBaseButton-primary"] {
            background: linear-gradient(135deg, #2563eb, #1d4ed8) !important;
            color: #ffffff !important;
            border: 1px solid rgba(96, 165, 250, 0.45) !important;
            border-radius: 10px !important;
            font-weight: 600 !important;
            box-shadow: 0 4px 14px rgba(37, 99, 235, 0.32) !important;
        }
        button[data-testid="stBaseButton-primary"]:hover {
            background: linear-gradient(135deg, #3b82f6, #2563eb) !important;
        }
        button[data-testid="stBaseButton-secondary"] {
            background: rgba(15, 23, 42, 0.82) !important;
            color: #cbd5e1 !important;
            border: 1px solid rgba(148, 163, 184, 0.18) !important;
            border-radius: 10px !important;
            font-weight: 500 !important;
        }
        button[data-testid="stBaseButton-secondary"]:hover {
            background: rgba(30, 41, 59, 0.95) !important;
            color: #ffffff !important;
            border-color: rgba(59, 130, 246, 0.45) !important;
        }

        /* Summary Stat Tiles */
        .stat-tile {
            border-radius: 12px;
            padding: 11px 14px;
            display: flex;
            align-items: center;
            gap: 13px;
            margin-bottom: 9px;
            border: 1px solid rgba(148, 163, 184, 0.12);
            transition: transform 0.18s ease;
        }
        .stat-tile:hover { transform: translateY(-1px); }
        .stat-blue { background: linear-gradient(135deg, rgba(30, 58, 138, 0.58), rgba(15, 23, 42, 0.88)); border-color: rgba(59, 130, 246, 0.32); }
        .stat-green { background: linear-gradient(135deg, rgba(20, 83, 45, 0.58), rgba(15, 23, 42, 0.88)); border-color: rgba(34, 197, 94, 0.32); }
        .stat-red { background: linear-gradient(135deg, rgba(127, 29, 29, 0.58), rgba(15, 23, 42, 0.88)); border-color: rgba(239, 68, 68, 0.32); }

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
            margin-bottom: 10px;
        }
        .kpi-card {
            background: rgba(15, 23, 42, 0.75);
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
            padding: 9px 12px;
            font-size: 0.84rem;
            font-weight: 600;
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 8px;
            margin-top: 6px;
        }

        /* File uploader styling */
        div[data-testid="stFileUploader"] section {
            background-color: rgba(15, 23, 42, 0.65);
            border: 1.5px dashed rgba(59, 130, 246, 0.4);
            border-radius: 12px;
        }
        .stSelectbox label, .stRadio label, .stSlider label, .stNumberInput label {
            color: #cbd5e1 !important;
            font-size: 0.83rem !important;
        }

        /* Embedded image frame */
        .img-frame {
            border-radius: 10px;
            overflow: hidden;
            border: 1px solid rgba(148, 163, 184, 0.16);
            background: #090f1d;
        }
        .img-frame img {
            width: 100%;
            height: auto;
            display: block;
        }
        .img-caption {
            font-size: 0.78rem;
            color: #94a3b8;
            padding: 6px 10px;
            background: rgba(15, 23, 42, 0.85);
            text-align: center;
        }

        @media (max-width: 900px) {
            .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def bgr_to_data_uri(bgr_image: np.ndarray, quality: int = 92) -> str:
    """Encode an OpenCV BGR image directly into a browser-safe base64 JPEG data URI."""
    ok, buf = cv2.imencode(".jpg", bgr_image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise ValueError("Failed to encode image to JPEG.")
    encoded = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def render_image_box(bgr_image: np.ndarray, caption: str | None = None) -> None:
    """Render an image reliably inside its card using an inline data URI."""
    uri = bgr_to_data_uri(bgr_image)
    cap_html = f'<div class="img-caption">{caption}</div>' if caption else ""
    st.markdown(
        f'<div class="img-frame"><img src="{uri}" alt="{caption or "Detection Result"}"/>{cap_html}</div>',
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


def find_sample_pklot_images(config: dict[str, Any]) -> dict[str, Path]:
    """Return up to one real sample image per PKLot camera (PUCPR, UFPR04, UFPR05) in O(1) time."""
    raw_dir = resolve_path(config.get("paths", {}).get("raw_data_dir", "data/raw"))
    samples: dict[str, Path] = {}
    if not raw_dir.exists():
        return samples
    for base in [raw_dir, raw_dir / "PKLot", raw_dir / "PKLot" / "PKLot"]:
        if not base.exists():
            continue
        for lot in ("PUCPR", "UFPR04", "UFPR05"):
            if lot in samples:
                continue
            lot_dir = base / lot
            if not lot_dir.exists():
                continue
            for xml_path in lot_dir.rglob("*.xml"):
                img_path = xml_path.with_suffix(".jpg")
                if img_path.exists():
                    samples[lot] = img_path
                    break
    return samples


def find_matching_xml_in_raw(image_name: str, config: dict[str, Any]) -> Path | None:
    """Fast lookup for a PKLot XML file matching a timestamped PKLot filename."""
    raw_dir = resolve_path(config.get("paths", {}).get("raw_data_dir", "data/raw"))
    if not raw_dir.exists():
        return None
    stem = Path(image_name).stem
    # PKLot images follow YYYY-MM-DD_HH_MM_SS; avoid scanning 700k+ files for custom names
    date_match = re.match(r"^(\d{4}-\d{2}-\d{2})_", stem)
    if not date_match:
        return None
    date_str = date_match.group(1)
    for base in [raw_dir, raw_dir / "PKLot", raw_dir / "PKLot" / "PKLot"]:
        if not base.exists():
            continue
        for lot_dir in base.iterdir():
            if not lot_dir.is_dir():
                continue
            for weather in ("Sunny", "Cloudy", "Rainy"):
                candidate = lot_dir / weather / date_str / f"{stem}.xml"
                if candidate.exists():
                    return candidate
    return None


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

    st.markdown("<hr style='border-color: rgba(148,163,184,0.12); margin: 8px 0 14px 0;'>", unsafe_allow_html=True)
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
    <div style="display:flex; align-items:center; gap:14px; padding: 4px 2px;">
        <svg width="74" height="74" viewBox="0 0 78 78">
            <circle cx="39" cy="39" r="{radius}" fill="none" stroke="rgba(148,163,184,0.18)" stroke-width="8"/>
            <circle cx="39" cy="39" r="{radius}" fill="none" stroke="{ring_color}" stroke-width="8"
                    stroke-linecap="round" stroke-dasharray="{circumference:.2f}" stroke-dashoffset="{dash_offset:.2f}"
                    transform="rotate(-90 39 39)"/>
            <text x="39" y="44" text-anchor="middle" fill="#f8fafc" font-size="14" font-weight="800">{label}</text>
        </svg>
        <div>
            <div style="font-size:0.80rem; color:#94a3b8; font-weight:500;">Occupancy Rate</div>
            <div style="font-size:1.5rem; color:#ffffff; font-weight:800;">{f'{pct:.1f}%' if rate is not None else '--'}</div>
        </div>
    </div>
    """


def render_overview_donut(free_spaces: int | None, occupied_spaces: int | None) -> go.Figure:
    """Create Plotly pie chart matching the Parking Spaces Overview card."""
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
                    textfont=dict(color="#ffffff", size=13, family="Inter"),
                    sort=False,
                )
            ]
        )

    fig.update_layout(
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.04,
            xanchor="center",
            x=0.5,
            font=dict(color="#e2e8f0", size=11),
        ),
        margin=dict(l=4, r=4, t=4, b=28),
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
        height=225,
        margin=dict(l=18, r=18, t=36, b=26),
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
    grid_params: dict[str, Any],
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

    spaces = create_grid_rois(
        image_shape=image_shape,
        rows=int(grid_params.get("rows", 2)),
        cols=int(grid_params.get("cols", 5)),
        row_gap=float(grid_params.get("row_gap", 0.12)),
        col_gap=float(grid_params.get("col_gap", 0.01)),
        margin_left=float(grid_params.get("margin_left", 0.06)),
        margin_right=float(grid_params.get("margin_right", 0.06)),
        margin_top=float(grid_params.get("margin_top", 0.12)),
        margin_bottom=float(grid_params.get("margin_bottom", 0.12)),
        inset_ratio=float(grid_params.get("inset_ratio", 0.12)),
    )
    return spaces, f"Grid ROIs ({grid_params.get('rows', 2)}x{grid_params.get('cols', 5)} = {len(spaces)} spaces)"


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

    if "input_mode" not in st.session_state:
        st.session_state["input_mode"] = "Image"

    left_col, center_col, right_col = st.columns([1.08, 2.32, 1.08], gap="medium")

    # ---------------- LEFT COLUMN ----------------
    with left_col:
        with st.container(border=True, key="card_input"):
            st.markdown('<div class="card-title">📥 Input Source</div>', unsafe_allow_html=True)
            t1, t2 = st.columns(2)
            with t1:
                if st.button(
                    "🖼️ Image",
                    key="btn_mode_img",
                    type="primary" if st.session_state["input_mode"] == "Image" else "secondary",
                    width="stretch",
                ):
                    st.session_state["input_mode"] = "Image"
                    st.rerun()
            with t2:
                if st.button(
                    "🎬 Video",
                    key="btn_mode_vid",
                    type="primary" if st.session_state["input_mode"] == "Video" else "secondary",
                    width="stretch",
                ):
                    st.session_state["input_mode"] = "Video"
                    st.rerun()

            source_type = st.session_state["input_mode"]
            uploaded_image = None
            uploaded_video = None
            sample_image_path: Path | None = None
            if source_type == "Image":
                uploaded_image = st.file_uploader(
                    "Drag & drop an image here",
                    type=["jpg", "jpeg", "png", "bmp"],
                    help="Upload a parking lot photo (PKLot or custom overhead image).",
                )
                pklot_samples = find_sample_pklot_images(config)
                if pklot_samples and uploaded_image is None:
                    sample_choices = ["None"] + [f"PKLot Sample ({lot})" for lot in pklot_samples]
                    chosen_sample = st.selectbox("Or try a real PKLot image", sample_choices, index=0)
                    if chosen_sample != "None":
                        lot_key = chosen_sample.replace("PKLot Sample (", "").rstrip(")")
                        sample_image_path = pklot_samples[lot_key]
            else:
                uploaded_video = st.file_uploader(
                    "Drag & drop a video here",
                    type=["mp4", "avi", "mov", "mkv"],
                    help="Upload a parking lot surveillance video for frame-by-frame analysis.",
                )

            roi_options = [
                "Auto-match PKLot XML",
                "Preset ROI Template",
                "Upload ROI File (.xml / .json)",
                "Quick Grid ROIs",
            ]
            presets = list_roi_presets(config)
            roi_mode = st.selectbox("Parking Coordinate Mask (ROI)", roi_options, index=0)

            uploaded_roi = None
            selected_preset: Path | None = None
            grid_params: dict[str, Any] = {
                "rows": 2,
                "cols": 10,
                "margin_left": 0.05,
                "margin_right": 0.05,
                "margin_top": 0.12,
                "margin_bottom": 0.12,
                "row_gap": 0.12,
                "col_gap": 0.01,
                "inset_ratio": 0.14,
            }

            if roi_mode == "Upload ROI File (.xml / .json)":
                uploaded_roi = st.file_uploader("Upload ROI coordinates", type=["xml", "json"], key="roi_upload")
            elif roi_mode == "Preset ROI Template":
                if presets:
                    preset_names = [p.name for p in presets]
                    chosen_name = st.selectbox("Select ROI Preset", preset_names)
                    selected_preset = presets[preset_names.index(chosen_name)]
                else:
                    st.caption("No preset files in `data/roi_configs/`. Using Grid ROIs.")
                    roi_mode = "Quick Grid ROIs"

            active_img_name = (
                uploaded_image.name
                if uploaded_image is not None
                else (sample_image_path.name if sample_image_path is not None else None)
            )
            has_matched_xml = (
                active_img_name is not None and find_matching_xml_in_raw(active_img_name, config) is not None
            )
            show_grid_controls = roi_mode == "Quick Grid ROIs" or (
                roi_mode == "Auto-match PKLot XML" and active_img_name is not None and not has_matched_xml
            )

            if roi_mode == "Auto-match PKLot XML" and active_img_name is not None and not has_matched_xml:
                st.warning(
                    "No PKLot XML matches this filename. Align the Grid ROIs so each box fits **inside 1 stall** "
                    "(avoid crossing painted yellow/white lines), or raise the threshold below."
                )

            if show_grid_controls:
                g1, g2 = st.columns(2)
                grid_params["rows"] = int(g1.number_input("Rows", min_value=1, max_value=12, value=2))
                grid_params["cols"] = int(g2.number_input("Cols", min_value=1, max_value=30, value=10))
                grid_params["inset_ratio"] = float(
                    st.slider(
                        "Box Inset % (trim painted lines)",
                        min_value=0.0,
                        max_value=0.30,
                        value=0.14,
                        step=0.02,
                    )
                )
                with st.expander("Fine-tune Grid Margins & Gaps", expanded=False):
                    m1, m2 = st.columns(2)
                    grid_params["margin_left"] = float(m1.slider("Left Margin", 0.0, 0.40, 0.05, 0.01))
                    grid_params["margin_right"] = float(m2.slider("Right Margin", 0.0, 0.40, 0.05, 0.01))
                    m3, m4 = st.columns(2)
                    grid_params["margin_top"] = float(m3.slider("Top Margin", 0.0, 0.40, 0.12, 0.01))
                    grid_params["margin_bottom"] = float(m4.slider("Bottom Margin", 0.0, 0.40, 0.12, 0.01))
                    grid_params["row_gap"] = float(st.slider("Row Gap", 0.0, 0.35, 0.12, 0.01))
                    grid_params["col_gap"] = float(st.slider("Col Gap", 0.0, 0.10, 0.01, 0.005))

            default_thr = 0.72 if show_grid_controls else 0.50
            occupied_threshold = float(
                st.slider(
                    "Occupied Threshold (P >= thr)",
                    min_value=0.30,
                    max_value=0.95,
                    value=default_thr,
                    step=0.05,
                    help="0.50 is optimal for PKLot XMLs. Raise to 0.70-0.85 for custom images with asphalt cracks or shadows.",
                )
            )

            view_mode = "Annotated Only"
            frame_skip = 5
            max_video_frames = 150
            if source_type == "Image":
                view_mode = st.radio("Display Mode", ["Annotated Only", "Original vs Annotated"], horizontal=True)
            else:
                frame_skip = int(st.slider("Video Frame Skip (classify every N frames)", 1, 30, 5))
                max_video_frames = int(st.slider("Max Video Frames to Process", 30, 600, 150, 30))

        # Model Status Card
        with st.container(border=True, key="card_model_status"):
            st.markdown('<div class="card-title">🤖 Model Status</div>', unsafe_allow_html=True)
            if model_ready:
                dims = model_meta.get("feature_dimensions", {})
                dim_str = f" | {dims.get('total_dim', '?')} dims" if dims else ""
                st.markdown(
                    f"""
                    <div class="status-box status-ok">
                        <span style="font-size:1.25rem;">✅</span>
                        <div>
                            <div style="font-weight:700; color:#86efac; font-size:0.89rem;">Model Loaded Successfully</div>
                            <div style="font-size:0.76rem; color:#cbd5e1;">LBP + HOG + Linear SVM{dim_str}</div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    """
                    <div class="status-box status-warn">
                        <span style="font-size:1.25rem;">⚠️</span>
                        <div>
                            <div style="font-weight:700; color:#fcd34d; font-size:0.89rem;">Model Not Trained Yet</div>
                            <div style="font-size:0.76rem; color:#cbd5e1;">Run <code>python main.py train</code> with PKLot data</div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        # Quick Info Card
        with st.container(border=True, key="card_quick_info"):
            st.markdown('<div class="card-title">💡 Quick Info</div>', unsafe_allow_html=True)
            st.markdown(
                """
                <div style="font-size:0.83rem; color:#cbd5e1; line-height:1.65;">
                    <div style="margin-bottom:4px; color:#94a3b8;">This system uses (Sujet 20):</div>
                    <div>• <strong style="color:#f8fafc;">LBP</strong> (Texture Features)</div>
                    <div>• <strong style="color:#f8fafc;">HOG</strong> (Gradient Features)</div>
                    <div>• <strong style="color:#f8fafc;">Linear SVM</strong> (Classification)</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # ---------------- INFERENCE EXECUTION ----------------
    inference_result: dict[str, Any] | None = None
    video_result: dict[str, Any] | None = None
    roi_description = ""

    if source_type == "Image" and (uploaded_image is not None or sample_image_path is not None):
        if uploaded_image is not None:
            file_bytes = np.asarray(bytearray(uploaded_image.getvalue()), dtype=np.uint8)
            bgr_img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            src_name = uploaded_image.name
        else:
            assert sample_image_path is not None
            raw_bytes = np.fromfile(str(sample_image_path), dtype=np.uint8)
            bgr_img = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
            src_name = sample_image_path.name

        if bgr_img is not None:
            effective_roi_mode = roi_mode
            if roi_mode == "Auto-match PKLot XML" and find_matching_xml_in_raw(src_name, config) is None:
                effective_roi_mode = "Quick Grid ROIs"

            spaces, roi_description = resolve_rois_for_input(
                image_shape=bgr_img.shape[:2],
                source_filename=src_name,
                roi_mode=effective_roi_mode,
                uploaded_roi_bytes=uploaded_roi.getvalue() if uploaded_roi else None,
                uploaded_roi_name=uploaded_roi.name if uploaded_roi else None,
                selected_preset=selected_preset,
                grid_params=grid_params,
                config=config,
            )

            if predictor is not None and spaces:
                inference_result = predictor.predict_image(
                    bgr_img,
                    spaces,
                    draw_overlay_banner=False,
                    occupied_threshold=occupied_threshold,
                )
                inference_result["source_filename"] = src_name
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
                effective_roi_mode = "Quick Grid ROIs"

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
        with st.container(border=True, key="card_detection"):
            st.markdown('<div class="card-title">🖼️ Detection Results</div>', unsafe_allow_html=True)

            if source_type == "Image" and inference_result is not None:
                if roi_description:
                    st.caption(f"ROI Mask: {roi_description}")
                if inference_result["annotated_image"] is not None:
                    if view_mode == "Original vs Annotated":
                        c1, c2 = st.columns(2)
                        with c1:
                            render_image_box(inference_result["original_image"], "Original Image")
                        with c2:
                            render_image_box(
                                inference_result["annotated_image"],
                                "Detected Spaces (Green = Free, Red = Occupied)",
                            )
                    else:
                        render_image_box(inference_result["annotated_image"])
                else:
                    render_image_box(inference_result["original_image"], "Original Image")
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

        # Model Performance Card
        with st.container(border=True, key="card_performance"):
            st.markdown('<div class="card-title">🏆 Model Performance</div>', unsafe_allow_html=True)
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
                    st.plotly_chart(
                        render_confusion_matrix_plotly(cm),
                        width="stretch",
                        config={"displayModeBar": False},
                    )
            else:
                st.info(
                    "No evaluation metrics available yet. Run `python main.py train` after placing the PKLot dataset in `data/raw/` "
                    "to populate real Accuracy, Precision, Recall, F1-Score, and Confusion Matrix results."
                )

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
        with st.container(border=True, key="card_summary"):
            st.markdown('<div class="card-title">📊 Parking Summary</div>', unsafe_allow_html=True)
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

        with st.container(border=True, key="card_overview"):
            st.markdown('<div class="card-title">🥧 Parking Spaces Overview</div>', unsafe_allow_html=True)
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


def render_about_view(config: dict[str, Any]) -> None:
    dims = get_feature_dimensions(config)
    with st.container(border=True, key="card_about"):
        st.subheader("🎓 Sujet 20 — Parking Space Occupancy Detection (Image / Vidéo)")
        st.write(
            "This application implements the complete classical Computer Vision & Machine Learning pipeline "
            "specified in **Cahiers_de_Charges_Pipelines_Complets.docx (Page 7–8, Sujet 20)**."
        )
        c1, c2, c3, c4 = st.columns(4)
        c1.info(
            "**1. Preprocessing**\n\nFixed coordinate masks (PKLot XML / JSON ROIs) crop each parking stall, "
            "resize to canonical patches, and normalize illumination with CLAHE."
        )
        c2.info(
            f"**2. Feature Extraction**\n\nExtracts spatial **LBP** texture histograms ({dims['lbp_dim']} dims) "
            f"+ **HOG** gradient descriptors ({dims['hog_dim']} dims) = **{dims['total_dim']} features**."
        )
        c3.info(
            "**3. Linear SVM Training**\n\nTrains a lightweight `StandardScaler + LinearSVC` classifier on "
            "**FREE (0)** vs **OCCUPIED (1)** crops with sequence-grouped splitting to prevent data leakage."
        )
        c4.info(
            "**4. Inference & UI**\n\nDraws **green** (FREE) and **red** (OCCUPIED) rectangles on images & video "
            "frames and computes live occupancy statistics."
        )


def render_results_view(config: dict[str, Any]) -> None:
    _, metadata_path, eval_path = get_model_paths(config)
    eval_metrics = load_evaluation_metrics(eval_path)
    model_meta = load_json(metadata_path) if metadata_path.exists() else None

    with st.container(border=True, key="card_results"):
        st.subheader("📊 Detailed Evaluation Results")

        if eval_metrics is None:
            st.warning("No evaluation report found at `outputs/evaluation/evaluation_metrics.json`. Train and evaluate the model first.")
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
            cm_bgr = cv2.imread(str(cm_img))
            if cm_bgr is not None:
                with p1:
                    render_image_box(cm_bgr, "Confusion Matrix")
        if sum_img and Path(sum_img).exists():
            sum_bgr = cv2.imread(str(sum_img))
            if sum_bgr is not None:
                with p2:
                    render_image_box(sum_bgr, "Classification Metrics Summary")

        breakdown = eval_metrics.get("condition_breakdown") or []
        if breakdown:
            st.subheader("🌦️ Performance by Weather / Parking Lot")
            st.dataframe(pd.DataFrame(breakdown), width="stretch")

        if st.session_state.get("last_prediction") and st.session_state["last_prediction"].get("per_space"):
            st.subheader("🅿️ Last Image Per-Space Predictions")
            st.dataframe(pd.DataFrame(st.session_state["last_prediction"]["per_space"]), width="stretch")


def render_settings_view(config: dict[str, Any]) -> None:
    with st.container(border=True, key="card_settings"):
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
            if st.button("Scan Dataset Folder (`data/raw`)", key="btn_scan_ds"):
                try:
                    info = inspect_dataset(config.get("paths", {}).get("raw_data_dir", "data/raw"))
                    st.json(info.to_dict())
                except DatasetNotFoundError as exc:
                    st.warning(str(exc))
            else:
                st.caption("Click 'Scan Dataset Folder' to inspect `data/raw` layout and file counts.")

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
