"""Main Streamlit application for NEUROVISION AI (3D Brain + XAI + Offline RAG).

Integrates:
    - Futuristic animated 3D human brain landing page & dashboard accent
    - Dark navy, electric blue & white glassmorphism medical UI
    - Safe local PBKDF2-SHA256 authentication (Login / Sign Up)
    - Real frozen EfficientNetB0 inference (unchanged checkpoint)
    - Real Grad-CAM attention visualization (unchanged heatmap.py)
    - Structured 7-field AI-Assisted Radiologist Review Summary
    - Human-in-the-loop review flagging workflow
    - Offline grounded RAG Brain Knowledge Assistant (MiniLM + FAISS + LangChain)
    - ReportLab preliminary PDF reports with structured review summary
    - Per-user Analysis History & read-only Model Benchmarks
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

import heatmap as heatmap_module
import model as model_module
import preprocessing
import report as report_module
from components import (
    auth,
    brain_3d,
    history_store,
    rag_assistant,
    result_summary,
    ui_components,
)

PROJECT_ROOT = Path(__file__).resolve().parent
CHECKPOINT_PATH = PROJECT_ROOT / "models" / "efficientnet_b0_baseline_best.keras"
TRAINING_HISTORY_PATH = PROJECT_ROOT / "models" / "baseline_training_history.json"
TRAINING_CURVES_PATH = PROJECT_ROOT / "screenshots" / "baseline_training_curves.png"
TEST_METRICS_PATH = PROJECT_ROOT / "reports" / "test_evaluation_metrics.json"
CONFUSION_MATRIX_PATH = PROJECT_ROOT / "screenshots" / "test_confusion_matrix.png"


@st.cache_resource(show_spinner=False)
def get_loaded_model(checkpoint_path: str) -> Any:
    """Load and cache the existing trained EfficientNetB0 checkpoint read-only."""
    return model_module.load_trained_model(Path(checkpoint_path))


@st.cache_resource(show_spinner=False)
def get_cached_rag() -> rag_assistant.LocalBrainRAG:
    """Build/load and cache the local FAISS + MiniLM RAG assistant."""
    return rag_assistant.get_rag_assistant()


@st.cache_data(show_spinner=False)
def _load_json_cached(path_str: str, mtime: float) -> dict[str, Any] | None:
    """Cache read-only JSON artifact loads keyed by path and mtime."""
    _ = mtime
    try:
        return json.loads(Path(path_str).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return _load_json_cached(str(path), path.stat().st_mtime)


@st.cache_data(show_spinner=False)
def _read_bytes_cached(path_str: str, mtime: float) -> bytes:
    """Cache static report/PDF byte reads keyed by path and mtime."""
    _ = mtime
    return Path(path_str).read_bytes()


def _init_session_state() -> None:
    st.session_state.setdefault("auth_user", None)
    st.session_state.setdefault("public_view", "landing")
    st.session_state.setdefault("nav_page", "🏠 Dashboard")
    st.session_state.setdefault("active_analysis", None)
    st.session_state.setdefault("rag_messages", [])
    st.session_state.setdefault("ui_prefs", ui_components.load_ui_prefs())


def _go_public(view: str) -> None:
    st.session_state["public_view"] = view
    st.rerun()


def _go_app(page: str) -> None:
    st.session_state["nav_page"] = page
    st.rerun()


# ---------------------------------------------------------------------------
# Unauthenticated Views: 3D Brain Landing, Login, Sign Up
# ---------------------------------------------------------------------------


def _render_landing_page() -> None:
    """Full-screen dark-navy public landing page with glowing 3D rotating brain."""
    st.markdown(
        """
        <style>
        /* Lock landing viewport cleanly to avoid unwanted horizontal/vertical scrolling */
        html,
        body,
        .stApp,
        [data-testid="stAppViewContainer"],
        [data-testid="stMain"] {
            height: 100vh !important;
            height: 100dvh !important;
            max-height: 100dvh !important;
            overflow: hidden !important;
            margin: 0 !important;
            padding: 0 !important;
        }
        /* Hide Streamlit header/toolbar/sidebar chrome on public landing page */
        [data-testid="stHeader"],
        [data-testid="stToolbar"],
        [data-testid="stDecoration"],
        [data-testid="stSidebar"],
        [data-testid="collapsedControl"],
        #MainMenu,
        footer {
            display: none !important;
            visibility: hidden !important;
        }
        .stApp {
            background: radial-gradient(circle at 50% 38%, #0E2F63 0%, #061530 50%, #020816 100%) !important;
        }
        /* Take the 3D iframe wrapper completely out of document flow so buttons never get pushed down */
        [data-testid="stAppViewContainer"] .stElementContainer:has(iframe),
        [data-testid="stAppViewContainer"] [data-testid="stCustomComponentV1"],
        [data-testid="stAppViewContainer"] iframe {
            position: fixed !important;
            inset: 0 !important;
            width: 100vw !important;
            height: 100vh !important;
            height: 100dvh !important;
            min-height: 0 !important;
            border: none !important;
            margin: 0 !important;
            padding: 0 !important;
            z-index: 0 !important;
            pointer-events: none !important;
        }
        /* Place stationary hero text + buttons cleanly in the lower-center below the raised brain */
        .stMainBlockContainer,
        [data-testid="stMainBlockContainer"],
        .block-container {
            position: relative !important;
            z-index: 2 !important;
            height: 100vh !important;
            height: 100dvh !important;
            max-height: 100dvh !important;
            width: 100% !important;
            max-width: 720px !important;
            padding: 1rem 1.5rem clamp(1.8rem, 7vh, 4.2rem) 1.5rem !important;
            margin: 0 auto !important;
            box-sizing: border-box !important;
            display: flex !important;
            flex-direction: column !important;
            justify-content: flex-end !important;
            align-items: center !important;
            gap: 0.35rem !important;
            overflow: hidden !important;
        }
        .stMainBlockContainer > div,
        [data-testid="stMainBlockContainer"] > div {
            width: 100% !important;
        }
        /* Stationary centered hero typography with soft dark-navy readability scrim */
        .nv-landing-overlay {
            width: 100%;
            text-align: center;
            padding: 1.15rem 1.8rem 0.9rem 1.8rem;
            border-radius: 26px;
            background: radial-gradient(
                ellipse at center,
                rgba(2, 9, 24, 0.80) 0%,
                rgba(2, 9, 24, 0.48) 58%,
                rgba(2, 9, 24, 0.0) 100%
            );
            pointer-events: none;
            user-select: none;
        }
        .nv-landing-mark {
            width: 52px;
            height: 52px;
            margin: 0 auto 0.7rem auto;
            border-radius: 15px;
            background: linear-gradient(135deg, #22D3EE 0%, #1D4ED8 100%);
            display: flex;
            align-items: center;
            justify-content: center;
            color: #020A18;
            font-weight: 900;
            font-size: 1.2rem;
            letter-spacing: 0.03em;
            box-shadow: 0 0 26px rgba(34, 211, 238, 0.52);
        }
        .nv-landing-title {
            font-size: clamp(2.1rem, 5.4vw, 3.65rem);
            font-weight: 900;
            letter-spacing: 0.045em;
            line-height: 1.05;
            margin: 0 0 0.5rem 0;
            background: linear-gradient(90deg, #FFFFFF 0%, #B3F0FF 52%, #38BDF8 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            filter: drop-shadow(0 4px 18px rgba(0, 8, 26, 0.95));
        }
        /* Bright, high-contrast tagline readable over the glowing background */
        .nv-landing-tagline {
            font-size: clamp(1.02rem, 2.0vw, 1.28rem);
            font-weight: 600;
            letter-spacing: 0.02em;
            color: #FFFFFF !important;
            margin: 0;
            opacity: 1 !important;
            text-shadow:
                0 2px 14px rgba(0, 6, 20, 0.98),
                0 0 20px rgba(34, 211, 238, 0.32);
        }
        /* Compact, crisp side-by-side buttons always visible above the fold */
        .stApp [data-testid="stHorizontalBlock"] {
            width: 100% !important;
            max-width: 390px !important;
            margin: 0.35rem auto 0 auto !important;
            position: relative !important;
            z-index: 3 !important;
        }
        .stApp .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #22D3EE 0%, #00B8FF 100%) !important;
            color: #020A18 !important;
            border: 1px solid rgba(186, 246, 255, 0.85) !important;
            border-radius: 999px !important;
            padding: 0.62rem 1.35rem !important;
            font-size: 0.98rem !important;
            font-weight: 700 !important;
            box-shadow: 0 0 24px rgba(34, 211, 238, 0.45) !important;
        }
        .stApp .stButton > button[kind="primary"] p,
        .stApp .stButton > button[kind="primary"] span {
            color: #020A18 !important;
            font-weight: 700 !important;
        }
        .stApp .stButton > button[kind="secondary"] {
            background: rgba(6, 20, 44, 0.82) !important;
            color: #FFFFFF !important;
            border: 1.5px solid rgba(125, 211, 252, 0.72) !important;
            border-radius: 999px !important;
            padding: 0.62rem 1.35rem !important;
            font-size: 0.98rem !important;
            font-weight: 600 !important;
            backdrop-filter: blur(10px);
        }
        .stApp .stButton > button[kind="secondary"] p,
        .stApp .stButton > button[kind="secondary"] span {
            color: #FFFFFF !important;
        }
        /* Responsive adjustments for short laptop screens and narrow viewports */
        @media (max-height: 700px) {
            .stMainBlockContainer,
            [data-testid="stMainBlockContainer"],
            .block-container {
                padding-bottom: 1.35rem !important;
            }
            .nv-landing-mark {
                width: 44px;
                height: 44px;
                font-size: 1.05rem;
                margin-bottom: 0.45rem;
            }
            .nv-landing-overlay {
                padding: 0.75rem 1.2rem 0.6rem 1.2rem;
            }
            .nv-landing-title {
                font-size: clamp(1.85rem, 5vw, 2.85rem);
                margin-bottom: 0.35rem;
            }
        }
        @media (max-width: 640px) {
            .stMainBlockContainer,
            [data-testid="stMainBlockContainer"],
            .block-container {
                padding: 0.75rem 1rem 2rem 1rem !important;
            }
            .nv-landing-overlay {
                padding: 0.9rem 0.9rem 0.7rem 0.9rem;
            }
            .stApp [data-testid="stHorizontalBlock"] {
                max-width: 320px !important;
            }
        }
        @media (max-height: 500px) {
            html,
            body,
            .stApp,
            [data-testid="stAppViewContainer"],
            [data-testid="stMain"] {
                overflow-y: auto !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # Full-screen rotating 3D Three.js brain background (reuses existing offline WebGL mesh)
    brain_3d.render_landing_brain_bg(height=900)

    # Stationary centered logo, title, and high-contrast tagline
    st.markdown(
        """
        <div class="nv-landing-overlay">
            <div class="nv-landing-mark">NV</div>
            <h1 class="nv-landing-title">NEUROVISION AI</h1>
            <p class="nv-landing-tagline">Smarter Brain Analysis. Better Care.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Only two action buttons — preserving existing signup & login routes
    b1, b2 = st.columns(2, gap="medium")
    with b1:
        if st.button("Get Started", type="primary", use_container_width=True):
            _go_public("signup")
    with b2:
        if st.button("Login", use_container_width=True):
            _go_public("login")


def _render_login_page() -> None:
    ui_components.render_page_header(
        "Sign In to NEUROVISION AI",
        "Access your Brain MRI analysis workspace, RAG assistant, and review history.",
        badge="Local Prototype Auth",
    )
    _, mid, _ = st.columns([1.0, 1.5, 1.0])
    with mid:
        st.info(
            "Local prototype authentication uses salted PBKDF2-SHA256 hashing stored "
            "locally (`app_data/neurovision.db`). For hackathon/demo use only."
        )
        with st.form("login_form"):
            email = st.text_input("Email Address", placeholder="you@example.com")
            password = st.text_input("Password", type="password", placeholder="Enter password")
            submitted = st.form_submit_button("Login", type="primary", use_container_width=True)

        if submitted:
            ok, msg, user = auth.authenticate_user(email=email, password=password)
            if ok and user:
                st.session_state["auth_user"] = user
                st.session_state["nav_page"] = "🏠 Dashboard"
                st.rerun()
            else:
                st.error(msg)

        b1, b2 = st.columns(2)
        with b1:
            if st.button("← Back to Landing", use_container_width=True):
                _go_public("landing")
        with b2:
            if st.button("Create Account", use_container_width=True):
                _go_public("signup")


def _render_signup_page() -> None:
    ui_components.render_page_header(
        "Create Your NEUROVISION AI Account",
        "Register locally to store your genuine MRI review sessions and PDF summaries.",
        badge="Local Prototype Auth",
    )
    _, mid, _ = st.columns([1.0, 1.5, 1.0])
    with mid:
        with st.form("signup_form"):
            full_name = st.text_input("Full Name", placeholder="Researcher / Reviewer Name")
            email = st.text_input("Email Address", placeholder="you@example.com")
            role_label = st.selectbox(
                "Role (Optional)",
                options=["Research User", "Radiology Student", "Hackathon Reviewer"],
            )
            password = st.text_input("Password", type="password", placeholder="Minimum 8 characters")
            confirm = st.text_input("Confirm Password", type="password", placeholder="Re-enter password")
            submitted = st.form_submit_button(
                "Create Account & Enter Dashboard", type="primary", use_container_width=True
            )

        if submitted:
            ok, msg, user = auth.register_user(
                full_name=full_name,
                email=email,
                password=password,
                confirm_password=confirm,
                role_label=role_label,
            )
            if ok and user:
                st.session_state["auth_user"] = user
                st.session_state["nav_page"] = "🏠 Dashboard"
                st.rerun()
            else:
                st.error(msg)

        b1, b2 = st.columns(2)
        with b1:
            if st.button("← Back to Landing", use_container_width=True):
                _go_public("landing")
        with b2:
            if st.button("Already have an account? Login", use_container_width=True):
                _go_public("login")


# ---------------------------------------------------------------------------
# Authenticated Dashboard & Core Views
# ---------------------------------------------------------------------------


def _render_dashboard_page(user: dict[str, Any]) -> None:
    ui_components.render_page_header(
        f"Welcome, {user['full_name']}",
        "NEUROVISION AI Radiology Command Center — Real account activity only.",
        badge=user.get("role_label", "Research User"),
    )
    ui_components.render_disclaimer_banner()

    stats = history_store.get_dashboard_stats(user_id=user["id"])

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        ui_components.render_kpi_card("Total Scans Analyzed", stats["total_scans"], "Genuine uploads only")
    with k2:
        ui_components.render_kpi_card(
            "Flagged for Review", stats["flagged_for_review"], "Awaiting radiologist check"
        )
    with k3:
        ui_components.render_kpi_card(
            "Saved PDF Reports", stats["reports_generated"], "ReportLab preliminary summaries"
        )
    with k4:
        latest = stats["latest_activity"]
        ui_components.render_kpi_card(
            "Latest Activity",
            latest[:10] if latest else "No scans yet",
            latest[11:] if latest else "Start your first analysis",
        )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
    left, right = st.columns([1.6, 1.0], gap="large")

    with left:
        ui_components.render_section_kicker("Analytics", "Prediction Category Distribution")
        if stats["total_scans"] > 0:
            dist_fig = ui_components.build_category_distribution_chart(stats["counts_by_class"])
            st.plotly_chart(dist_fig, use_container_width=True)
        else:
            ui_components.render_empty_state(
                "No Scan Data Yet",
                "Upload a brain MRI image under MRI Analysis to populate real category statistics and recent activity.",
            )

        ui_components.render_section_kicker("Activity Log", "Recent Scan Activity")
        recent = stats["recent_records"]
        if not recent:
            st.caption("No saved analyses found for this account.")
        else:
            df = pd.DataFrame(
                [
                    {
                        "Date": r["created_at"],
                        "Filename": r["filename"],
                        "Category": result_summary.format_class_label(r["predicted_class"]),
                        "Score": f"{float(r['confidence']) * 100:.2f}%",
                        "Review Status": r.get("review_status", "Pending Radiologist Review"),
                    }
                    for r in recent
                ]
            )
            st.dataframe(df, use_container_width=True, hide_index=True)

        st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)
        q1, q2, q3 = st.columns(3)
        with q1:
            if st.button("🧠 Start MRI Analysis", type="primary", use_container_width=True):
                _go_app("🧠 MRI Analysis")
        with q2:
            if st.button("🧊 Open 3D Brain", use_container_width=True):
                _go_app("🧊 3D Brain Visualization")
        with q3:
            if st.button("💬 Ask RAG Assistant", use_container_width=True):
                _go_app("💬 RAG Knowledge Assistant")

    with right:
        ui_components.render_section_kicker("Interactive Reference", "3D Brain Overview")
        brain_3d.render_brain_3d(height=300, compact=True, show_caption=True)
        ui_components.render_marker_legend()
        st.caption(
            "Illustrative markers appear only on MRI Analysis results for predicted "
            "tumour categories and never represent actual tumour localization."
        )


def _render_mri_analysis_page(user: dict[str, Any]) -> None:
    ui_components.render_page_header(
        "Brain MRI Analysis",
        "Upload a JPG, JPEG, or PNG scan for EfficientNetB0 prediction, Grad-CAM, review summary & PDF.",
        badge="Frozen Baseline Checkpoint",
    )
    ui_components.render_disclaimer_banner()

    if not CHECKPOINT_PATH.is_file():
        st.error(f"Saved model checkpoint not found: `{CHECKPOINT_PATH}`")
        return

    with st.sidebar:
        st.markdown("### Analysis Controls")
        overlay_alpha = st.slider(
            "Grad-CAM Overlay Opacity",
            min_value=0.10,
            max_value=0.80,
            value=0.40,
            step=0.05,
        )

    st.markdown(
        """
        <div class="nv-glass-panel" style="padding:0.9rem 1.15rem;">
            <strong class="nv-panel-title" style="font-size:0.94rem;">Upload Guidelines</strong>
            <span class="nv-panel-meta" style="margin-left:0.65rem;">
                Supported: <strong>JPG, JPEG, PNG</strong> &nbsp;&bull;&nbsp;
                Max size: <strong>20 MB</strong> &nbsp;&bull;&nbsp;
                Auto-standardized to <strong>224 × 224 RGB</strong> &nbsp;&bull;&nbsp;
                Avoid uploading patient-identifying text.
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader(
        "Drag and drop a Brain MRI Image here, or browse files",
        type=["jpg", "jpeg", "png"],
        help="Supported formats: JPG, JPEG, PNG (maximum 20 MB).",
    )

    if uploaded_file is None:
        ui_components.render_empty_state(
            "Ready for MRI Scan Upload",
            "Drop a JPG, JPEG, or PNG brain MRI image above to preview it and run EfficientNetB0 + Grad-CAM analysis.",
        )
        return

    is_valid, error_msg = ui_components.validate_uploaded_file(uploaded_file)
    if not is_valid:
        st.error(error_msg)
        return

    try:
        # Cache the decoded RGB image in session state keyed by (name, size, sha256)
        # so Streamlit reruns (e.g., slider changes) do not re-decode the same upload.
        import hashlib

        file_bytes = uploaded_file.getvalue() if hasattr(uploaded_file, "getvalue") else uploaded_file.read()
        if hasattr(uploaded_file, "seek"):
            uploaded_file.seek(0)
        upload_key = (
            str(uploaded_file.name),
            int(getattr(uploaded_file, "size", len(file_bytes)) or len(file_bytes)),
            hashlib.sha256(file_bytes).hexdigest(),
        )
        cached_upload = st.session_state.get("_decoded_upload_cache")
        if isinstance(cached_upload, dict) and cached_upload.get("key") == upload_key:
            original_rgb = cached_upload["image"]
        else:
            original_rgb = preprocessing.load_mri_image(uploaded_file)
            st.session_state["_decoded_upload_cache"] = {
                "key": upload_key,
                "image": original_rgb,
            }
    except (FileNotFoundError, ValueError) as exc:
        st.error(f"Could not read the uploaded image: {exc}")
        return

    orig_dims_str = f"{original_rgb.shape[1]} x {original_rgb.shape[0]} px"
    pcol1, pcol2 = st.columns([1.05, 1.55])
    with pcol1:
        st.image(
            original_rgb,
            caption=f"Uploaded MRI • {uploaded_file.name} ({orig_dims_str})",
            use_container_width=True,
        )
    with pcol2:
        st.markdown(
            f"""
            <div class="nv-glass-panel">
                <strong class="nv-panel-title">Scan Input Ready</strong>
                <p class="nv-panel-meta" style="margin:0.4rem 0 0 0;font-size:0.9rem;">
                    <strong>Filename:</strong> {uploaded_file.name}<br>
                    <strong>Original Size:</strong> {orig_dims_str}<br>
                    <strong>Model Input:</strong> 224 × 224 × 3 RGB (float32 [0, 255])<br>
                    <strong>Checkpoint:</strong> {CHECKPOINT_PATH.name}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        run_btn = st.button("▶ Analyze MRI", type="primary", use_container_width=True)

    if run_btn:
        import sys

        model_already_warm = (
            "tensorflow" in sys.modules
            and bool(st.session_state.get("_efn_model_warm", False))
        )
        status_label = (
            "Analyzing MRI scan..."
            if model_already_warm
            else "First-time AI initialization & MRI analysis (~20–35 s once per session)..."
        )
        progress = st.progress(0, text="Preparing MRI image (224 × 224 RGB)...")
        with st.status(status_label, expanded=not model_already_warm) as status:
            try:
                resized_float = preprocessing.resize_and_normalize(
                    original_rgb,
                    target_size=preprocessing.DEFAULT_IMAGE_SIZE,
                    apply_efficientnet_preprocess=False,
                )
                batch_tensor = resized_float[None, ...]

                if model_already_warm:
                    status.write("Using cached EfficientNetB0 checkpoint...")
                    progress.progress(25, text="Using cached EfficientNetB0 model...")
                else:
                    status.write(
                        "Initializing TensorFlow/Keras and loading frozen EfficientNetB0 checkpoint "
                        "(first scan only — cached for all future scans)..."
                    )
                    progress.progress(
                        20,
                        text="First-time setup: loading TensorFlow & EfficientNetB0 checkpoint...",
                    )

                loaded_model = get_loaded_model(str(CHECKPOINT_PATH))
                st.session_state["_efn_model_warm"] = True

                status.write("Running single-pass prediction + Grad-CAM attention overlay...")
                progress.progress(55, text="Running prediction & Grad-CAM (single pass)...")

                prediction, gradcam_map, _, used_layer = heatmap_module.compute_prediction_and_gradcam(
                    model=loaded_model,
                    image_tensor=batch_tensor,
                    class_names=model_module.CLASS_NAMES,
                    layer_name=None,
                )

                status.write("Blending Grad-CAM overlay and building review summary...")
                progress.progress(80, text="Building Grad-CAM overlay & summary...")

                overlay_rgb = heatmap_module.overlay_heatmap(
                    original_image=original_rgb,
                    heatmap=gradcam_map,
                    alpha=overlay_alpha,
                )
                review_summary = result_summary.build_structured_review_summary(
                    filename=uploaded_file.name,
                    original_dimensions=orig_dims_str,
                    predicted_class=prediction["predicted_class"],
                    probabilities=prediction["probabilities"],
                    gradcam_layer=used_layer,
                    overlay_alpha=overlay_alpha,
                    model_name=CHECKPOINT_PATH.name,
                )
                status.write("Saving record to Analysis History...")
                progress.progress(92, text="Saving record to Analysis History...")

                record_id = history_store.save_analysis_record(
                    user_id=user["id"],
                    filename=uploaded_file.name,
                    original_image=original_rgb,
                    overlay_image=overlay_rgb,
                    predicted_class=prediction["predicted_class"],
                    confidence=prediction["confidence"],
                    probabilities=prediction["probabilities"],
                    model_name=CHECKPOINT_PATH.name,
                    gradcam_layer=used_layer,
                    overlay_alpha=overlay_alpha,
                    result_summary=review_summary["cautious_interpretation"],
                    review_status=review_summary["review_status"],
                )
                progress.progress(100, text="Analysis complete.")
                progress.empty()
                status.update(label="Analysis complete.", state="complete", expanded=False)
            except Exception as exc:
                progress.empty()
                status.update(label="Analysis failed.", state="error", expanded=True)
                st.error(f"Analysis failed: {exc}")
                return

        st.session_state["active_analysis"] = {
            "record_id": record_id,
            "filename": uploaded_file.name,
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "original_dimensions": orig_dims_str,
            "model_name": CHECKPOINT_PATH.name,
            "prediction": prediction,
            "original_image": original_rgb,
            "overlay_image": overlay_rgb,
            "gradcam_layer": used_layer,
            "overlay_alpha": overlay_alpha,
            "review_summary": review_summary,
            "review_status": review_summary["review_status"],
            "reviewer_note": "",
            "pdf_bytes": None,
            "pdf_name": None,
        }

    active = st.session_state.get("active_analysis")
    if not active:
        return

    st.markdown("---")
    ui_components.render_section_kicker("Section 01", "Prediction Results")
    ui_components.render_prediction_cards(active["prediction"], active["review_status"])

    fig = ui_components.build_probability_chart(
        probabilities=active["prediction"]["probabilities"],
        predicted_class=active["prediction"]["predicted_class"],
    )
    st.plotly_chart(fig, use_container_width=True)

    ui_components.render_section_kicker("Section 02", "Original MRI & Grad-CAM Attention Overlay")
    ui_components.render_side_by_side_images(
        original_image=active["original_image"],
        overlay_image=active["overlay_image"],
        alpha=active["overlay_alpha"],
        layer_name=active["gradcam_layer"],
    )

    ui_components.render_section_kicker("Section 03", "Interactive 3D Brain Reference Visualization")
    ui_components.render_marker_legend()
    st.caption(
        "Stylized anatomical reference model only — any marker shown for a predicted tumour "
        "category is an **illustrative tumor marker — not actual tumor localization** and does "
        "not represent actual position, size, shape, or extent. No marker is shown for "
        "**No Tumor**. Classification and Grad-CAM above apply strictly to the uploaded 2D MRI image."
    )
    brain_3d.render_brain_3d(
        height=420,
        compact=False,
        show_caption=True,
        predicted_class=active["prediction"]["predicted_class"],
    )

    ui_components.render_section_kicker("Section 04", "Review Summary & Grounded Context")
    ui_components.render_structured_summary(active["review_summary"])

    # On-demand RAG-grounded preliminary review summary (keeps inference fast)
    st.markdown("### RAG-Grounded Reference Context")
    if st.button("📚 Retrieve Grounded Medical Context (RAG)", key=f"rag_ctx_btn_{active['record_id']}"):
        try:
            with st.spinner("Loading local embeddings & retrieving curated medical references..."):
                rag = get_cached_rag()
                rag_summary = rag.generate_prediction_review_summary(
                    predicted_class=active["prediction"]["predicted_class"],
                    confidence=active["prediction"]["confidence"],
                    probabilities=active["prediction"]["probabilities"],
                    review_status=active["review_status"],
                    gradcam_layer=active["gradcam_layer"],
                )
                active["rag_summary"] = rag_summary
                st.session_state["active_analysis"] = active
        except Exception as exc:
            st.error(f"RAG context retrieval failed: {exc}")

    if active.get("rag_summary"):
        active["rag_summary"]["radiologist_review_status"] = active["review_status"]
        ui_components.render_rag_review_summary(active["rag_summary"])

    # Human-in-the-loop review flagging
    ui_components.render_section_kicker("Section 05", "Human Radiologist Review & PDF Export")
    st.markdown("### Human Radiologist Review Status")
    rcol1, rcol2 = st.columns([1.2, 2.0])
    with rcol1:
        selected_status = st.selectbox(
            "Review Status",
            options=list(result_summary.REVIEW_STATUS_OPTIONS),
            index=list(result_summary.REVIEW_STATUS_OPTIONS).index(active["review_status"]),
            key=f"active_status_{active['record_id']}",
        )
    with rcol2:
        note_val = st.text_input(
            "Reviewer Note (optional, non-identifying)",
            value=active.get("reviewer_note", ""),
            placeholder="e.g., Flagged for multi-slice radiologist review",
            key=f"active_note_{active['record_id']}",
        )
    if st.button("Save Review Status"):
        history_store.update_review_status(
            record_id=active["record_id"],
            user_id=user["id"],
            review_status=selected_status,
            reviewer_note=note_val,
        )
        active["review_status"] = selected_status
        active["reviewer_note"] = note_val
        active["review_summary"]["review_status"] = selected_status
        if active.get("rag_summary"):
            active["rag_summary"]["radiologist_review_status"] = selected_status
        st.session_state["active_analysis"] = active
        st.success(f"Review status updated to **{selected_status}**.")

    # Quick link to RAG assistant & PDF report
    acol1, acol2 = st.columns([1.3, 1.3])
    with acol1:
        if st.button("📄 Generate Preliminary PDF Report", type="primary", use_container_width=True):
            try:
                with st.spinner("Generating ReportLab PDF report..."):
                    payload = {
                        "filename": active["filename"],
                        "generated_at": active["generated_at"],
                        "original_dimensions": active["original_dimensions"],
                        "model_name": active["model_name"],
                        "predicted_class": active["prediction"]["predicted_class"],
                        "confidence": active["prediction"]["confidence"],
                        "probabilities": active["prediction"]["probabilities"],
                        "original_image": active["original_image"],
                        "overlay_image": active["overlay_image"],
                        "gradcam_layer": active["gradcam_layer"],
                        "overlay_alpha": active["overlay_alpha"],
                        "review_summary": active["review_summary"],
                        "review_status": active["review_status"],
                        "rag_summary": active.get("rag_summary"),
                    }
                    saved_pdf_path = report_module.generate_preliminary_report(payload)
                    pdf_bytes = saved_pdf_path.read_bytes()
                    history_store.attach_pdf_path(
                        record_id=active["record_id"],
                        user_id=user["id"],
                        pdf_path=saved_pdf_path,
                    )
                    active["pdf_bytes"] = pdf_bytes
                    active["pdf_name"] = saved_pdf_path.name
                    st.session_state["active_analysis"] = active
                    st.success(f"Saved `{saved_pdf_path.relative_to(PROJECT_ROOT)}`.")
            except Exception as exc:
                st.error(f"PDF generation failed: {exc}")
    with acol2:
        if st.button("💬 Ask RAG Assistant About This Result", use_container_width=True):
            _go_app("💬 RAG Knowledge Assistant")

    if active.get("pdf_bytes") and active.get("pdf_name"):
        st.download_button(
            label="⬇️ Download Preliminary PDF Report",
            data=active["pdf_bytes"],
            file_name=active["pdf_name"],
            mime="application/pdf",
        )


@st.cache_data(show_spinner=False)
def _get_rag_kb_metadata_cached() -> dict[str, Any]:
    """Read KB metadata without importing torch, sentence_transformers, or faiss."""
    return rag_assistant.read_kb_index_metadata()


def _render_3d_brain_page() -> None:
    """Dedicated presentation wrapper reusing the existing Three.js 3D brain component."""
    ui_components.render_page_header(
        "3D Brain Visualization",
        "Interactive offline Three.js anatomical reference model with optional illustrative category markers.",
        badge="Offline WebGL • Three.js",
    )
    st.markdown(
        '<div class="nv-disclaimer"><strong>Illustrative Visualization Notice:</strong> '
        "This 3D brain is a stylized educational model only. Any marker displayed represents an "
        "<strong>illustrative tumor marker — not actual tumor localization</strong> and does not "
        "depict a patient's tumour position, size, shape, or extent.</div>",
        unsafe_allow_html=True,
    )

    active = st.session_state.get("active_analysis")
    active_cls = (
        str(active["prediction"]["predicted_class"]).strip().lower()
        if isinstance(active, dict) and isinstance(active.get("prediction"), dict)
        else ""
    )

    mode_options = [
        "No Marker (Default)",
        "Glioma (Red #FF3030)",
        "Meningioma (Pink #FF5D8F)",
        "Pituitary (Violet #B57BFF)",
        "No Tumor (No marker)",
    ]
    cls_to_idx = {
        "glioma": 1,
        "meningioma": 2,
        "pituitary": 3,
        "notumor": 4,
    }
    label_to_cls = {
        mode_options[0]: None,
        mode_options[1]: "glioma",
        mode_options[2]: "meningioma",
        mode_options[3]: "pituitary",
        mode_options[4]: "notumor",
    }

    c1, c2 = st.columns([1.4, 2.0], gap="large")
    with c1:
        selected_mode = st.selectbox(
            "Illustrative Marker Preview",
            options=mode_options,
            index=cls_to_idx.get(active_cls, 0),
            help="Preview educational category markers without implying patient-specific localization.",
        )
    with c2:
        st.markdown("<div style='height:0.55rem;'></div>", unsafe_allow_html=True)
        ui_components.render_marker_legend()

    selected_cls = label_to_cls[selected_mode]
    brain_3d.render_brain_3d(
        height=500,
        compact=False,
        show_caption=True,
        predicted_class=selected_cls,
    )

    g1, g2, g3 = st.columns(3)
    with g1:
        ui_components.render_feature_card(
            "🖱️",
            "Orbit & Zoom",
            "Drag anywhere on the canvas to rotate freely. Use scroll wheel or + / − buttons to zoom.",
        )
    with g2:
        ui_components.render_feature_card(
            "📐",
            "Camera Presets",
            "Switch quickly between Front, Side, and Top anatomical angles using the bottom toolbar.",
        )
    with g3:
        ui_components.render_feature_card(
            "🔄",
            "Auto-Rotate & Reset",
            "Toggle gentle rotation on/off anytime with Auto, or restore the default angle with Reset.",
        )


@st.fragment
def _render_rag_chat_fragment() -> None:
    """Isolated RAG chat fragment so submissions avoid full-app reruns."""
    hcol1, hcol2 = st.columns([3.2, 1.0])
    with hcol1:
        st.markdown("**Quick educational questions:**")
    with hcol2:
        if st.session_state["rag_messages"]:
            if st.button("🗑️ Clear Chat", use_container_width=True):
                st.session_state["rag_messages"] = []
                st.rerun(scope="fragment")

    suggestions = [
        "What is the difference between T1, T2, and FLAIR MRI?",
        "Explain Grad-CAM and why it is not tumour localization.",
        "What do glioma, meningioma, and pituitary mean in this dataset?",
        "What does softmax probability score mean in the report?",
    ]
    scols = st.columns(2)
    queued_prompt: str | None = None
    for idx, q in enumerate(suggestions):
        with scols[idx % 2]:
            if st.button(q, key=f"rag_sug_{idx}", use_container_width=True):
                queued_prompt = q

    st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)

    # Render full conversation history with distinct, high-contrast bubbles.
    for msg in st.session_state["rag_messages"]:
        if msg["role"] == "user":
            ui_components.render_user_chat_bubble(msg["content"])
        else:
            ui_components.render_assistant_chat_bubble(
                msg["content"],
                sources=msg.get("sources", []),
            )

    user_input = st.chat_input(
        "Ask an educational question about brain MRI, Grad-CAM, report terms, or model limitations..."
    )
    prompt = queued_prompt or user_input

    if prompt:
        # Display the user's complete question immediately before RAG runs.
        ui_components.render_user_chat_bubble(prompt)
        st.session_state["rag_messages"].append({"role": "user", "content": prompt})

        active = st.session_state.get("active_analysis")
        active_pred = active["prediction"] if isinstance(active, dict) else None
        try:
            if rag_assistant.is_rag_initialized():
                # Skip spinner flicker when engine is already warm (~12–16 ms queries).
                rag = get_cached_rag()
                result = rag.answer_question(query=prompt, active_prediction=active_pred)
            else:
                with st.spinner(
                    "Initializing local RAG engine (first question only) and searching references..."
                ):
                    rag = get_cached_rag()
                    result = rag.answer_question(query=prompt, active_prediction=active_pred)
        except Exception as exc:
            st.error(f"Could not initialize or query local RAG assistant: {exc}")
            return

        st.session_state["rag_messages"].append(
            {
                "role": "assistant",
                "content": result["answer"],
                "sources": result.get("sources", []),
            }
        )
        ui_components.render_assistant_chat_bubble(
            result["answer"],
            sources=result.get("sources", []),
        )


def _render_rag_page() -> None:
    ui_components.render_page_header(
        "RAG Knowledge Assistant",
        "Offline grounded educational Q&A powered by all-MiniLM-L6-v2 + FAISS + LangChain (zero external APIs).",
        badge="100% Local & Private",
    )
    ui_components.render_disclaimer_banner()

    # Lightweight metadata only — NO heavy ML/vector-index imports on page open!
    kb_meta = _get_rag_kb_metadata_cached()
    rag_warm = rag_assistant.is_rag_initialized()
    engine_state = (
        "⚡ Engine warm in memory"
        if rag_warm
        else "💤 Lazy mode — loads once on your first question"
    )
    st.caption(
        f"**{engine_state}** &nbsp;|&nbsp; "
        f"Indexed **{kb_meta['chunk_count']}** grounded chunks across "
        f"**{len(kb_meta['source_files'])}** curated documents: "
        + ", ".join(f"`{name}`" for name in kb_meta["source_files"])
    )

    _render_rag_chat_fragment()


def _render_history_page(user: dict[str, Any]) -> None:
    ui_components.render_page_header(
        "Analysis History & Human Review Queue",
        "Inspect previous real analyses, update radiologist review status, and download reports.",
        badge="Local SQLite Store",
    )
    fcol1, fcol2 = st.columns(2)
    with fcol1:
        cat_label = st.selectbox(
            "Filter by Category",
            options=["All", "Glioma", "Meningioma", "No Tumor", "Pituitary"],
        )
    with fcol2:
        status_filter = st.selectbox(
            "Filter by Review Status",
            options=["All"] + list(result_summary.REVIEW_STATUS_OPTIONS),
        )
    label_to_key = {
        "All": "All",
        "Glioma": "glioma",
        "Meningioma": "meningioma",
        "No Tumor": "notumor",
        "Pituitary": "pituitary",
    }
    records = history_store.list_user_analyses(
        user_id=user["id"],
        category_filter=label_to_key[cat_label],
        status_filter=status_filter,
    )

    if not records:
        st.info("No matching analysis records yet. Run an analysis under **MRI Analysis**.")
        return

    df = pd.DataFrame(
        [
            {
                "ID": r["id"],
                "Date": r["created_at"],
                "Filename": r["filename"],
                "Category": result_summary.format_class_label(r["predicted_class"]),
                "Score": f"{float(r['confidence']) * 100:.2f}%",
                "Review Status": r.get("review_status", "Pending Radiologist Review"),
            }
            for r in records
        ]
    )
    st.dataframe(df, use_container_width=True, hide_index=True)

    for rec in records:
        disp_cat = result_summary.format_class_label(rec["predicted_class"])
        rev_status = rec.get("review_status", "Pending Radiologist Review")
        with st.expander(
            f"#{rec['id']} • {rec['created_at']} • {rec['filename']} — {disp_cat} ({rec['confidence'] * 100:.1f}%) [{rev_status}]"
        ):
            ui_components.render_result_summary_box(rec["result_summary"])
            c1, c2 = st.columns(2)
            orig_p = Path(rec["original_preview_path"]) if rec.get("original_preview_path") else None
            ov_p = Path(rec["overlay_preview_path"]) if rec.get("overlay_preview_path") else None
            with c1:
                if orig_p and orig_p.is_file():
                    st.image(str(orig_p), caption="Saved MRI Preview", use_container_width=True)
            with c2:
                if ov_p and ov_p.is_file():
                    st.image(
                        str(ov_p),
                        caption=f"Grad-CAM Preview ({rec['gradcam_layer']}) — Attention Only",
                        use_container_width=True,
                    )
            fig = ui_components.build_probability_chart(
                probabilities=rec["probabilities"],
                predicted_class=rec["predicted_class"],
            )
            st.plotly_chart(fig, use_container_width=True, key=f"hist_chart_{rec['id']}")

            u1, u2, u3 = st.columns([1.2, 1.8, 0.9])
            with u1:
                new_status = st.selectbox(
                    "Status",
                    options=list(result_summary.REVIEW_STATUS_OPTIONS),
                    index=list(result_summary.REVIEW_STATUS_OPTIONS).index(rev_status)
                    if rev_status in result_summary.REVIEW_STATUS_OPTIONS
                    else 0,
                    key=f"hstat_{rec['id']}",
                )
            with u2:
                new_note = st.text_input(
                    "Reviewer Note",
                    value=rec.get("reviewer_note", ""),
                    key=f"hnote_{rec['id']}",
                )
            with u3:
                st.markdown("<div style='height:1.65rem;'></div>", unsafe_allow_html=True)
                if st.button("Update", key=f"hupd_{rec['id']}", use_container_width=True):
                    history_store.update_review_status(rec["id"], user["id"], new_status, new_note)
                    st.success("Updated.")
                    st.rerun()

            pdf_path_str = rec.get("pdf_path")
            if pdf_path_str and Path(pdf_path_str).is_file():
                pdf_p = Path(pdf_path_str)
                st.download_button(
                    label=f"⬇️ Download PDF ({pdf_p.name})",
                    data=_read_bytes_cached(str(pdf_p), pdf_p.stat().st_mtime),
                    file_name=pdf_p.name,
                    mime="application/pdf",
                    key=f"hist_pdf_{rec['id']}",
                )


def _render_reports_page(user: dict[str, Any], default_tab: str = "reports") -> None:
    ui_components.render_page_header(
        "Reports & Analysis History",
        "Download saved ReportLab preliminary PDFs, inspect past scans, and update radiologist review status.",
        badge="ReportLab • Local SQLite",
    )

    view_options = ["📄 PDF Reports", "🗂️ Analysis History & Review Queue"]
    default_idx = 1 if default_tab == "history" else 0
    selected_view = st.radio(
        "Reports View",
        options=view_options,
        index=default_idx,
        horizontal=True,
        label_visibility="collapsed",
        key=f"reports_view_{default_tab}",
    )

    # Single scoped DB query shared across whichever view is active (never duplicated).
    all_records = history_store.list_user_analyses(user_id=user["id"])

    if selected_view == view_options[0]:
        pdf_records = [
            r
            for r in all_records
            if r.get("pdf_path") and Path(str(r["pdf_path"])).is_file()
        ]
        if not pdf_records:
            ui_components.render_empty_state(
                "No Saved PDF Reports Yet",
                "Run an MRI analysis and click Generate Preliminary PDF Report to populate your reports center.",
            )
            return

        seen_paths: set[str] = set()
        for rec in pdf_records:
            pdf_p = Path(str(rec["pdf_path"]))
            resolved = str(pdf_p.resolve())
            if resolved in seen_paths:
                continue
            seen_paths.add(resolved)
            disp_cat = result_summary.format_class_label(rec["predicted_class"])
            status_badge = ui_components.render_status_badge(
                str(rec.get("review_status", "Pending Radiologist Review"))
            )
            c1, c2 = st.columns([3.0, 1.0])
            with c1:
                st.markdown(
                    f"""
                    <div class="nv-glass-panel" style="padding:0.9rem 1.1rem;margin-bottom:0.55rem;">
                        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.4rem;">
                            <strong class="nv-panel-title" style="font-size:0.96rem;">{pdf_p.name}</strong>
                            {status_badge}
                        </div>
                        <p class="nv-panel-meta" style="margin:0.32rem 0 0 0;font-size:0.84rem;">
                            Source scan: <code>{rec['filename']}</code> &nbsp;&bull;&nbsp;
                            Date: {rec['created_at']} &nbsp;&bull;&nbsp;
                            Category: <strong>{disp_cat}</strong> ({float(rec['confidence']) * 100:.2f}%)
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with c2:
                st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
                st.download_button(
                    label="⬇️ Download PDF",
                    data=_read_bytes_cached(str(pdf_p), pdf_p.stat().st_mtime),
                    file_name=pdf_p.name,
                    mime="application/pdf",
                    key=f"rep_dl_{rec['id']}",
                    use_container_width=True,
                )
        return

    # Analysis History & Review Queue view — filters in memory from the single DB query.
    fcol1, fcol2 = st.columns(2)
    with fcol1:
        cat_label = st.selectbox(
            "Filter by Category",
            options=["All", "Glioma", "Meningioma", "No Tumor", "Pituitary"],
        )
    with fcol2:
        status_filter = st.selectbox(
            "Filter by Review Status",
            options=["All"] + list(result_summary.REVIEW_STATUS_OPTIONS),
        )
    label_to_key = {
        "All": "All",
        "Glioma": "glioma",
        "Meningioma": "meningioma",
        "No Tumor": "notumor",
        "Pituitary": "pituitary",
    }
    cat_key = label_to_key[cat_label]
    hist_records = [
        r
        for r in all_records
        if (cat_key == "All" or str(r["predicted_class"]) == cat_key)
        and (
            status_filter == "All"
            or str(r.get("review_status", "Pending Radiologist Review")) == status_filter
        )
    ]
    if not hist_records:
        ui_components.render_empty_state(
            "No Matching Analysis Records",
            "Run an MRI analysis or adjust the category/status filters above.",
        )
        return

    df = pd.DataFrame(
        [
            {
                "ID": r["id"],
                "Date": r["created_at"],
                "Filename": r["filename"],
                "Category": result_summary.format_class_label(r["predicted_class"]),
                "Score": f"{float(r['confidence']) * 100:.2f}%",
                "Review Status": r.get("review_status", "Pending Radiologist Review"),
            }
            for r in hist_records
        ]
    )
    st.dataframe(df, use_container_width=True, hide_index=True)

    # Lazy detail inspection: load PNG previews, Plotly chart, and PDF buffer ONLY for the selected record.
    record_by_label = {
        f"#{r['id']} • {r['created_at']} • {r['filename']} — "
        f"{result_summary.format_class_label(r['predicted_class'])} "
        f"({float(r['confidence']) * 100:.1f}%) "
        f"[{r.get('review_status', 'Pending Radiologist Review')}]": r
        for r in hist_records
    }
    placeholder = "Select a record to inspect previews, chart & review status..."
    selected_label = st.selectbox(
        "Inspect Record Details",
        options=[placeholder] + list(record_by_label.keys()),
        index=0,
        key="hist_inspect_select",
    )
    if selected_label == placeholder:
        return

    rec = record_by_label[selected_label]
    rev_status = rec.get("review_status", "Pending Radiologist Review")
    ui_components.render_result_summary_box(rec["result_summary"])
    c1, c2 = st.columns(2)
    orig_p = Path(rec["original_preview_path"]) if rec.get("original_preview_path") else None
    ov_p = Path(rec["overlay_preview_path"]) if rec.get("overlay_preview_path") else None
    with c1:
        if orig_p and orig_p.is_file():
            st.image(str(orig_p), caption="Saved MRI Preview", use_container_width=True)
    with c2:
        if ov_p and ov_p.is_file():
            st.image(
                str(ov_p),
                caption=f"Grad-CAM Preview ({rec['gradcam_layer']}) — Attention Only",
                use_container_width=True,
            )
    fig = ui_components.build_probability_chart(
        probabilities=rec["probabilities"],
        predicted_class=rec["predicted_class"],
    )
    st.plotly_chart(fig, use_container_width=True, key=f"hist_chart_{rec['id']}")

    u1, u2, u3 = st.columns([1.2, 1.8, 0.9])
    with u1:
        new_status = st.selectbox(
            "Status",
            options=list(result_summary.REVIEW_STATUS_OPTIONS),
            index=list(result_summary.REVIEW_STATUS_OPTIONS).index(rev_status)
            if rev_status in result_summary.REVIEW_STATUS_OPTIONS
            else 0,
            key=f"hstat_{rec['id']}",
        )
    with u2:
        new_note = st.text_input(
            "Reviewer Note",
            value=rec.get("reviewer_note", ""),
            key=f"hnote_{rec['id']}",
        )
    with u3:
        st.markdown("<div style='height:1.65rem;'></div>", unsafe_allow_html=True)
        if st.button("Update", key=f"hupd_{rec['id']}", use_container_width=True):
            history_store.update_review_status(rec["id"], user["id"], new_status, new_note)
            st.success("Updated.")
            st.rerun()

    pdf_path_str = rec.get("pdf_path")
    if pdf_path_str and Path(pdf_path_str).is_file():
        pdf_p = Path(pdf_path_str)
        st.download_button(
            label=f"⬇️ Download PDF ({pdf_p.name})",
            data=_read_bytes_cached(str(pdf_p), pdf_p.stat().st_mtime),
            file_name=pdf_p.name,
            mime="application/pdf",
            key=f"hist_pdf_{rec['id']}",
        )


def _render_settings_page(initial_tab: str = "prefs") -> None:
    ui_components.render_page_header(
        "Settings & System Information",
        "Customize dark-theme appearance, review system metadata, and inspect read-only benchmarks.",
        badge="NEUROVISION AI",
    )
    tab_labels = [
        "🎨 Appearance",
        "🖥️ Model & System",
        "📊 Benchmarks",
        "🧭 Workflow & Safety",
    ]
    if initial_tab == "benchmarks":
        t_bench, t_pref, t_sys, t_wf = st.tabs([tab_labels[2], tab_labels[0], tab_labels[1], tab_labels[3]])
    elif initial_tab == "workflow":
        t_wf, t_pref, t_sys, t_bench = st.tabs([tab_labels[3], tab_labels[0], tab_labels[1], tab_labels[2]])
    else:
        t_pref, t_sys, t_bench, t_wf = st.tabs(tab_labels)

    with t_pref:
        prefs = st.session_state["ui_prefs"]
        theme_opts = list(ui_components.THEME_PRESETS.keys())
        font_opts = list(ui_components.FONT_SCALE_PRESETS.keys())

        p1, p2 = st.columns(2)
        with p1:
            theme_choice = st.selectbox(
                "Application Theme",
                options=theme_opts,
                index=theme_opts.index(prefs.get("theme_mode", theme_opts[0]))
                if prefs.get("theme_mode") in theme_opts
                else 0,
                help="Choose from Deep Navy, Midnight Charcoal, Light White, or Pure Black. Saved locally across refreshes.",
            )
        with p2:
            font_choice = st.selectbox(
                "Interface Font Size",
                options=font_opts,
                index=font_opts.index(prefs.get("font_scale", "Standard (100%)"))
                if prefs.get("font_scale") in font_opts
                else 1,
            )
        compact_choice = st.toggle(
            "Compact Card Padding",
            value=bool(prefs.get("compact_cards", False)),
            help="Tightens panel padding slightly for smaller laptop screens.",
        )

        # Compact live swatch row showing the selected theme palette.
        sw = ui_components.THEME_PRESETS[theme_choice]
        st.markdown(
            f"""
            <div class="nv-glass-panel" style="padding:0.75rem 1rem;">
                <span class="nv-panel-meta"><strong>Preview ({theme_choice}):</strong></span>
                <span class="nv-legend-chip" style="margin-left:0.5rem;"><span class="nv-dot" style="background:{sw['chart_paper']};border:1px solid {sw['border']};"></span>Surface</span>
                <span class="nv-legend-chip"><span class="nv-dot" style="background:{sw['accent']};"></span>Cyan Accent</span>
                <span class="nv-legend-chip"><span class="nv-dot" style="background:{sw['text']};border:1px solid {sw['border']};"></span>Text</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.button("Apply Appearance Preferences", type="primary"):
            saved_prefs = ui_components.save_ui_prefs(
                {
                    "theme_mode": theme_choice,
                    "font_scale": font_choice,
                    "compact_cards": compact_choice,
                }
            )
            st.session_state["ui_prefs"] = saved_prefs
            st.success("Appearance preferences saved and applied across all pages.")
            st.rerun()

    with t_sys:
        kb_meta = _get_rag_kb_metadata_cached()
        ckpt_size_mb = (
            f"{CHECKPOINT_PATH.stat().st_size / (1024 * 1024):.2f} MB"
            if CHECKPOINT_PATH.is_file()
            else "Missing"
        )
        three_path = PROJECT_ROOT / "assets" / "three.min.js"
        three_kb = f"{three_path.stat().st_size / 1024:.1f} KB" if three_path.is_file() else "Missing"

        c1, c2 = st.columns(2)
        with c1:
            st.markdown(
                f"""
                <div class="nv-glass-panel">
                    <strong class="nv-panel-title" style="font-size:0.98rem;">Model &amp; Inference</strong>
                    <p class="nv-panel-meta" style="margin:0.45rem 0 0 0;font-size:0.87rem;line-height:1.65;">
                        <strong>Architecture:</strong> Frozen EfficientNetB0 (4-class head)<br>
                        <strong>Checkpoint:</strong> <code>{CHECKPOINT_PATH.name}</code> ({ckpt_size_mb})<br>
                        <strong>Input Tensor:</strong> 224 × 224 × 3 RGB (<code>float32 [0, 255]</code>)<br>
                        <strong>Classes:</strong> Glioma, Meningioma, No Tumor, Pituitary<br>
                        <strong>Explainability:</strong> Grad-CAM (<code>top_conv</code>)
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                f"""
                <div class="nv-glass-panel">
                    <strong class="nv-panel-title" style="font-size:0.98rem;">Offline Platform Components</strong>
                    <p class="nv-panel-meta" style="margin:0.45rem 0 0 0;font-size:0.87rem;line-height:1.65;">
                        <strong>RAG Embeddings:</strong> <code>{kb_meta['embedding_model']}</code> (local CPU)<br>
                        <strong>RAG Vector Store:</strong> FAISS ({kb_meta['chunk_count']} chunks, {len(kb_meta['source_files'])} docs)<br>
                        <strong>3D Engine:</strong> Local MIT Three.js (<code>{three_kb}</code>, offline)<br>
                        <strong>PDF Generator:</strong> ReportLab (A4 preliminary summaries)<br>
                        <strong>External APIs:</strong> None (100% local runtime)
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with t_bench:
        history = _load_json_if_exists(TRAINING_HISTORY_PATH)
        test_eval = _load_json_if_exists(TEST_METRICS_PATH)

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            ui_components.render_kpi_card("Backbone", "EfficientNetB0", "Frozen baseline")
        with k2:
            val_loss = f"{history['best_epoch_metrics']['val_loss']:.4f}" if history else "N/A"
            ui_components.render_kpi_card("Best Val Loss", val_loss, "Epoch 7")
        with k3:
            test_acc = f"{test_eval['metrics']['overall_accuracy'] * 100:.2f}%" if test_eval else "N/A"
            ui_components.render_kpi_card("Test Accuracy", test_acc, "n=826 split")
        with k4:
            macro_f1 = f"{test_eval['metrics']['macro_f1']:.4f}" if test_eval else "N/A"
            ui_components.render_kpi_card("Macro F1", macro_f1, "Image-level only")

        st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
        lcol, rcol = st.columns(2)
        with lcol:
            if TRAINING_CURVES_PATH.is_file():
                st.image(
                    str(TRAINING_CURVES_PATH),
                    caption="Phase 3 Training & Validation Curves",
                    use_container_width=True,
                )
        with rcol:
            if CONFUSION_MATRIX_PATH.is_file():
                st.image(
                    str(CONFUSION_MATRIX_PATH),
                    caption="Phase 4 Held-Out Test Confusion Matrix (n=826)",
                    use_container_width=True,
                )

    with t_wf:
        ui_components.render_workflow_steps()
        st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("### Platform Modules")
            st.markdown(
                """
                - **`preprocessing.py`** — Safe RGB conversion (`L`, `P`, `RGB`, `RGBA`) & `224×224` resize.
                - **`model.py`** — Frozen `EfficientNetB0` checkpoint (`models/efficientnet_b0_baseline_best.keras`).
                - **`heatmap.py`** — Real `tf.GradientTape` Grad-CAM over `top_conv`.
                - **`components/rag_assistant.py`** — Offline `all-MiniLM-L6-v2` + `FAISS` + `LangChain` grounded Q&A.
                - **`components/brain_3d.py`** — Interactive conceptual 3D brain visualization (offline WebGL).
                - **`report.py`** — ReportLab A4 preliminary PDF generator with review summary.
                """
            )
        with c2:
            st.markdown("### Critical Safety Limitations")
            for item in report_module.LIMITATIONS_LIST:
                st.markdown(f"- {item}")


def main() -> None:
    st.set_page_config(
        page_title="NEUROVISION AI - Brain MRI Review Assistant",
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    _init_session_state()
    prefs = st.session_state["ui_prefs"]
    ui_components.inject_custom_css(
        theme_mode=prefs.get("theme_mode", "Deep Navy (Default)"),
        font_scale=prefs.get("font_scale", "Standard (100%)"),
        compact_cards=bool(prefs.get("compact_cards", False)),
    )

    user = st.session_state.get("auth_user")
    if user is None:
        view = st.session_state.get("public_view", "landing")
        if view == "login":
            _render_login_page()
        elif view == "signup":
            _render_signup_page()
        else:
            _render_landing_page()
        return

    nav_options = [
        "🏠 Dashboard",
        "🧠 MRI Analysis",
        "🧊 3D Brain Visualization",
        "💬 RAG Knowledge Assistant",
        "📄 Reports",
        "⚙️ Settings",
    ]
    nav_aliases = {
        "💬 Brain Knowledge Assistant": "💬 RAG Knowledge Assistant",
        "🗂️ Analysis History": "📄 Reports",
        "📄 PDF Reports": "📄 Reports",
        "🧭 Workflow Support": "⚙️ Settings",
        "📊 Model Benchmarks": "⚙️ Settings",
    }

    raw_page = st.session_state.get("nav_page", nav_options[0])
    default_reports_tab = "history" if raw_page == "🗂️ Analysis History" else "reports"
    default_settings_tab = (
        "benchmarks"
        if raw_page == "📊 Model Benchmarks"
        else ("workflow" if raw_page == "🧭 Workflow Support" else "prefs")
    )
    current_page = nav_aliases.get(raw_page, raw_page)
    if current_page not in nav_options:
        current_page = nav_options[0]

    with st.sidebar:
        st.markdown(
            """
            <div class="nv-sidebar-brand">
                <div class="nv-logo-mark">NV</div>
                <div>
                    <h2>NEUROVISION AI</h2>
                    <p>Radiology AI &bull; XAI &bull; Offline RAG</p>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        selected = st.radio(
            "Navigation",
            options=nav_options,
            index=nav_options.index(current_page),
            label_visibility="collapsed",
        )
        # Preserve legacy alias trigger on initial redirect while syncing user clicks cleanly.
        if selected != current_page:
            st.session_state["nav_page"] = selected
            default_reports_tab = "reports"
            default_settings_tab = "prefs"
        elif raw_page not in nav_aliases:
            st.session_state["nav_page"] = selected

        st.markdown("---")
        st.caption(f"Signed in as **{user['full_name']}**\n\n`{user['email']}`")
        if st.button("🚪 Sign Out", use_container_width=True):
            st.session_state["auth_user"] = None
            st.session_state["active_analysis"] = None
            st.session_state["rag_messages"] = []
            st.session_state["public_view"] = "landing"
            st.rerun()
        st.caption(
            "Educational research prototype only. "
            "Not a clinical diagnosis or tumour localization tool."
        )

    if selected == "🏠 Dashboard":
        _render_dashboard_page(user)
    elif selected == "🧠 MRI Analysis":
        _render_mri_analysis_page(user)
    elif selected == "🧊 3D Brain Visualization":
        _render_3d_brain_page()
    elif selected == "💬 RAG Knowledge Assistant":
        _render_rag_page()
    elif selected == "📄 Reports":
        _render_reports_page(user, default_tab=default_reports_tab)
    else:
        _render_settings_page(initial_tab=default_settings_tab)


if __name__ == "__main__":
    main()
