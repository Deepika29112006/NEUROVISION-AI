"""Futuristic dark navy / electric blue / white glassmorphism UI components."""

from __future__ import annotations

import html as html_lib
import json
from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go
import streamlit as st

import heatmap as heatmap_module
import report as report_module
from components.result_summary import format_class_label

PROJECT_ROOT = Path(__file__).resolve().parent.parent
UI_PREFS_PATH = PROJECT_ROOT / "app_data" / "ui_preferences.json"
DEFAULT_THEME_NAME = "Deep Navy (Default)"
DEFAULT_FONT_SCALE = "Standard (100%)"

ALLOWED_UPLOAD_EXTENSIONS = (".jpg", ".jpeg", ".png")
MAX_UPLOAD_SIZE_MB = 20.0


THEME_PRESETS: dict[str, dict[str, str]] = {
    "Deep Navy (Default)": {
        "is_light": "false",
        "bg": "radial-gradient(circle at 14% 8%, #0F274D 0%, #071326 48%, #040914 100%)",
        "header_bg": "rgba(5, 11, 24, 0.58)",
        "sidebar": "linear-gradient(180deg, #08152B 0%, #050D1E 100%)",
        "surface": "rgba(13, 28, 56, 0.82)",
        "surface_alt": "rgba(9, 22, 46, 0.88)",
        "border": "rgba(56, 189, 248, 0.22)",
        "border_strong": "rgba(34, 211, 238, 0.55)",
        "text": "#F0F6FF",
        "text_muted": "#B8CBE0",
        "heading": "#F6FAFF",
        "accent": "#22D3EE",
        "accent_soft": "rgba(0, 212, 255, 0.13)",
        "accent_text": "#93EBFF",
        "btn_primary_bg": "linear-gradient(135deg, #22D3EE 0%, #00B8FF 100%)",
        "btn_primary_text": "#041326",
        "btn_sec_text": "#E2F1FF",
        "btn_sec_hover": "rgba(20, 46, 86, 0.90)",
        "uploader_hover": "rgba(16, 38, 74, 0.88)",
        "hero_grad": "linear-gradient(90deg, #FFFFFF 0%, #8BE8FF 52%, #2997FF 100%)",
        "sidebar_text": "#DCE9F8",
        "sidebar_active_bg": "linear-gradient(90deg, rgba(0, 212, 255, 0.20) 0%, rgba(30, 120, 255, 0.14) 100%)",
        "sidebar_active_text": "#FFFFFF",
        "input_bg": "#0B1B36",
        "input_border": "rgba(56, 189, 248, 0.38)",
        "input_text": "#FFFFFF",
        "placeholder": "#93B8E0",
        "cite_bg": "rgba(10, 38, 76, 0.74)",
        "cite_text": "#9EE8FF",
        "disc_bg": "rgba(74, 48, 8, 0.38)",
        "disc_border": "rgba(251, 191, 36, 0.45)",
        "disc_text": "#FDE68A",
        "note_bg": "rgba(10, 44, 88, 0.48)",
        "note_border": "rgba(41, 151, 255, 0.36)",
        "note_text": "#CBEBFF",
        "flag_text": "#FDE68A",
        "done_text": "#A7F3D0",
        "legend_bg": "rgba(11, 25, 50, 0.82)",
        "shadow": "0 8px 24px rgba(0, 10, 30, 0.30)",
        "user_bubble_bg": "linear-gradient(135deg, #175CD3 0%, #0EA5E9 100%)",
        "user_bubble_text": "#FFFFFF",
        "chat_bottom_bg": "rgba(5, 11, 24, 0.96)",
        "chart_plot": "rgba(8, 20, 42, 0.65)",
        "chart_paper": "rgba(13, 28, 56, 0.52)",
        "chart_text": "#E3F2FF",
        "chart_grid": "rgba(56, 189, 248, 0.14)",
        "chart_bar_other": "#2B5B8F",
    },
    "Midnight Charcoal": {
        "is_light": "false",
        "bg": "radial-gradient(circle at 14% 8%, #162238 0%, #0B111C 48%, #06090F 100%)",
        "header_bg": "rgba(8, 12, 20, 0.65)",
        "sidebar": "linear-gradient(180deg, #0E1522 0%, #080C14 100%)",
        "surface": "rgba(18, 26, 40, 0.88)",
        "surface_alt": "rgba(13, 19, 30, 0.92)",
        "border": "rgba(34, 211, 238, 0.20)",
        "border_strong": "rgba(34, 211, 238, 0.55)",
        "text": "#F1F5F9",
        "text_muted": "#BAC6D6",
        "heading": "#F8FAFC",
        "accent": "#22D3EE",
        "accent_soft": "rgba(34, 211, 238, 0.12)",
        "accent_text": "#A5F3FC",
        "btn_primary_bg": "linear-gradient(135deg, #22D3EE 0%, #06B6D4 100%)",
        "btn_primary_text": "#041320",
        "btn_sec_text": "#E2E8F0",
        "btn_sec_hover": "rgba(26, 36, 54, 0.95)",
        "uploader_hover": "rgba(24, 34, 52, 0.95)",
        "hero_grad": "linear-gradient(90deg, #FFFFFF 0%, #A5F3FC 55%, #38BDF8 100%)",
        "sidebar_text": "#DCE6F2",
        "sidebar_active_bg": "linear-gradient(90deg, rgba(34, 211, 238, 0.18) 0%, rgba(14, 165, 233, 0.12) 100%)",
        "sidebar_active_text": "#FFFFFF",
        "input_bg": "#111827",
        "input_border": "rgba(34, 211, 238, 0.34)",
        "input_text": "#F8FAFC",
        "placeholder": "#94A3B8",
        "cite_bg": "rgba(16, 32, 48, 0.85)",
        "cite_text": "#A5F3FC",
        "disc_bg": "rgba(74, 48, 8, 0.38)",
        "disc_border": "rgba(251, 191, 36, 0.45)",
        "disc_text": "#FDE68A",
        "note_bg": "rgba(14, 36, 58, 0.56)",
        "note_border": "rgba(56, 189, 248, 0.36)",
        "note_text": "#BAE6FD",
        "flag_text": "#FDE68A",
        "done_text": "#A7F3D0",
        "legend_bg": "rgba(16, 24, 36, 0.88)",
        "shadow": "0 8px 24px rgba(0, 0, 0, 0.38)",
        "user_bubble_bg": "linear-gradient(135deg, #0E7490 0%, #0284C7 100%)",
        "user_bubble_text": "#FFFFFF",
        "chat_bottom_bg": "rgba(6, 9, 15, 0.96)",
        "chart_plot": "rgba(12, 18, 28, 0.70)",
        "chart_paper": "rgba(18, 26, 40, 0.55)",
        "chart_text": "#E2E8F0",
        "chart_grid": "rgba(34, 211, 238, 0.12)",
        "chart_bar_other": "#3B4F6B",
    },
    "Light White": {
        "is_light": "true",
        "bg": "linear-gradient(180deg, #F8FAFC 0%, #FFFFFF 42%, #F1F5F9 100%)",
        "header_bg": "rgba(255, 255, 255, 0.86)",
        "sidebar": "linear-gradient(180deg, #FFFFFF 0%, #F1F5F9 100%)",
        "surface": "#FFFFFF",
        "surface_alt": "#F8FAFC",
        "border": "#CBD5E1",
        "border_strong": "#0891B2",
        "text": "#0F172A",
        "text_muted": "#334155",
        "heading": "#0F172A",
        "accent": "#0891B2",
        "accent_soft": "rgba(6, 182, 212, 0.12)",
        "accent_text": "#0E7490",
        "btn_primary_bg": "linear-gradient(135deg, #06B6D4 0%, #0891B2 100%)",
        "btn_primary_text": "#FFFFFF",
        "btn_sec_text": "#0F172A",
        "btn_sec_hover": "#E2E8F0",
        "uploader_hover": "#ECFEFF",
        "hero_grad": "linear-gradient(90deg, #0F172A 0%, #0E7490 58%, #0284C7 100%)",
        "sidebar_text": "#1E293B",
        "sidebar_active_bg": "linear-gradient(90deg, rgba(6, 182, 212, 0.16) 0%, rgba(14, 165, 233, 0.08) 100%)",
        "sidebar_active_text": "#0F172A",
        "input_bg": "#FFFFFF",
        "input_border": "#94A3B8",
        "input_text": "#0F172A",
        "placeholder": "#64748B",
        "cite_bg": "#ECFEFF",
        "cite_text": "#0E7490",
        "disc_bg": "#FFFBEB",
        "disc_border": "#D97706",
        "disc_text": "#78350F",
        "note_bg": "#EFF6FF",
        "note_border": "#0284C7",
        "note_text": "#0C4A6E",
        "flag_text": "#92400E",
        "done_text": "#065F46",
        "legend_bg": "#F1F5F9",
        "shadow": "0 4px 16px rgba(15, 23, 42, 0.07)",
        "user_bubble_bg": "linear-gradient(135deg, #0891B2 0%, #0284C7 100%)",
        "user_bubble_text": "#FFFFFF",
        "chat_bottom_bg": "rgba(255, 255, 255, 0.96)",
        "chart_plot": "#F8FAFC",
        "chart_paper": "#FFFFFF",
        "chart_text": "#0F172A",
        "chart_grid": "#CBD5E1",
        "chart_bar_other": "#94A3B8",
    },
    "Pure Black": {
        "is_light": "false",
        "bg": "#000000",
        "header_bg": "rgba(0, 0, 0, 0.88)",
        "sidebar": "#050505",
        "surface": "#0B0B0B",
        "surface_alt": "#111111",
        "border": "rgba(0, 229, 255, 0.24)",
        "border_strong": "#00E5FF",
        "text": "#FFFFFF",
        "text_muted": "#D4D4D8",
        "heading": "#FFFFFF",
        "accent": "#00E5FF",
        "accent_soft": "rgba(0, 229, 255, 0.14)",
        "accent_text": "#7DF9FF",
        "btn_primary_bg": "linear-gradient(135deg, #00E5FF 0%, #00B8D4 100%)",
        "btn_primary_text": "#000000",
        "btn_sec_text": "#FFFFFF",
        "btn_sec_hover": "#1A1A1A",
        "uploader_hover": "#121A1D",
        "hero_grad": "linear-gradient(90deg, #FFFFFF 0%, #67E8F9 55%, #00E5FF 100%)",
        "sidebar_text": "#F4F4F5",
        "sidebar_active_bg": "linear-gradient(90deg, rgba(0, 229, 255, 0.22) 0%, rgba(0, 184, 212, 0.10) 100%)",
        "sidebar_active_text": "#FFFFFF",
        "input_bg": "#0A0A0A",
        "input_border": "rgba(0, 229, 255, 0.42)",
        "input_text": "#FFFFFF",
        "placeholder": "#A1A1AA",
        "cite_bg": "#0C181C",
        "cite_text": "#7DF9FF",
        "disc_bg": "rgba(66, 44, 6, 0.65)",
        "disc_border": "#FBBF24",
        "disc_text": "#FEF08A",
        "note_bg": "rgba(0, 42, 58, 0.55)",
        "note_border": "#00E5FF",
        "note_text": "#CCF7FF",
        "flag_text": "#FEF08A",
        "done_text": "#6EE7B7",
        "legend_bg": "#0E0E0E",
        "shadow": "0 8px 26px rgba(0, 229, 255, 0.08)",
        "user_bubble_bg": "linear-gradient(135deg, #0097A7 0%, #00B8D4 100%)",
        "user_bubble_text": "#000000",
        "chat_bottom_bg": "rgba(0, 0, 0, 0.98)",
        "chart_plot": "#050505",
        "chart_paper": "#0B0B0B",
        "chart_text": "#FFFFFF",
        "chart_grid": "rgba(255, 255, 255, 0.14)",
        "chart_bar_other": "#3F3F46",
    },
}

FONT_SCALE_PRESETS: dict[str, str] = {
    "Compact (94%)": "94%",
    "Standard (100%)": "100%",
    "Comfortable (106%)": "106%",
}


def load_ui_prefs(prefs_path: Path = UI_PREFS_PATH) -> dict[str, Any]:
    """Load persisted appearance preferences safely, falling back to defaults."""
    defaults: dict[str, Any] = {
        "theme_mode": DEFAULT_THEME_NAME,
        "font_scale": DEFAULT_FONT_SCALE,
        "compact_cards": False,
    }
    if not prefs_path.is_file():
        return defaults
    try:
        raw = json.loads(prefs_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return defaults
        theme = raw.get("theme_mode", DEFAULT_THEME_NAME)
        font = raw.get("font_scale", DEFAULT_FONT_SCALE)
        compact = bool(raw.get("compact_cards", False))
        return {
            "theme_mode": theme if theme in THEME_PRESETS else DEFAULT_THEME_NAME,
            "font_scale": font if font in FONT_SCALE_PRESETS else DEFAULT_FONT_SCALE,
            "compact_cards": compact,
        }
    except (OSError, json.JSONDecodeError, ValueError):
        return defaults


def save_ui_prefs(prefs: dict[str, Any], prefs_path: Path = UI_PREFS_PATH) -> dict[str, Any]:
    """Persist appearance preferences locally so they survive browser refreshes."""
    normalized = {
        "theme_mode": (
            prefs.get("theme_mode")
            if prefs.get("theme_mode") in THEME_PRESETS
            else DEFAULT_THEME_NAME
        ),
        "font_scale": (
            prefs.get("font_scale")
            if prefs.get("font_scale") in FONT_SCALE_PRESETS
            else DEFAULT_FONT_SCALE
        ),
        "compact_cards": bool(prefs.get("compact_cards", False)),
    }
    prefs_path.parent.mkdir(parents=True, exist_ok=True)
    prefs_path.write_text(json.dumps(normalized, indent=2), encoding="utf-8")
    return normalized


def _get_active_palette(theme_mode: str | None = None) -> dict[str, str]:
    """Resolve the active theme palette from explicit arg or session state."""
    if theme_mode is None:
        prefs = st.session_state.get("ui_prefs") if hasattr(st, "session_state") else None
        if isinstance(prefs, dict):
            theme_mode = str(prefs.get("theme_mode", DEFAULT_THEME_NAME))
        else:
            theme_mode = DEFAULT_THEME_NAME
    return THEME_PRESETS.get(theme_mode, THEME_PRESETS[DEFAULT_THEME_NAME])


def inject_custom_css(
    theme_mode: str = DEFAULT_THEME_NAME,
    font_scale: str = DEFAULT_FONT_SCALE,
    compact_cards: bool = False,
) -> None:
    """Apply the selected application theme across all pages and Streamlit widgets."""
    palette = THEME_PRESETS.get(theme_mode, THEME_PRESETS[DEFAULT_THEME_NAME])
    root_font = FONT_SCALE_PRESETS.get(font_scale, "100%")
    card_pad = "0.85rem 1.05rem" if compact_cards else "1.15rem 1.35rem"
    is_light = palette["is_light"] == "true"
    color_scheme = "light" if is_light else "dark"

    st.markdown(
        f"""
        <style>
        html {{
            font-size: {root_font};
            color-scheme: {color_scheme};
        }}
        .stApp {{
            background: {palette['bg']};
            color: {palette['text']};
            font-family: "Inter", "Segoe UI", -apple-system, BlinkMacSystemFont, sans-serif;
        }}
        .block-container {{
            padding-top: 1.4rem;
            padding-bottom: 2.2rem;
            max-width: 1320px;
        }}
        [data-testid="stHeader"] {{
            background: {palette['header_bg']};
            backdrop-filter: blur(12px);
        }}
        [data-testid="stHeader"] * {{
            color: {palette['text']};
        }}
        /* Sidebar branding & compact active-page navigation */
        [data-testid="stSidebar"] {{
            background: {palette['sidebar']};
            border-right: 1px solid {palette['border']};
        }}
        [data-testid="stSidebar"] * {{
            color: {palette['sidebar_text']};
        }}
        [data-testid="stSidebar"] [role="radiogroup"] {{
            gap: 0.28rem;
        }}
        [data-testid="stSidebar"] [role="radiogroup"] label {{
            border-radius: 10px;
            padding: 0.48rem 0.72rem;
            border: 1px solid transparent;
            transition: background 0.16s ease, border-color 0.16s ease, transform 0.16s ease;
            cursor: pointer;
        }}
        [data-testid="stSidebar"] [role="radiogroup"] label:hover {{
            background: {palette['accent_soft']};
            border-color: {palette['border']};
        }}
        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{
            background: {palette['sidebar_active_bg']};
            border-color: {palette['border_strong']};
            box-shadow: inset 3px 0 0 {palette['accent']};
        }}
        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {{
            color: {palette['sidebar_active_text']} !important;
            font-weight: 700;
        }}
        [data-testid="stSidebar"] [role="radiogroup"] input[type="radio"] + div {{
            display: none;
        }}
        h1, h2, h3, h4, h5 {{
            color: {palette['heading']} !important;
            letter-spacing: -0.015em;
        }}
        p, li, label, .stCaption, [data-testid="stMarkdownContainer"] p,
        [data-testid="stMarkdownContainer"] li, [data-testid="stCaptionContainer"] p {{
            color: {palette['text_muted']};
        }}
        [data-testid="stMarkdownContainer"] strong {{
            color: {palette['heading']};
        }}
        [data-testid="stMarkdownContainer"] code {{
            background: {palette['accent_soft']};
            color: {palette['accent_text']};
            border-radius: 5px;
            padding: 0.08rem 0.35rem;
        }}
        /* Native form inputs, selectboxes, textareas, forms & tables */
        [data-testid="stForm"] {{
            background: {palette['surface']};
            border: 1px solid {palette['border']};
            border-radius: 16px;
            padding: 1.15rem 1.25rem;
        }}
        [data-testid="stTextInput"] input,
        [data-testid="stTextArea"] textarea,
        [data-baseweb="select"] > div {{
            background: {palette['input_bg']} !important;
            border: 1px solid {palette['input_border']} !important;
            color: {palette['input_text']} !important;
            border-radius: 10px !important;
        }}
        [data-testid="stTextInput"] input::placeholder,
        [data-testid="stTextArea"] textarea::placeholder {{
            color: {palette['placeholder']} !important;
        }}
        [data-baseweb="select"] span,
        [data-baseweb="select"] svg {{
            color: {palette['input_text']} !important;
            fill: {palette['input_text']} !important;
        }}
        [data-baseweb="popover"] ul,
        [data-baseweb="menu"] {{
            background: {palette['input_bg']} !important;
            color: {palette['input_text']} !important;
            border: 1px solid {palette['border']} !important;
        }}
        [data-baseweb="menu"] li {{
            color: {palette['input_text']} !important;
        }}
        [data-testid="stDataFrame"],
        [data-testid="stTable"] {{
            background: {palette['surface']} !important;
            border: 1px solid {palette['border']} !important;
            border-radius: 12px !important;
            overflow: hidden;
        }}
        [data-testid="stAlert"] {{
            background: {palette['surface_alt']} !important;
            border: 1px solid {palette['border']} !important;
            color: {palette['text']} !important;
            border-radius: 12px !important;
        }}
        [data-testid="stAlert"] * {{
            color: {palette['text']} !important;
        }}
        /* Primary buttons: Cyan fill with high-contrast label */
        .stButton > button[kind="primary"],
        [data-testid="stFormSubmitButton"] > button {{
            background: {palette['btn_primary_bg']} !important;
            border: 1px solid {palette['border_strong']} !important;
            color: {palette['btn_primary_text']} !important;
            border-radius: 10px;
            font-weight: 700;
            letter-spacing: 0.01em;
            box-shadow: 0 6px 20px rgba(0, 184, 212, 0.22);
            transition: transform 0.18s ease, box-shadow 0.18s ease, filter 0.18s ease;
        }}
        .stButton > button[kind="primary"] p,
        .stButton > button[kind="primary"] span,
        [data-testid="stFormSubmitButton"] > button p,
        [data-testid="stFormSubmitButton"] > button span {{
            color: {palette['btn_primary_text']} !important;
            font-weight: 700;
        }}
        .stButton > button[kind="primary"]:hover,
        [data-testid="stFormSubmitButton"] > button:hover {{
            box-shadow: 0 8px 26px rgba(0, 212, 255, 0.36);
            transform: translateY(-1px);
            filter: brightness(1.05);
        }}
        .stButton > button[kind="secondary"] {{
            background: {palette['surface']};
            border: 1px solid {palette['border']};
            color: {palette['btn_sec_text']};
            border-radius: 10px;
            font-weight: 600;
            transition: all 0.18s ease;
        }}
        .stButton > button[kind="secondary"] p,
        .stButton > button[kind="secondary"] span {{
            color: {palette['btn_sec_text']};
        }}
        .stButton > button[kind="secondary"]:hover {{
            border-color: {palette['accent']};
            background: {palette['btn_sec_hover']};
            transform: translateY(-1px);
        }}
        .stDownloadButton > button {{
            background: {palette['btn_primary_bg']} !important;
            color: {palette['btn_primary_text']} !important;
            border: 1px solid {palette['border_strong']} !important;
            border-radius: 10px;
            font-weight: 700;
        }}
        .stDownloadButton > button p,
        .stDownloadButton > button span {{
            color: {palette['btn_primary_text']} !important;
            font-weight: 700;
        }}
        /* Styled drag-and-drop MRI uploader */
        [data-testid="stFileUploader"] section {{
            background: {palette['surface']};
            border: 1.5px dashed {palette['border_strong']};
            border-radius: 16px;
            padding: 1.55rem 1.4rem;
            transition: border-color 0.2s ease, background 0.2s ease;
        }}
        [data-testid="stFileUploader"] section * {{
            color: {palette['text_muted']};
        }}
        [data-testid="stFileUploader"] section:hover {{
            border-color: {palette['accent']};
            background: {palette['uploader_hover']};
        }}
        [data-testid="stFileUploader"] button {{
            background: {palette['accent_soft']};
            color: {palette['accent_text']};
            border: 1px solid {palette['border_strong']};
            border-radius: 8px;
        }}
        /* Tabs & Expanders */
        [data-testid="stTabs"] button {{
            color: {palette['text_muted']};
            font-weight: 600;
        }}
        [data-testid="stTabs"] button[aria-selected="true"] {{
            color: {palette['accent']} !important;
        }}
        [data-testid="stExpander"] {{
            background: {palette['surface']};
            border: 1px solid {palette['border']};
            border-radius: 12px;
        }}
        [data-testid="stExpander"] summary * {{
            color: {palette['heading']} !important;
        }}
        /* Design tokens & cards */
        .nv-pill {{
            display: inline-block;
            background: {palette['accent_soft']};
            color: {palette['accent_text']};
            border: 1px solid {palette['border_strong']};
            border-radius: 999px;
            padding: 0.24rem 0.82rem;
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.055em;
            text-transform: uppercase;
            margin-bottom: 0.65rem;
        }}
        .nv-hero-title {{
            font-size: 2.85rem;
            font-weight: 800;
            letter-spacing: -0.025em;
            margin: 0.15rem 0 0.55rem 0;
            background: {palette['hero_grad']};
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            line-height: 1.08;
        }}
        .nv-hero-sub {{
            color: {palette['text_muted']};
            font-size: 1.02rem;
            line-height: 1.62;
            margin-bottom: 1.1rem;
        }}
        .nv-hero-sub strong {{
            color: {palette['heading']};
        }}
        .nv-glass-panel {{
            background: {palette['surface']};
            border: 1px solid {palette['border']};
            border-radius: 16px;
            padding: {card_pad};
            box-shadow: {palette['shadow']};
            margin-bottom: 0.9rem;
            color: {palette['text']};
        }}
        .nv-panel-title {{
            color: {palette['heading']};
            font-size: 1.02rem;
            font-weight: 700;
        }}
        .nv-panel-meta {{
            color: {palette['text_muted']};
            font-size: 0.86rem;
            line-height: 1.6;
        }}
        .nv-panel-body {{
            color: {palette['text']};
            font-size: 0.89rem;
            line-height: 1.55;
        }}
        .nv-panel-accent {{
            color: {palette['accent_text']};
            font-size: 0.88rem;
            font-weight: 600;
        }}
        .nv-topbar {{
            background: {palette['surface']};
            border: 1px solid {palette['border']};
            border-radius: 16px;
            padding: 1rem 1.35rem;
            margin-bottom: 0.95rem;
            box-shadow: {palette['shadow']};
            display: flex;
            flex-wrap: wrap;
            gap: 0.6rem;
            justify-content: space-between;
            align-items: center;
        }}
        .nv-topbar-title {{
            font-size: 1.38rem;
            font-weight: 700;
            color: {palette['heading']};
            margin: 0;
        }}
        .nv-topbar-sub {{
            font-size: 0.86rem;
            color: {palette['text_muted']};
            margin: 0.18rem 0 0 0;
        }}
        .nv-kpi-card {{
            background: {palette['surface']};
            border: 1px solid {palette['border']};
            border-top: 3px solid {palette['accent']};
            border-radius: 14px;
            padding: 1.02rem 1.15rem;
            box-shadow: {palette['shadow']};
            transition: transform 0.16s ease, border-color 0.16s ease;
            height: 100%;
        }}
        .nv-kpi-card:hover {{
            transform: translateY(-2px);
            border-color: {palette['border_strong']};
        }}
        .nv-kpi-label {{
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.065em;
            color: {palette['accent_text']};
            margin-bottom: 0.3rem;
        }}
        .nv-kpi-value {{
            font-size: 1.56rem;
            font-weight: 800;
            color: {palette['heading']};
            line-height: 1.2;
        }}
        .nv-kpi-note {{
            font-size: 0.78rem;
            color: {palette['text_muted']};
            margin-top: 0.24rem;
        }}
        .nv-feature-card {{
            background: {palette['surface']};
            border: 1px solid {palette['border']};
            border-radius: 14px;
            padding: 1.12rem 1.18rem;
            box-shadow: {palette['shadow']};
            transition: transform 0.16s ease, border-color 0.16s ease;
            height: 100%;
        }}
        .nv-feature-card:hover {{
            transform: translateY(-2px);
            border-color: {palette['border_strong']};
        }}
        .nv-feature-card h4 {{
            color: {palette['heading']} !important;
            margin: 0.25rem 0 0.4rem 0;
            font-size: 0.98rem;
        }}
        .nv-feature-card p {{
            color: {palette['text_muted']};
            font-size: 0.86rem;
            line-height: 1.48;
            margin: 0;
        }}
        .nv-empty-state {{
            background: {palette['surface_alt']};
            border: 1px dashed {palette['border_strong']};
            border-radius: 14px;
            padding: 1.65rem 1.25rem;
            text-align: center;
            color: {palette['text_muted']};
            margin: 0.4rem 0 0.9rem 0;
        }}
        .nv-empty-state strong {{
            color: {palette['heading']};
            display: block;
            font-size: 0.98rem;
            margin-bottom: 0.3rem;
        }}
        .nv-section-kicker {{
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: {palette['accent']};
            margin: 1.05rem 0 0.18rem 0;
        }}
        .nv-legend-row {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin: 0.45rem 0 0.65rem 0;
        }}
        .nv-legend-chip {{
            display: inline-flex;
            align-items: center;
            gap: 0.42rem;
            padding: 0.26rem 0.68rem;
            border-radius: 999px;
            font-size: 0.77rem;
            color: {palette['text']};
            background: {palette['legend_bg']};
            border: 1px solid {palette['border']};
        }}
        .nv-dot {{
            width: 9px;
            height: 9px;
            border-radius: 999px;
            display: inline-block;
        }}
        .nv-summary-box {{
            background: {palette['surface_alt']};
            border: 1px solid {palette['border']};
            border-left: 4px solid {palette['accent']};
            border-radius: 12px;
            padding: 0.98rem 1.15rem;
            color: {palette['text']};
            font-size: 0.91rem;
            line-height: 1.56;
            margin: 0.5rem 0 0.85rem 0;
        }}
        .nv-disclaimer {{
            background: {palette['disc_bg']};
            border: 1px solid {palette['disc_border']};
            border-left: 4px solid {palette['disc_border']};
            border-radius: 10px;
            padding: 0.72rem 0.95rem;
            color: {palette['disc_text']};
            font-size: 0.83rem;
            line-height: 1.45;
            margin-bottom: 0.95rem;
        }}
        .nv-disclaimer strong {{
            color: {palette['disc_text']};
        }}
        .nv-gradcam-note {{
            background: {palette['note_bg']};
            border: 1px solid {palette['note_border']};
            border-left: 4px solid {palette['note_border']};
            border-radius: 10px;
            padding: 0.7rem 0.92rem;
            color: {palette['note_text']};
            font-size: 0.83rem;
            margin: 0.5rem 0 0.85rem 0;
        }}
        .nv-gradcam-note strong {{
            color: {palette['note_text']};
        }}
        .nv-step-card {{
            background: {palette['surface']};
            border: 1px solid {palette['border']};
            border-radius: 12px;
            padding: 0.9rem 0.75rem;
            text-align: center;
            height: 100%;
        }}
        .nv-step-num {{
            display: inline-block;
            width: 28px;
            height: 28px;
            line-height: 28px;
            border-radius: 50%;
            background: {palette['btn_primary_bg']};
            color: {palette['btn_primary_text']};
            font-weight: 800;
            font-size: 0.82rem;
            margin-bottom: 0.35rem;
        }}
        .nv-step-title {{
            font-weight: 700;
            color: {palette['heading']};
            font-size: 0.88rem;
            margin-bottom: 0.22rem;
        }}
        .nv-step-desc {{
            color: {palette['text_muted']};
            font-size: 0.78rem;
            line-height: 1.38;
        }}
        .nv-sidebar-brand {{
            padding: 0.25rem 0.1rem 0.78rem 0.1rem;
            border-bottom: 1px solid {palette['border']};
            margin-bottom: 0.72rem;
            display: flex;
            align-items: center;
            gap: 0.6rem;
        }}
        .nv-logo-mark {{
            width: 36px;
            height: 36px;
            border-radius: 10px;
            background: {palette['btn_primary_bg']};
            display: flex;
            align-items: center;
            justify-content: center;
            color: {palette['btn_primary_text']};
            font-weight: 900;
            font-size: 0.95rem;
            flex-shrink: 0;
            box-shadow: 0 4px 14px rgba(0, 184, 212, 0.28);
        }}
        .nv-sidebar-brand h2 {{
            color: {palette['heading']} !important;
            font-size: 1.12rem;
            font-weight: 800;
            margin: 0;
            line-height: 1.1;
        }}
        .nv-sidebar-brand p {{
            color: {palette['accent_text']} !important;
            font-size: 0.73rem;
            margin: 0.14rem 0 0 0;
        }}
        .nv-status-badge {{
            display: inline-block;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
            background: {palette['accent_soft']};
            border: 1px solid {palette['border_strong']};
            color: {palette['accent_text']};
        }}
        .nv-status-flag {{
            background: rgba(251, 191, 36, 0.18);
            border: 1px solid rgba(217, 119, 6, 0.55);
            color: {palette['flag_text']};
        }}
        .nv-status-done {{
            background: rgba(16, 185, 129, 0.18);
            border: 1px solid rgba(16, 185, 129, 0.55);
            color: {palette['done_text']};
        }}
        .nv-cite {{
            font-size: 0.78rem;
            color: {palette['cite_text']};
            background: {palette['cite_bg']};
            border: 1px solid {palette['border']};
            border-radius: 8px;
            padding: 0.32rem 0.62rem;
            margin-top: 0.35rem;
            display: inline-block;
            margin-right: 0.38rem;
            word-break: break-word;
        }}
        /* High-contrast chat bubbles & input */
        .nv-chat-row {{
            display: flex;
            width: 100%;
            margin: 0.55rem 0;
        }}
        .nv-chat-row-user {{
            justify-content: flex-end;
        }}
        .nv-chat-row-assistant {{
            justify-content: flex-start;
        }}
        .nv-chat-user-bubble {{
            max-width: 78%;
            background: {palette['user_bubble_bg']};
            border: 1px solid {palette['border_strong']};
            color: {palette['user_bubble_text']};
            border-radius: 16px 16px 4px 16px;
            padding: 0.8rem 1.05rem;
            box-shadow: {palette['shadow']};
            white-space: pre-wrap;
            overflow-wrap: anywhere;
            word-break: break-word;
            font-size: 0.94rem;
            line-height: 1.5;
        }}
        .nv-chat-role {{
            font-size: 0.71rem;
            font-weight: 700;
            letter-spacing: 0.055em;
            text-transform: uppercase;
            margin-bottom: 0.28rem;
            opacity: 0.92;
        }}
        .nv-chat-role-user {{
            color: {palette['user_bubble_text']};
        }}
        .nv-chat-role-assistant {{
            color: {palette['accent']};
        }}
        [data-testid="stChatMessage"] {{
            background: {palette['surface_alt']} !important;
            border: 1px solid {palette['border']} !important;
            border-radius: 16px !important;
            padding: 0.9rem 1.1rem !important;
            margin-bottom: 0.55rem !important;
            color: {palette['text']} !important;
        }}
        [data-testid="stChatMessage"] p,
        [data-testid="stChatMessage"] li,
        [data-testid="stChatMessage"] span {{
            color: {palette['text']} !important;
            overflow-wrap: anywhere;
            word-break: break-word;
            line-height: 1.55;
        }}
        [data-testid="stChatInput"],
        [data-testid="stBottom"] {{
            background: {palette['chat_bottom_bg']} !important;
        }}
        [data-testid="stChatInput"] > div {{
            background: {palette['input_bg']} !important;
            border: 1.5px solid {palette['accent']} !important;
            border-radius: 14px !important;
        }}
        [data-testid="stChatInput"] textarea {{
            color: {palette['input_text']} !important;
            caret-color: {palette['accent']} !important;
            background: transparent !important;
            font-size: 0.95rem !important;
        }}
        [data-testid="stChatInput"] textarea::placeholder {{
            color: {palette['placeholder']} !important;
            opacity: 1 !important;
        }}
        [data-testid="stChatInput"] button {{
            color: {palette['accent']} !important;
        }}
        /* Responsive adjustments */
        @media (max-width: 900px) {{
            .nv-hero-title {{
                font-size: 2.15rem;
            }}
            .nv-chat-user-bubble {{
                max-width: 92%;
            }}
            .block-container {{
                padding-left: 1rem;
                padding-right: 1rem;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str, badge: str | None = None) -> None:
    """Render a frosted glass top page header bar."""
    badge_html = (
        f'<span class="nv-pill" style="margin:0;">{badge}</span>'
        if badge
        else ""
    )
    st.markdown(
        f"""
        <div class="nv-topbar">
            <div>
                <div class="nv-topbar-title">{title}</div>
                <div class="nv-topbar-sub">{subtitle}</div>
            </div>
            <div>{badge_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_disclaimer_banner() -> None:
    """Display the prominent clinical/research disclaimer banner."""
    st.markdown(
        f'<div class="nv-disclaimer"><strong>Medical &amp; Research Disclaimer:</strong> '
        f"{report_module.DISCLAIMER_TEXT}</div>",
        unsafe_allow_html=True,
    )


def render_gradcam_notice() -> None:
    """Display the explicit Grad-CAM attention visualization notice."""
    st.markdown(
        f'<div class="nv-gradcam-note"><strong>Explainability Notice:</strong> '
        f"{heatmap_module.GRADCAM_DISCLAIMER}</div>",
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str | int, note: str = "") -> None:
    """Render a frosted glass KPI card."""
    note_html = f'<div class="nv-kpi-note">{note}</div>' if note else ""
    st.markdown(
        f"""
        <div class="nv-kpi-card">
            <div class="nv-kpi-label">{label}</div>
            <div class="nv-kpi-value">{value}</div>
            {note_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_feature_card(icon: str, title: str, description: str) -> None:
    """Render a glass feature highlight card."""
    st.markdown(
        f"""
        <div class="nv-feature-card">
            <div style="font-size:1.45rem;">{icon}</div>
            <h4>{title}</h4>
            <p>{description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_status_badge(status: str) -> str:
    """Return an HTML badge snippet for a human review status."""
    extra = ""
    if status == "Flagged for Priority Review":
        extra = " nv-status-flag"
    elif status == "Reviewed":
        extra = " nv-status-done"
    return f'<span class="nv-status-badge{extra}">{status}</span>'


def validate_uploaded_file(uploaded_file: Any) -> tuple[bool, str]:
    """Validate extension, non-emptiness, and file size of a Streamlit upload."""
    if uploaded_file is None:
        return False, "No file uploaded."

    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix not in ALLOWED_UPLOAD_EXTENSIONS:
        return (
            False,
            f"Unsupported file format '{suffix}'. Please upload a JPG, JPEG, or PNG image.",
        )

    size_bytes = getattr(uploaded_file, "size", 0) or 0
    if size_bytes <= 0:
        return False, "The uploaded file appears to be empty."

    max_bytes = int(MAX_UPLOAD_SIZE_MB * 1024 * 1024)
    if size_bytes > max_bytes:
        return (
            False,
            f"File exceeds maximum allowed size of {MAX_UPLOAD_SIZE_MB:.0f} MB.",
        )

    return True, ""


def render_empty_state(title: str, message: str) -> None:
    """Render a clean, modern dark-navy empty-state card."""
    st.markdown(
        f"""
        <div class="nv-empty-state">
            <strong>{html_lib.escape(title)}</strong>
            <span>{html_lib.escape(message)}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_kicker(kicker: str, title: str) -> None:
    """Render a crisp uppercase cyan kicker above a section heading."""
    st.markdown(
        f'<div class="nv-section-kicker">{html_lib.escape(kicker)}</div>',
        unsafe_allow_html=True,
    )
    st.markdown(f"### {title}")


def render_marker_legend() -> None:
    """Render a compact color legend for the illustrative 3D tumour markers."""
    st.markdown(
        """
        <div class="nv-legend-row">
            <span class="nv-legend-chip"><span class="nv-dot" style="background:#FF3030;"></span>Glioma (Red)</span>
            <span class="nv-legend-chip"><span class="nv-dot" style="background:#FF5D8F;"></span>Meningioma (Pink)</span>
            <span class="nv-legend-chip"><span class="nv-dot" style="background:#B57BFF;"></span>Pituitary (Violet)</span>
            <span class="nv-legend-chip"><span class="nv-dot" style="background:rgba(148,163,184,0.45);border:1px solid #94A3B8;"></span>No Tumor (No marker)</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_category_distribution_chart(
    counts_by_class: dict[str, int],
    theme_mode: str | None = None,
) -> go.Figure:
    """Build a theme-aware Plotly chart from genuine per-user prediction counts."""
    palette = _get_active_palette(theme_mode)
    ordered_keys = ["glioma", "meningioma", "pituitary", "notumor"]
    color_map = {
        "glioma": "#FF3030",
        "meningioma": "#FF5D8F",
        "pituitary": "#B57BFF",
        "notumor": palette["accent"],
    }
    labels = [format_class_label(k) for k in ordered_keys]
    values = [int(counts_by_class.get(k, 0)) for k in ordered_keys]
    colors = [color_map[k] for k in ordered_keys]

    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=values,
                marker=dict(color=colors, line=dict(color=palette["border"], width=1)),
                text=[str(v) for v in values],
                textposition="outside",
                textfont=dict(color=palette["chart_text"], size=12),
                hovertemplate="%{x}: %{y} scan(s)<extra></extra>",
            )
        ]
    )
    max_val = max(values) if values else 0
    fig.update_layout(
        title=dict(
            text="Analyzed Scans by Predicted Category (Actual Account Data)",
            font=dict(color=palette["chart_text"], size=14),
        ),
        xaxis=dict(color=palette["chart_text"], showgrid=False),
        yaxis=dict(
            title="Scans",
            dtick=1 if max_val <= 10 else None,
            range=[0, max(3, max_val + 1.2)],
            gridcolor=palette["chart_grid"],
            color=palette["chart_text"],
        ),
        height=275,
        margin=dict(l=18, r=18, t=46, b=28),
        plot_bgcolor=palette["chart_plot"],
        paper_bgcolor=palette["chart_paper"],
        font=dict(color=palette["chart_text"]),
    )
    return fig


def build_probability_chart(
    probabilities: dict[str, float],
    predicted_class: str,
    theme_mode: str | None = None,
) -> go.Figure:
    """Build a theme-aware Plotly bar chart for 4 class softmax scores."""
    palette = _get_active_palette(theme_mode)
    ordered = sorted(probabilities.items(), key=lambda item: float(item[1]))
    labels = [format_class_label(item[0]) for item in ordered]
    values = [round(float(item[1]) * 100.0, 2) for item in ordered]
    bar_colors = [
        palette["accent"] if item[0] == predicted_class else palette["chart_bar_other"]
        for item in ordered
    ]

    fig = go.Figure(
        data=[
            go.Bar(
                x=values,
                y=labels,
                orientation="h",
                marker_color=bar_colors,
                text=[f"{v:.2f}%" for v in values],
                textposition="outside",
                textfont=dict(color=palette["chart_text"]),
                hovertemplate="%{y}: %{x:.2f}%<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title=dict(
            text="Model Softmax Scores (Not Clinical Certainty)",
            font=dict(color=palette["chart_text"]),
        ),
        xaxis=dict(
            title="Score (%)",
            range=[0, 118],
            gridcolor=palette["chart_grid"],
            color=palette["chart_text"],
        ),
        yaxis=dict(title="Image Category", color=palette["chart_text"]),
        height=290,
        margin=dict(l=16, r=24, t=46, b=34),
        plot_bgcolor=palette["chart_plot"],
        paper_bgcolor=palette["chart_paper"],
        font=dict(color=palette["chart_text"]),
    )
    return fig


def render_prediction_cards(prediction: dict[str, Any], review_status: str | None = None) -> None:
    """Render top prediction KPI cards and non-certainty warning."""
    display_name = format_class_label(prediction["predicted_class"])
    col1, col2, col3 = st.columns(3)
    with col1:
        render_kpi_card("Predicted Category", display_name, "Image-level pattern class")
    with col2:
        render_kpi_card(
            "Top Softmax Score",
            f"{prediction['confidence'] * 100.0:.2f}%",
            "Uncalibrated — not clinical certainty",
        )
    with col3:
        status_label = review_status or "Pending Review"
        render_kpi_card("Workflow Status", status_label, "Radiologist makes final decision")
    st.warning(
        "Probability scores reflect uncalibrated neural-network outputs only — "
        "they are **not** clinical certainty or a confirmed medical diagnosis."
    )


def render_result_summary_box(summary_text: str) -> None:
    """Render a frosted glass cautious summary box."""
    st.markdown(
        f'<div class="nv-summary-box"><strong>AI-Assisted Review Summary:</strong><br>{summary_text}</div>',
        unsafe_allow_html=True,
    )


def render_structured_summary(review_summary: dict[str, Any]) -> None:
    """Render the full 7-field AI-Assisted Radiologist Review Summary."""
    badge = render_status_badge(str(review_summary["review_status"]))
    st.markdown(
        f"""
        <div class="nv-glass-panel">
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.65rem;flex-wrap:wrap;gap:0.4rem;">
                <strong class="nv-panel-title">Structured AI-Assisted Radiologist Review Summary</strong>
                {badge}
            </div>
            <p class="nv-panel-meta" style="margin:0.25rem 0;"><strong>Uploaded Image:</strong> {review_summary['uploaded_image_info']}</p>
            <p class="nv-panel-meta" style="margin:0.25rem 0;"><strong>Predicted Category:</strong> {review_summary['predicted_category']}</p>
            <p class="nv-panel-meta" style="margin:0.25rem 0;"><strong>Grad-CAM Reference:</strong> {review_summary['gradcam_reference']}</p>
            <p class="nv-panel-body" style="margin:0.45rem 0 0.25rem 0;"><strong>Cautious Interpretation:</strong> {review_summary['cautious_interpretation']}</p>
            <p class="nv-panel-accent" style="margin:0.45rem 0 0 0;"><strong>Radiologist Review Recommendation:</strong> {review_summary['radiologist_recommendation']}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_side_by_side_images(
    original_image: np.ndarray,
    overlay_image: np.ndarray,
    alpha: float,
    layer_name: str,
) -> None:
    """Display the uploaded MRI and Grad-CAM attention overlay side by side."""
    col_left, col_right = st.columns(2)
    with col_left:
        st.image(
            original_image,
            caption="Original Uploaded MRI (Converted to RGB)",
            use_container_width=True,
        )
    with col_right:
        st.image(
            overlay_image,
            caption=(
                f"Grad-CAM Attention Overlay (layer: {layer_name}, opacity: {alpha:.2f}) "
                "— NOT tumour segmentation or confirmed location"
            ),
            use_container_width=True,
        )
    render_gradcam_notice()


def render_workflow_steps() -> None:
    """Render the visual 6-step intelligent review workflow."""
    steps = [
        ("1", "Upload MRI", "JPG, JPEG, or PNG validated for readability."),
        ("2", "Preprocess", "Safe RGB conversion, 224×224 float32."),
        ("3", "EfficientNetB0", "4-class image-level softmax scores."),
        ("4", "Grad-CAM", "Relative AI attention overlay (top_conv)."),
        ("5", "RAG & PDF", "Grounded Q&A + ReportLab summary PDF."),
        ("6", "Radiologist", "Final human clinical interpretation."),
    ]
    cols = st.columns(len(steps))
    for col, (num, title, desc) in zip(cols, steps):
        with col:
            st.markdown(
                f"""
                <div class="nv-step-card">
                    <div class="nv-step-num">{num}</div>
                    <div class="nv-step-title">{title}</div>
                    <div class="nv-step-desc">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_citations(sources: list[dict[str, Any]]) -> None:
    """Render compact citation chips for RAG retrieved documents."""
    if not sources:
        return
    chips = "".join(
        f'<span class="nv-cite">📚 {html_lib.escape(str(s["source_file"]))} • '
        f'{html_lib.escape(str(s["section"]))} (sim {float(s["similarity"]):.2f})</span>'
        for s in sources
    )
    st.markdown(f"<div style='margin-top:0.35rem;'>{chips}</div>", unsafe_allow_html=True)


def render_user_chat_bubble(question: str) -> None:
    """Render a high-contrast, properly wrapped user question bubble."""
    safe_text = html_lib.escape(str(question))
    st.markdown(
        f"""
        <div class="nv-chat-row nv-chat-row-user">
            <div class="nv-chat-user-bubble">
                <div class="nv-chat-role nv-chat-role-user">You</div>
                {safe_text}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_assistant_chat_bubble(
    content: str,
    sources: list[dict[str, Any]] | None = None,
) -> None:
    """Render a dark-navy assistant response bubble with clear citations below."""
    with st.chat_message("assistant", avatar="🧠"):
        st.markdown(
            '<div class="nv-chat-role nv-chat-role-assistant">NEUROVISION Brain Assistant</div>',
            unsafe_allow_html=True,
        )
        st.markdown(str(content))
        if sources:
            render_citations(sources)


def render_rag_review_summary(rag_summary: dict[str, Any]) -> None:
    """Render the RAG-grounded preliminary review summary card."""
    palette = _get_active_palette()
    badge = render_status_badge(str(rag_summary["radiologist_review_status"]))
    safe_cat = html_lib.escape(str(rag_summary["predicted_category"]))
    safe_conf = html_lib.escape(str(rag_summary["model_confidence_pct"]))
    safe_disc = html_lib.escape(str(rag_summary["disclaimer"]))

    if rag_summary.get("fallback_used"):
        info_html = (
            f'<p style="color:{palette["flag_text"]};margin:0.35rem 0;">'
            f'<strong>Fallback Notice:</strong> {html_lib.escape(str(rag_summary["fallback_message"]))}</p>'
        )
    else:
        items_html = "".join(
            f"<li>{html_lib.escape(str(line))}</li>"
            for line in rag_summary.get("relevant_medical_information", [])
        )
        info_html = f'<ul class="nv-panel-body" style="margin:0.3rem 0 0.6rem 1.2rem;">{items_html}</ul>'

    lim_html = "".join(
        f"<li>{html_lib.escape(str(line))}</li>"
        for line in rag_summary.get("prediction_limitations", [])
    )

    st.markdown(
        f"""
        <div class="nv-glass-panel" style="border-left:4px solid {palette['accent']};">
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.55rem;flex-wrap:wrap;gap:0.4rem;">
                <strong class="nv-panel-title">RAG-Grounded Preliminary Review Summary</strong>
                {badge}
            </div>
            <p class="nv-panel-meta" style="margin:0.2rem 0;">
                <strong>AI Predicted Category:</strong> {safe_cat} &nbsp;&bull;&nbsp;
                <strong>Model Confidence (Softmax):</strong> {safe_conf}
                <span>(not clinical certainty)</span>
            </p>
            <p class="nv-panel-accent" style="margin:0.55rem 0 0.2rem 0;"><strong>Retrieved Medical Reference Context:</strong></p>
            {info_html}
            <p class="nv-panel-accent" style="margin:0.5rem 0 0.2rem 0;"><strong>Prediction Limitations:</strong></p>
            <ul class="nv-panel-meta" style="margin:0.25rem 0 0.5rem 1.2rem;">{lim_html}</ul>
            <p style="margin:0.4rem 0 0 0;font-size:0.8rem;color:{palette['disc_text']};"><em>{safe_disc}</em></p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if rag_summary.get("source_references"):
        render_citations(rag_summary["source_references"])
