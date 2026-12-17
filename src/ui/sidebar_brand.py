"""3D aerospace sidebar brand card for Mridul Gupta — Flight Dynamics & Astrodynamics."""

from __future__ import annotations

import base64
import functools
from pathlib import Path

import streamlit as st

_ASSET_PATH = Path(__file__).resolve().parents[2] / "assets" / "sidebar_3d_globe.png"


@functools.lru_cache(maxsize=1)
def _build_brand_card_html() -> str:
    img_tag = ""
    if _ASSET_PATH.is_file():
        b64 = base64.b64encode(_ASSET_PATH.read_bytes()).decode("ascii")
        img_tag = (
            f'<img src="data:image/png;base64,{b64}" width="78" height="78" '
            'style="width:78px;height:78px;min-width:78px;object-fit:contain;'
            'filter:drop-shadow(0 5px 12px rgba(14,165,233,0.40));" '
            'alt="3D Earth Orbit" />'
        )
    return (
        "<style>"
        'section[data-testid="stSidebar"] div[data-testid="stSidebarUserContent"]'
        "{padding-top:0.65rem !important;}"
        "</style>"
        '<div style="display:flex;align-items:center;gap:13px;padding:12px 13px;'
        "margin:0 0 10px 0;border-radius:14px;"
        "background:linear-gradient(145deg,#101d34 0%,#091222 100%);"
        "border:1px solid #294160;"
        'box-shadow:0 10px 24px rgba(2,8,20,0.68),inset 0 1px 0 rgba(148,163,184,0.16);">'
        f"{img_tag}"
        '<div style="min-width:0;line-height:1.2;">'
        '<div style="font-size:21px;font-weight:800;color:#ffffff;'
        'letter-spacing:0.025em;text-shadow:0 2px 8px rgba(0,0,0,0.5);">'
        "MRIDUL GUPTA</div>"
        '<div style="font-size:11.5px;font-weight:700;color:#38bdf8;'
        'letter-spacing:0.045em;margin-top:5px;line-height:1.25;">'
        "FLIGHT DYNAMICS &amp; ASTRODYNAMICS</div>"
        '<div style="font-size:11.5px;font-weight:600;color:#cbd5e1;margin-top:5px;'
        'display:flex;align-items:center;gap:7px;">'
        '<span style="display:inline-block;width:8px;height:8px;border-radius:50%;'
        'background:#22c55e;box-shadow:0 0 7px #22c55e;"></span>'
        "<span>OREKIT 3D &middot; IERS 2010</span>"
        "</div></div></div>"
    )


def render_sidebar_brand_header(*, via_sidebar_attr: bool = False) -> None:
    """Render the 3D globe + large MRIDUL GUPTA header card inside Streamlit sidebar."""
    target = st.sidebar if via_sidebar_attr else st
    target.markdown(_build_brand_card_html(), unsafe_allow_html=True)
