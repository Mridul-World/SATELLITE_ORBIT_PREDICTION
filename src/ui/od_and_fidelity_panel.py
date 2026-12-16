"""Satellite Operator Tab, Moving Orbit Visualizer, Ground-Track CSV, OD & 1-Yr Decay UI."""

from __future__ import annotations

import json
import math
import re
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx

from src.input_handlers.models import SatelliteInput, Vector3D
from src.orbit.orbit_determination import (
    PositionObservation,
    run_batch_ls_orbit_determination,
)
from src.propagation import numerical_propagator as num_mod

MU_EARTH = 3.986004418e14
RE_WGS84 = 6378137.0
YEAR_SECONDS = 365.25 * 86400.0
CHENNAI_LAT = 13.082
CHENNAI_LON = 80.270
CHENNAI_ALT_M = 50.0

OPERATOR_EXTRA_MODES: tuple[str, ...] = (
    "Keplerian Elements (6-DOF)",
    "Equinoctial Elements (GEO/MEO)",
    "Geodetic / Launch Injection (SECO)",
    "CCSDS OMM (JSON / XML + Live NORAD)",
    "CCSDS OEM Ephemeris",
)


def render_sidebar_operator_input_block(
    mode_label: str,
) -> tuple[str, str, str, float, float, float, float, float, float]:
    """Render all satellite-operator input formats directly inside the left sidebar."""
    live_defaults = st.session_state.get("orekit_live_params", {})
    default_name = str(live_defaults.get("name", "SAT-OPS-01"))
    default_epoch = str(live_defaults.get("epoch", "2026-12-16T06:00:00Z"))
    fallback_tuple = (
        default_name,
        default_epoch,
        "GCRF",
        6878137.0,
        0.0,
        0.0,
        0.0,
        -980.47,
        7549.20,
    )

    if mode_label == "CCSDS OMM (JSON / XML + Live NORAD)":
        omm_src = st.radio(
            "OMM Source",
            ["Live CelesTrak Fetch (NORAD ID)", "Paste OMM JSON / XML"],
            horizontal=True,
            key="sb_op_omm_src",
        )
        if omm_src.startswith("Live"):
            cat_sel = st.selectbox(
                "Catalog Satellite",
                list(LIVE_SATELLITE_CATALOG.keys()),
                key="sb_op_omm_cat",
            )
            norad_id = LIVE_SATELLITE_CATALOG[cat_sel]
            if norad_id == 0:
                norad_id = int(
                    st.number_input(
                        "NORAD Catalog ID",
                        min_value=1,
                        max_value=999999999,
                        value=44804,
                        step=1,
                        key="sb_op_omm_nid",
                    )
                )
            wire_fmt = st.selectbox(
                "OMM Wire Format",
                ["CCSDS OMM JSON", "CCSDS OMM XML"],
                key="sb_op_omm_wire",
            )
            if st.button(
                "🌐 Fetch Live OMM State",
                use_container_width=True,
                key="sb_op_fetch_btn",
            ):
                with st.spinner(f"Fetching live {wire_fmt} for NORAD {norad_id}..."):
                    try:
                        b_live = _fetch_live_celestrak_bundle(norad_id, wire_fmt)
                        st.session_state["sb_op_cached_omm"] = b_live
                    except (
                        urllib.error.URLError,
                        TimeoutError,
                        ValueError,
                        KeyError,
                        json.JSONDecodeError,
                        OSError,
                    ) as exc:
                        st.error(f"CelesTrak fetch failed: {exc}")

            cached = st.session_state.get("sb_op_cached_omm")
            if cached is not None:
                s_in: SatelliteInput = cached["satellite_input"]
                st.caption(
                    f"Loaded {s_in.satellite_name} | Alt {cached['mean_alt_km']:,.1f} km | "
                    f"Speed {cached['speed_km_s']:.3f} km/s"
                )
                return (
                    s_in.satellite_name,
                    s_in.epoch,
                    "GCRF",
                    float(s_in.position_m.x),
                    float(s_in.position_m.y),
                    float(s_in.position_m.z),
                    float(s_in.velocity_m_s.x),
                    float(s_in.velocity_m_s.y),
                    float(s_in.velocity_m_s.z),
                )
            st.info(
                "Click **🌐 Fetch Live OMM State** above, then click **Propagate**."
            )
            return fallback_tuple

        paste_fmt = st.selectbox(
            "OMM Format", ["CCSDS OMM JSON", "CCSDS OMM XML"], key="sb_op_omm_pfmt"
        )
        sample_omm = (
            json.dumps(
                {
                    "OBJECT_NAME": "CARTOSAT-3",
                    "NORAD_CAT_ID": 44804,
                    "EPOCH": "2026-12-16T06:00:00.000Z",
                    "MEAN_MOTION": 15.192415,
                    "ECCENTRICITY": 0.00112,
                    "INCLINATION": 97.5012,
                    "RA_OF_ASC_NODE": 58.24,
                    "ARG_OF_PERICENTER": 112.40,
                    "MEAN_ANOMALY": 247.80,
                },
                indent=2,
            )
            if paste_fmt == "CCSDS OMM JSON"
            else (
                '<?xml version="1.0" encoding="UTF-8"?>\n'
                '<omm id="CCSDS_OMM_VERS" version="2.0">\n'
                "  <body><segment>\n"
                "    <metadata><OBJECT_NAME>SENTINEL-6A</OBJECT_NAME></metadata>\n"
                "    <data><meanElements>\n"
                "      <EPOCH>2026-12-16T04:12:00.000Z</EPOCH>\n"
                "      <MEAN_MOTION>12.809321</MEAN_MOTION>\n"
                "      <ECCENTRICITY>0.000185</ECCENTRICITY>\n"
                "      <INCLINATION>66.0412</INCLINATION>\n"
                "      <RA_OF_ASC_NODE>210.45</RA_OF_ASC_NODE>\n"
                "      <ARG_OF_PERICENTER>92.10</ARG_OF_PERICENTER>\n"
                "      <MEAN_ANOMALY>180.25</MEAN_ANOMALY>\n"
                "    </meanElements></data>\n"
                "  </segment></body>\n"
                "</omm>"
            )
        )
        raw_omm = st.text_area(
            "Paste CCSDS OMM Payload", value=sample_omm, height=150, key="sb_op_omm_raw"
        )
        try:
            b_omm = _parse_custom_multiformat_text(raw_omm, paste_fmt)
            s_in = b_omm["satellite_input"]
            st.caption(
                f"Parsed {s_in.satellite_name} | Alt {b_omm['mean_alt_km']:,.1f} km | "
                f"Speed {b_omm['speed_km_s']:.3f} km/s"
            )
            return (
                s_in.satellite_name,
                s_in.epoch,
                "GCRF",
                float(s_in.position_m.x),
                float(s_in.position_m.y),
                float(s_in.position_m.z),
                float(s_in.velocity_m_s.x),
                float(s_in.velocity_m_s.y),
                float(s_in.velocity_m_s.z),
            )
        except (ValueError, KeyError, json.JSONDecodeError, ET.ParseError) as exc:
            st.error(f"OMM parse error: {exc}")
            return fallback_tuple

    if mode_label == "CCSDS OEM Ephemeris":
        sample_oem = (
            "CCSDS_OEM_VERS = 2.0\n"
            "OBJECT_NAME = EOS-06-OPS\n"
            "REF_FRAME = GCRF\n"
            "2026-12-16T06:00:00.000 7120.137000 0.000000 0.000000 "
            "0.000000 -1.078420 7.404150\n"
        )
        raw_oem = st.text_area(
            "Paste CCSDS OEM Ephemeris",
            value=sample_oem,
            height=150,
            key="sb_op_oem_raw",
        )
        try:
            b_oem = _parse_custom_multiformat_text(raw_oem, "CCSDS OEM Ephemeris")
            s_in = b_oem["satellite_input"]
            st.caption(
                f"Parsed {s_in.satellite_name} ({s_in.coordinate_frame}) | "
                f"Alt {b_oem['mean_alt_km']:,.1f} km"
            )
            return (
                s_in.satellite_name,
                s_in.epoch,
                s_in.coordinate_frame,
                float(s_in.position_m.x),
                float(s_in.position_m.y),
                float(s_in.position_m.z),
                float(s_in.velocity_m_s.x),
                float(s_in.velocity_m_s.y),
                float(s_in.velocity_m_s.z),
            )
        except ValueError as exc:
            st.error(f"OEM parse error: {exc}")
            return fallback_tuple

    sat_name = st.text_input("Satellite Name", value=default_name, key="sb_op_sat_name")
    epoch_str = st.text_input("Epoch (UTC)", value=default_epoch, key="sb_op_epoch")

    if mode_label == "Keplerian Elements (6-DOF)":
        k1, k2 = st.columns(2)
        a_km = float(
            k1.number_input(
                "Semi-Major Axis a (km)",
                min_value=6450.0,
                max_value=200000.0,
                value=6887.137,
                step=10.0,
                format="%.3f",
                key="sb_kep_a",
            )
        )
        ecc = float(
            k2.number_input(
                "Eccentricity e",
                min_value=0.0,
                max_value=0.98,
                value=0.00112,
                step=0.0005,
                format="%.6f",
                key="sb_kep_e",
            )
        )
        k3, k4 = st.columns(2)
        inc_deg = float(
            k3.number_input(
                "Inclination i (°)",
                min_value=0.0,
                max_value=180.0,
                value=97.5012,
                step=0.1,
                format="%.4f",
                key="sb_kep_i",
            )
        )
        raan_deg = float(
            k4.number_input(
                "RAAN Ω (°)",
                min_value=0.0,
                max_value=360.0,
                value=58.2400,
                step=0.5,
                format="%.4f",
                key="sb_kep_raan",
            )
        )
        k5, k6 = st.columns(2)
        argp_deg = float(
            k5.number_input(
                "Arg of Perigee ω (°)",
                min_value=0.0,
                max_value=360.0,
                value=112.4000,
                step=0.5,
                format="%.4f",
                key="sb_kep_argp",
            )
        )
        anom_mode = k6.selectbox(
            "Anomaly Type", ["True ν (°)", "Mean M (°)"], key="sb_kep_amode"
        )
        anom_deg = float(
            st.number_input(
                f"Anomaly {anom_mode}",
                min_value=0.0,
                max_value=360.0,
                value=0.0000,
                step=1.0,
                format="%.4f",
                key="sb_kep_nu",
            )
        )
        nu_deg = (
            _mean_to_true_anomaly_deg(anom_deg, ecc)
            if anom_mode.startswith("Mean")
            else anom_deg
        )
        r_vec, v_vec = _keplerian_6dof_to_gcrf(
            a_km, ecc, inc_deg, raan_deg, argp_deg, nu_deg
        )
        hp_km = a_km * (1.0 - ecc) - RE_WGS84 / 1000.0
        ha_km = a_km * (1.0 + ecc) - RE_WGS84 / 1000.0
        period_min = 2.0 * math.pi * math.sqrt(((a_km * 1000.0) ** 3) / MU_EARTH) / 60.0
        st.caption(
            f"Perigee {hp_km:,.1f} × Apogee {ha_km:,.1f} km | Period {period_min:.2f} min | "
            f"GCRF r=[{r_vec[0] / 1e3:,.1f}, {r_vec[1] / 1e3:,.1f}, {r_vec[2] / 1e3:,.1f}] km"
        )
    elif mode_label == "Equinoctial Elements (GEO/MEO)":
        e1, e2 = st.columns(2)
        a_km = float(
            e1.number_input(
                "Semi-Major Axis a (km)",
                min_value=6450.0,
                max_value=200000.0,
                value=42164.140,
                step=10.0,
                format="%.3f",
                key="sb_eq_a",
            )
        )
        true_lon = float(
            e2.number_input(
                "True Longitude L (°)",
                min_value=0.0,
                max_value=360.0,
                value=82.500,
                step=0.5,
                format="%.4f",
                key="sb_eq_l",
            )
        )
        e3, e4 = st.columns(2)
        h_eq = float(
            e3.number_input(
                "h = e·sin(ω+Ω)",
                min_value=-0.9,
                max_value=0.9,
                value=0.0001,
                step=0.0001,
                format="%.6f",
                key="sb_eq_h",
            )
        )
        k_eq = float(
            e4.number_input(
                "k = e·cos(ω+Ω)",
                min_value=-0.9,
                max_value=0.9,
                value=0.0001,
                step=0.0001,
                format="%.6f",
                key="sb_eq_k",
            )
        )
        e5, e6 = st.columns(2)
        p_eq = float(
            e5.number_input(
                "p = tan(i/2)·sin(Ω)",
                min_value=-5.0,
                max_value=5.0,
                value=0.0004,
                step=0.0001,
                format="%.6f",
                key="sb_eq_p",
            )
        )
        q_eq = float(
            e6.number_input(
                "q = tan(i/2)·cos(Ω)",
                min_value=-5.0,
                max_value=5.0,
                value=0.0004,
                step=0.0001,
                format="%.6f",
                key="sb_eq_q",
            )
        )
        r_vec, v_vec = _equinoctial_to_gcrf(a_km, h_eq, k_eq, p_eq, q_eq, true_lon)
        st.caption(
            f"GCRF r=[{r_vec[0] / 1e3:,.1f}, {r_vec[1] / 1e3:,.1f}, {r_vec[2] / 1e3:,.1f}] km"
        )
    else:
        g1, g2 = st.columns(2)
        lat_deg = float(
            g1.number_input(
                "Burnout Lat (°)",
                min_value=-90.0,
                max_value=90.0,
                value=13.720,
                step=0.1,
                format="%.4f",
                key="sb_geo_lat",
            )
        )
        lon_deg = float(
            g2.number_input(
                "Burnout Lon (°)",
                min_value=-180.0,
                max_value=180.0,
                value=80.230,
                step=0.1,
                format="%.4f",
                key="sb_geo_lon",
            )
        )
        g3, g4 = st.columns(2)
        alt_km = float(
            g3.number_input(
                "Injection Alt (km)",
                min_value=100.0,
                max_value=100000.0,
                value=500.0,
                step=10.0,
                format="%.2f",
                key="sb_geo_alt",
            )
        )
        speed_ms = float(
            g4.number_input(
                "Inertial Speed (m/s)",
                min_value=1000.0,
                max_value=15000.0,
                value=7612.61,
                step=10.0,
                format="%.2f",
                key="sb_geo_spd",
            )
        )
        g5, g6 = st.columns(2)
        az_deg = float(
            g5.number_input(
                "Launch Azimuth (°)",
                min_value=0.0,
                max_value=360.0,
                value=140.0,
                step=1.0,
                format="%.2f",
                key="sb_geo_az",
            )
        )
        fpa_deg = float(
            g6.number_input(
                "Flight-Path Angle γ (°)",
                min_value=-45.0,
                max_value=45.0,
                value=0.0,
                step=0.1,
                format="%.2f",
                key="sb_geo_fpa",
            )
        )
        r_vec, v_vec = _geodetic_launch_to_gcrf(
            lat_deg, lon_deg, alt_km, speed_ms, az_deg, fpa_deg, epoch_str
        )
        st.caption(
            f"SECO -> GCRF r=[{r_vec[0] / 1e3:,.1f}, {r_vec[1] / 1e3:,.1f}, {r_vec[2] / 1e3:,.1f}] km"
        )

    return (
        sat_name,
        epoch_str,
        "GCRF",
        float(r_vec[0]),
        float(r_vec[1]),
        float(r_vec[2]),
        float(v_vec[0]),
        float(v_vec[1]),
        float(v_vec[2]),
    )
