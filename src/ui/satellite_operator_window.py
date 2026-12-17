"""Sidebar-integrated Satellite Operator multi-format input engines (GCRF 6-DOF)."""

from __future__ import annotations

import json
import math
import re
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import Any

import numpy as np
import streamlit as st

OPERATOR_ENGINE_OPTION = "Satellite Operator (Multi-Format Window)"

SIDEBAR_OPERATOR_MODES: tuple[str, ...] = (
    "Keplerian Elements (6-DOF)",
    "Equinoctial Elements (GEO/MEO)",
    "Geodetic / Launch Injection (SECO)",
    "CCSDS OMM (JSON / XML + Live NORAD)",
    "CCSDS OEM Ephemeris",
)

OPERATOR_SOLVER_CHOICES: tuple[str, ...] = (
    "Orekit Numerical (Full Force Models)",
    "Orekit DSST (Semi-Analytical Mean/Osculating)",
    "Orekit Eckstein-Hechler (Analytical J2-J6)",
    "Orekit Brouwer-Lyddane (Analytical J2-J5 + Drag)",
    "Orekit Keplerian (Analytical Two-Body)",
)

MU_EARTH = 3.986004418e14
RE_WGS84 = 6378137.0

LIVE_SATELLITE_CATALOG: dict[str, int] = {
    "ISS (ZARYA) — NORAD 25544 (LEO 418 km)": 25544,
    "CARTOSAT-3 — NORAD 44804 (ISRO SSO 509 km)": 44804,
    "EOS-06 / OCEANSAT-3 — NORAD 54361 (ISRO SSO 742 km)": 54361,
    "SENTINEL-6A — NORAD 46984 (LEO 1,336 km)": 46984,
    "IRNSS-1I / NAVIC — NORAD 43286 (ISRO IGSO)": 43286,
    "GPS BIIF-12 (PRN 09) — NORAD 41019 (MEO 20,200 km)": 41019,
    "STARLINK-30062 — NORAD 57482 (LEO)": 57482,
    "Custom NORAD Catalog ID": 0,
}


def _fetch_url_text(url: str, timeout_s: float = 10.0) -> str:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "OrbitDynamicsConsole/2.0 (Astrodynamics Research)"},
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _mean_to_true_anomaly_deg(mean_anom_deg: float, ecc: float) -> float:
    e_c = min(max(ecc, 0.0), 0.99)
    m_rad = math.radians(mean_anom_deg % 360.0)
    e_anom = m_rad if e_c < 0.8 else math.pi
    for _ in range(18):
        f_val = e_anom - e_c * math.sin(e_anom) - m_rad
        f_der = 1.0 - e_c * math.cos(e_anom)
        e_anom -= f_val / max(f_der, 1e-12)
    denom = 1.0 - e_c * math.cos(e_anom)
    sin_nu = (math.sqrt(max(0.0, 1.0 - e_c * e_c)) * math.sin(e_anom)) / denom
    cos_nu = (math.cos(e_anom) - e_c) / denom
    return math.degrees(math.atan2(sin_nu, cos_nu)) % 360.0


def _keplerian_to_gcrf(
    a_km: float,
    ecc: float,
    inc_deg: float,
    raan_deg: float,
    argp_deg: float,
    true_anom_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    a_m = max(a_km, 6400.0) * 1000.0
    e_c = min(max(ecc, 0.0), 0.99)
    p_m = a_m * (1.0 - e_c * e_c)
    nu = math.radians(true_anom_deg)
    r_mag = p_m / (1.0 + e_c * math.cos(nu))
    r_pqw = np.array([r_mag * math.cos(nu), r_mag * math.sin(nu), 0.0], dtype=float)
    v_sc = math.sqrt(MU_EARTH / p_m)
    v_pqw = np.array(
        [-v_sc * math.sin(nu), v_sc * (e_c + math.cos(nu)), 0.0], dtype=float
    )

    raan, inc, argp = (
        math.radians(raan_deg),
        math.radians(inc_deg),
        math.radians(argp_deg),
    )
    co, so = math.cos(raan), math.sin(raan)
    ci, si = math.cos(inc), math.sin(inc)
    cw, sw = math.cos(argp), math.sin(argp)
    rot = np.array(
        [
            [co * cw - so * sw * ci, -co * sw - so * cw * ci, so * si],
            [so * cw + co * sw * ci, -so * sw + co * cw * ci, -co * si],
            [sw * si, cw * si, ci],
        ],
        dtype=float,
    )
    return rot @ r_pqw, rot @ v_pqw


def _mean_elements_to_gcrf(
    mm_rev_day: float,
    ecc: float,
    inc_deg: float,
    raan_deg: float,
    argp_deg: float,
    mean_anom_deg: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    n_rad_s = mm_rev_day * 2.0 * math.pi / 86400.0
    a_m = (MU_EARTH / (n_rad_s * n_rad_s)) ** (1.0 / 3.0)
    nu_deg = _mean_to_true_anomaly_deg(mean_anom_deg, ecc)
    r_vec, v_vec = _keplerian_to_gcrf(
        a_m / 1000.0, ecc, inc_deg, raan_deg, argp_deg, nu_deg
    )
    return r_vec, v_vec, a_m / 1000.0


def _equinoctial_to_gcrf(
    a_km: float,
    h_eq: float,
    k_eq: float,
    p_eq: float,
    q_eq: float,
    true_lon_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    a_m = max(a_km, 6400.0) * 1000.0
    ecc_sq = min(h_eq * h_eq + k_eq * k_eq, 0.98)
    p_m = a_m * (1.0 - ecc_sq)
    l_rad = math.radians(true_lon_deg)
    cos_l, sin_l = math.cos(l_rad), math.sin(l_rad)
    w_val = max(1.0 + k_eq * cos_l + h_eq * sin_l, 1e-6)
    r_mag = p_m / w_val
    alpha_sq = p_eq * p_eq - q_eq * q_eq
    s_sq = 1.0 + p_eq * p_eq + q_eq * q_eq
    x_orb, y_orb = r_mag * cos_l, r_mag * sin_l
    vx_orb = -math.sqrt(MU_EARTH / p_m) * (sin_l + h_eq)
    vy_orb = math.sqrt(MU_EARTH / p_m) * (cos_l + k_eq)
    f_vec = (
        np.array([1.0 - alpha_sq, 2.0 * p_eq * q_eq, -2.0 * p_eq], dtype=float) / s_sq
    )
    g_vec = (
        np.array([2.0 * p_eq * q_eq, 1.0 + alpha_sq, 2.0 * q_eq], dtype=float) / s_sq
    )
    return x_orb * f_vec + y_orb * g_vec, vx_orb * f_vec + vy_orb * g_vec


def _geodetic_seco_to_gcrf(
    lat_deg: float,
    lon_deg: float,
    alt_km: float,
    speed_ms: float,
    az_deg: float,
    fpa_deg: float,
    epoch_utc: str,
) -> tuple[np.ndarray, np.ndarray]:
    try:
        dt = datetime.fromisoformat(epoch_utc.replace("Z", "+00:00")).astimezone(
            timezone.utc
        )
    except ValueError:
        dt = datetime(2026, 12, 16, 6, 0, 0, tzinfo=timezone.utc)
    yr, mo, dy = dt.year, dt.month, dt.day
    hr = dt.hour + dt.minute / 60.0 + (dt.second + dt.microsecond / 1e6) / 3600.0
    if mo <= 2:
        yr -= 1
        mo += 12
    a_v = yr // 100
    b_v = 2 - a_v + (a_v // 4)
    jd = (
        int(365.25 * (yr + 4716))
        + int(30.6001 * (mo + 1))
        + dy
        + hr / 24.0
        + b_v
        - 1524.5
    )
    era = (
        2.0 * math.pi * (0.779057273264 + 1.00273781191135448 * (jd - 2451545.0))
    ) % (2.0 * math.pi)
    lat = math.radians(lat_deg)
    lon_eci = math.radians(lon_deg) + era
    f_val = 1.0 / 298.257223563
    e2 = f_val * (2.0 - f_val)
    n_val = RE_WGS84 / math.sqrt(1.0 - e2 * (math.sin(lat) ** 2))
    alt_m = alt_km * 1000.0
    r_xy = (n_val + alt_m) * math.cos(lat)
    r_z = (n_val * (1.0 - e2) + alt_m) * math.sin(lat)
    r_gcrf = np.array(
        [r_xy * math.cos(lon_eci), r_xy * math.sin(lon_eci), r_z], dtype=float
    )
    east = np.array([-math.sin(lon_eci), math.cos(lon_eci), 0.0], dtype=float)
    north = np.array(
        [
            -math.sin(lat) * math.cos(lon_eci),
            -math.sin(lat) * math.sin(lon_eci),
            math.cos(lat),
        ],
        dtype=float,
    )
    up = np.array(
        [
            math.cos(lat) * math.cos(lon_eci),
            math.cos(lat) * math.sin(lon_eci),
            math.sin(lat),
        ],
        dtype=float,
    )
    az_r, gm_r = math.radians(az_deg), math.radians(fpa_deg)
    vh, vv = speed_ms * math.cos(gm_r), speed_ms * math.sin(gm_r)
    return r_gcrf, vh * math.sin(az_r) * east + vh * math.cos(az_r) * north + vv * up


def _parse_omm_dict(raw_text: str, is_xml: bool) -> dict[str, Any]:
    if is_xml:
        root = ET.fromstring(raw_text.strip())
        data = {
            elem.tag.split("}")[-1]: elem.text.strip()
            for elem in root.iter()
            if elem.text and elem.text.strip()
        }
        return {
            "OBJECT_NAME": data.get("OBJECT_NAME", "OMM-XML-SAT"),
            "NORAD_CAT_ID": int(float(data.get("NORAD_CAT_ID", 0))),
            "EPOCH": data["EPOCH"],
            "MEAN_MOTION": float(data["MEAN_MOTION"]),
            "ECCENTRICITY": float(data["ECCENTRICITY"]),
            "INCLINATION": float(data["INCLINATION"]),
            "RA_OF_ASC_NODE": float(data["RA_OF_ASC_NODE"]),
            "ARG_OF_PERICENTER": float(data["ARG_OF_PERICENTER"]),
            "MEAN_ANOMALY": float(data["MEAN_ANOMALY"]),
        }
    parsed = json.loads(raw_text.strip())
    return parsed[0] if isinstance(parsed, list) else parsed


def _parse_oem(raw_text: str) -> tuple[str, str, str, np.ndarray, np.ndarray]:
    sat_name = "CCSDS-OEM-SAT"
    ref_frame = "GCRF"
    state_row: list[str] | None = None
    for line in raw_text.splitlines():
        clean = line.strip()
        if not clean or clean.startswith("COMMENT"):
            continue
        if clean.startswith("OBJECT_NAME"):
            sat_name = clean.split("=", 1)[1].strip()
        elif clean.startswith("REF_FRAME"):
            ref_frame = clean.split("=", 1)[1].strip().upper()
        elif re.match(r"^\d{4}-\d{2}-\d{2}T", clean):
            parts = clean.split()
            if len(parts) >= 7:
                state_row = parts[:7]
                break
    if state_row is None:
        raise ValueError(
            "No state vector row (YYYY-MM-DDTHH:MM:SS X Y Z VX VY VZ) found."
        )
    ep = state_row[0] if state_row[0].endswith("Z") else f"{state_row[0]}Z"
    r_v = np.array([float(state_row[i]) * 1000.0 for i in (1, 2, 3)], dtype=float)
    v_v = np.array([float(state_row[i]) * 1000.0 for i in (4, 5, 6)], dtype=float)
    frame_ok = ref_frame if ref_frame in {"GCRF", "ITRF", "TEME"} else "GCRF"
    return sat_name, ep, frame_ok, r_v, v_v


def _orbit_summary_caption(r_vec: np.ndarray, v_vec: np.ndarray) -> str:
    r_norm = float(np.linalg.norm(r_vec))
    v_norm = float(np.linalg.norm(v_vec))
    inv_a = (2.0 / max(r_norm, 1.0)) - (v_norm * v_norm / MU_EARTH)
    if inv_a <= 0:
        return f"Hyperbolic | r={r_norm / 1e3:,.1f} km | v={v_norm / 1e3:.3f} km/s"
    a_km = (1.0 / inv_a) / 1000.0
    h_v = np.cross(r_vec, v_vec)
    e_v = (np.cross(v_vec, h_v) / MU_EARTH) - (r_vec / max(r_norm, 1.0))
    ecc = float(np.linalg.norm(e_v))
    hp_km = a_km * (1.0 - ecc) - RE_WGS84 / 1000.0
    ha_km = a_km * (1.0 + ecc) - RE_WGS84 / 1000.0
    per_min = 2.0 * math.pi * math.sqrt(((a_km * 1000.0) ** 3) / MU_EARTH) / 60.0
    return (
        f"Perigee {hp_km:,.1f} × Apogee {ha_km:,.1f} km | {per_min:.2f} min | "
        f"GCRF r=[{r_vec[0] / 1e3:,.0f}, {r_vec[1] / 1e3:,.0f}, {r_vec[2] / 1e3:,.0f}] km"
    )


def render_sidebar_operator_solver_selector(selected_engine: str) -> str:
    """When Satellite Operator is selected in 02, pick its backing Orekit solver in-sidebar."""
    if selected_engine != OPERATOR_ENGINE_OPTION:
        return selected_engine
    solver = st.selectbox(
        "Operator Backing Solver",
        list(OPERATOR_SOLVER_CHOICES),
        index=0,
        key="sb_op_backing_solver",
    )
    st.caption(
        "Pick any format below in **03 // ORBITAL STATE INPUT** "
        "(Keplerian, Equinoctial, SECO, OMM, OEM, Cartesian, or TLE)."
    )
    return solver


def render_sidebar_operator_inputs(
    mode_label: str,
) -> tuple[str, str, str, float, float, float, float, float, float]:
    """Render compact satellite-operator input forms directly inside the left sidebar."""
    fallback = (
        "SENTINEL-LEO",
        "2026-12-16T06:00:00Z",
        "GCRF",
        6878137.0,
        0.0,
        0.0,
        0.0,
        -980.470,
        7549.204,
    )

    if mode_label == "CCSDS OMM (JSON / XML + Live NORAD)":
        omm_src = st.radio(
            "OMM Source",
            ["Live CelesTrak", "Paste JSON / XML"],
            horizontal=True,
            key="sb_op_omm_src",
        )
        if omm_src == "Live CelesTrak":
            cat_sel = st.selectbox(
                "Catalog Satellite",
                list(LIVE_SATELLITE_CATALOG.keys()),
                key="sb_op_omm_cat",
            )
            norad_id = LIVE_SATELLITE_CATALOG[cat_sel]
            c_id, c_wf = st.columns(2)
            if norad_id == 0:
                norad_id = int(
                    c_id.number_input(
                        "NORAD ID", 1, 999999999, 44804, 1, key="sb_op_omm_nid"
                    )
                )
            else:
                c_id.text_input(
                    "NORAD ID", value=str(norad_id), disabled=True, key="sb_op_nid_ro"
                )
            wf = c_wf.selectbox("Format", ["JSON", "XML"], key="sb_op_omm_wf")
            if st.button("🌐 Fetch Live OMM", width="stretch", key="sb_op_fetch_btn"):
                with st.spinner(f"Fetching live OMM {wf} for NORAD {norad_id}..."):
                    try:
                        url = (
                            "https://celestrak.org/NORAD/elements/gp.php"
                            f"?CATNR={norad_id}&FORMAT={wf}"
                        )
                        raw = _fetch_url_text(url, 10.0)
                        if "No GP data found" in raw:
                            raise ValueError(
                                f"No GP data returned for NORAD {norad_id}."
                            )
                        omm_d = _parse_omm_dict(raw, wf == "XML")
                        st.session_state["sb_op_live_omm"] = omm_d
                    except (
                        urllib.error.URLError,
                        TimeoutError,
                        ValueError,
                        KeyError,
                        json.JSONDecodeError,
                        ET.ParseError,
                        OSError,
                    ) as exc:
                        st.error(f"Live fetch failed: {exc}")
            saved = st.session_state.get("sb_op_live_omm")
            if saved is None:
                st.info("Click **Fetch Live OMM** above to load live orbital state.")
                return fallback
            omm_d = saved
        else:
            pf = st.selectbox("OMM Format", ["JSON", "XML"], key="sb_op_omm_pf")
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
                if pf == "JSON"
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
                "OMM Payload", value=sample_omm, height=145, key="sb_op_omm_raw"
            )
            try:
                omm_d = _parse_omm_dict(raw_omm, pf == "XML")
            except (ValueError, KeyError, json.JSONDecodeError, ET.ParseError) as exc:
                st.error(f"OMM parse error: {exc}")
                return fallback

        sat_name = str(omm_d.get("OBJECT_NAME", "OMM-SAT")).strip()
        ep_r = str(omm_d["EPOCH"]).strip()
        epoch_str = ep_r if ep_r.endswith("Z") else f"{ep_r}Z"
        r_vec, v_vec, _ = _mean_elements_to_gcrf(
            float(omm_d["MEAN_MOTION"]),
            float(omm_d["ECCENTRICITY"]),
            float(omm_d["INCLINATION"]),
            float(omm_d["RA_OF_ASC_NODE"]),
            float(omm_d["ARG_OF_PERICENTER"]),
            float(omm_d["MEAN_ANOMALY"]),
        )
        st.caption(f"**{sat_name}** ({epoch_str})")
        st.caption(_orbit_summary_caption(r_vec, v_vec))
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

    if mode_label == "CCSDS OEM Ephemeris":
        sample_oem = (
            "CCSDS_OEM_VERS = 2.0\n"
            "OBJECT_NAME = EOS-06-OPS\n"
            "REF_FRAME = GCRF\n"
            "2026-12-16T06:00:00.000 7120.137000 0.000000 0.000000 "
            "0.000000 -1.078420 7.404150\n"
        )
        raw_oem = st.text_area(
            "OEM Payload", value=sample_oem, height=140, key="sb_op_oem_raw"
        )
        try:
            sat_name, epoch_str, fr, r_vec, v_vec = _parse_oem(raw_oem)
        except ValueError as exc:
            st.error(f"OEM parse error: {exc}")
            return fallback
        st.caption(f"**{sat_name}** ({fr}) | {epoch_str}")
        st.caption(_orbit_summary_caption(r_vec, v_vec))
        return (
            sat_name,
            epoch_str,
            fr,
            float(r_vec[0]),
            float(r_vec[1]),
            float(r_vec[2]),
            float(v_vec[0]),
            float(v_vec[1]),
            float(v_vec[2]),
        )

    sat_name = st.text_input(
        "Satellite Name", value="SENTINEL-LEO", key="sb_op_sat_name"
    )
    epoch_str = st.text_input(
        "Epoch (UTC)", value="2026-12-16T06:00:00Z", key="sb_op_epoch"
    )

    if mode_label == "Keplerian Elements (6-DOF)":
        k1, k2 = st.columns(2)
        a_km = float(
            k1.number_input(
                "a (km)", 6450.0, 200000.0, 6887.137, 10.0, "%.3f", key="sb_kep_a"
            )
        )
        ecc = float(
            k2.number_input(
                "Eccentricity e", 0.0, 0.98, 0.00112, 0.0005, "%.6f", key="sb_kep_e"
            )
        )
        k3, k4 = st.columns(2)
        inc_d = float(
            k3.number_input(
                "Inclination i (°)", 0.0, 180.0, 97.5012, 0.1, "%.4f", key="sb_kep_i"
            )
        )
        raan_d = float(
            k4.number_input(
                "RAAN Ω (°)", 0.0, 360.0, 58.2400, 0.5, "%.4f", key="sb_kep_raan"
            )
        )
        k5, k6 = st.columns(2)
        argp_d = float(
            k5.number_input(
                "Arg Perigee ω (°)", 0.0, 360.0, 112.4000, 0.5, "%.4f", key="sb_kep_w"
            )
        )
        atype = k6.selectbox("Anomaly", ["True ν (°)", "Mean M (°)"], key="sb_kep_at")
        aval = float(
            st.number_input(atype, 0.0, 360.0, 0.0, 1.0, "%.4f", key="sb_kep_nu")
        )
        nu_d = (
            _mean_to_true_anomaly_deg(aval, ecc) if atype.startswith("Mean") else aval
        )
        r_vec, v_vec = _keplerian_to_gcrf(a_km, ecc, inc_d, raan_d, argp_d, nu_d)

    elif mode_label == "Equinoctial Elements (GEO/MEO)":
        e1, e2 = st.columns(2)
        a_km = float(
            e1.number_input(
                "a (km)", 6450.0, 200000.0, 42164.140, 10.0, "%.3f", key="sb_eq_a"
            )
        )
        lon_l = float(
            e2.number_input(
                "True Lon L (°)", 0.0, 360.0, 82.500, 0.5, "%.4f", key="sb_eq_l"
            )
        )
        e3, e4 = st.columns(2)
        h_eq = float(
            e3.number_input(
                "h = e·sin(ω+Ω)", -0.9, 0.9, 0.0001, 0.0001, "%.6f", key="sb_eq_h"
            )
        )
        k_eq = float(
            e4.number_input(
                "k = e·cos(ω+Ω)", -0.9, 0.9, 0.0001, 0.0001, "%.6f", key="sb_eq_k"
            )
        )
        e5, e6 = st.columns(2)
        p_eq = float(
            e5.number_input(
                "p = tan(i/2)·sinΩ", -5.0, 5.0, 0.0004, 0.0001, "%.6f", key="sb_eq_p"
            )
        )
        q_eq = float(
            e6.number_input(
                "q = tan(i/2)·cosΩ", -5.0, 5.0, 0.0004, 0.0001, "%.6f", key="sb_eq_q"
            )
        )
        r_vec, v_vec = _equinoctial_to_gcrf(a_km, h_eq, k_eq, p_eq, q_eq, lon_l)

    else:
        g1, g2 = st.columns(2)
        lat_d = float(
            g1.number_input(
                "Burnout Lat (°)", -90.0, 90.0, 13.720, 0.1, "%.4f", key="sb_g_lat"
            )
        )
        lon_d = float(
            g2.number_input(
                "Burnout Lon (°)", -180.0, 180.0, 80.230, 0.1, "%.4f", key="sb_g_lon"
            )
        )
        g3, g4 = st.columns(2)
        alt_km = float(
            g3.number_input(
                "Alt (km)", 100.0, 100000.0, 500.0, 10.0, "%.2f", key="sb_g_alt"
            )
        )
        spd_ms = float(
            g4.number_input(
                "Speed (m/s)", 1000.0, 15000.0, 7612.61, 10.0, "%.2f", key="sb_g_spd"
            )
        )
        g5, g6 = st.columns(2)
        az_d = float(
            g5.number_input(
                "Azimuth (°)", 0.0, 360.0, 140.0, 1.0, "%.2f", key="sb_g_az"
            )
        )
        fpa_d = float(
            g6.number_input("FPA γ (°)", -45.0, 45.0, 0.0, 0.1, "%.2f", key="sb_g_fpa")
        )
        r_vec, v_vec = _geodetic_seco_to_gcrf(
            lat_d, lon_d, alt_km, spd_ms, az_d, fpa_d, epoch_str
        )

    st.caption(_orbit_summary_caption(r_vec, v_vec))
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
