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


LIVE_SATELLITE_CATALOG: dict[str, int] = {
    "ISS (ZARYA) — NORAD 25544 (LEO 418 km)": 25544,
    "CARTOSAT-3 — NORAD 44804 (ISRO Sun-Sync 509 km)": 44804,
    "EOS-06 / OCEANSAT-3 — NORAD 54361 (ISRO Sun-Sync 742 km)": 54361,
    "SENTINEL-6A — NORAD 46984 (LEO 1,336 km Altimetry)": 46984,
    "IRNSS-1I / NAVIC — NORAD 43286 (ISRO IGSO 35,786 km)": 43286,
    "GPS BIIF-12 (PRN 09) — NORAD 41019 (MEO 20,200 km)": 41019,
    "STARLINK-30062 — NORAD 57482 (LEO Constellation)": 57482,
    "Custom NORAD Catalog ID": 0,
}

ISRO_GROUND_STATIONS: dict[str, dict[str, float | str]] = {
    "ISTRAC-BLR (Bengaluru — Peenya Mission Control)": {
        "id": "ISTRAC-BLR",
        "lat": 13.034,
        "lon": 77.515,
        "alt_m": 915.0,
        "min_el": 5.0,
    },
    "SDSC-SHAR (Sriharikota — Launch & LEOP Range)": {
        "id": "SDSC-SHAR",
        "lat": 13.720,
        "lon": 80.230,
        "alt_m": 20.0,
        "min_el": 5.0,
    },
    "IDSN-BYALALU (Byalalu — Deep Space & NavIC)": {
        "id": "IDSN-BYALALU",
        "lat": 12.902,
        "lon": 77.369,
        "alt_m": 820.0,
        "min_el": 5.0,
    },
    "ISTRAC-LCK (Lucknow — Northern India TTC)": {
        "id": "ISTRAC-LCK",
        "lat": 26.912,
        "lon": 80.956,
        "alt_m": 120.0,
        "min_el": 5.0,
    },
    "ISTRAC-PBL (Port Blair — Bay of Bengal Downrange)": {
        "id": "ISTRAC-PBL",
        "lat": 11.637,
        "lon": 92.712,
        "alt_m": 30.0,
        "min_el": 5.0,
    },
    "ISTRAC-TVM (Thiruvananthapuram — VSSC Polar)": {
        "id": "ISTRAC-TVM",
        "lat": 8.524,
        "lon": 76.936,
        "alt_m": 30.0,
        "min_el": 5.0,
    },
    "MCF-HASSAN (Hassan — GEO / GSO Master Control)": {
        "id": "MCF-HASSAN",
        "lat": 13.070,
        "lon": 76.098,
        "alt_m": 980.0,
        "min_el": 5.0,
    },
    "MCF-BHOPAL (Bhopal — Secondary GEO Control)": {
        "id": "MCF-BHOPAL",
        "lat": 23.242,
        "lon": 77.318,
        "alt_m": 520.0,
        "min_el": 5.0,
    },
    "ISTRAC-MAU (Mauritius — Indian Ocean TTC)": {
        "id": "ISTRAC-MAU",
        "lat": -20.160,
        "lon": 57.490,
        "alt_m": 60.0,
        "min_el": 5.0,
    },
    "CHENNAI-GS1 (Chennai / Thaiyur Station)": {
        "id": "CHENNAI-GS1",
        "lat": 13.082,
        "lon": 80.270,
        "alt_m": 50.0,
        "min_el": 10.0,
    },
}


def apply_high_accuracy_hook() -> None:
    """Enable sidebar fidelity toggle and upgrade OrekitPropagatorConfig when active."""
    with st.sidebar:
        st.divider()
        st.subheader("Research-Grade Physics Preset")
        ultra = st.toggle(
            "50x50 Ultra-High-Accuracy Mode",
            value=bool(st.session_state.get("ultra_high_accuracy_mode", False)),
            key="ultra_high_accuracy_mode",
            help=(
                "Overrides numerical propagation with 50x50 Holmes-Featherstone gravity, "
                "Solid + 4x4 Ocean Tides, NRLMSISE-00 (MSAFE), 5-body gravity, Conical SRP + "
                "Knocke Earth Albedo/IR, Relativity, and 0.1 mm RK8(5,3) tolerance."
            ),
        )
        if ultra:
            st.caption(
                "Active: 50x50 + NRLMSISE-00 + Tides + N-Body + Albedo (0.1 mm tol)"
            )

    if not getattr(num_mod.propagate_orekit_numerical, "_ultra_wrapped", False):
        orig_fn = num_mod.propagate_orekit_numerical

        def _wrapped_propagate(
            satellite: SatelliteInput,
            duration_s: float,
            step_s: float = 60.0,
            config: Any = None,
        ) -> Any:
            if get_script_run_ctx() is not None and st.session_state.get(
                "ultra_high_accuracy_mode", False
            ):
                cfg_cls = num_mod.OrekitPropagatorConfig
                if hasattr(cfg_cls, "high_accuracy"):
                    config = cfg_cls.high_accuracy()
            ephem = orig_fn(
                satellite, duration_s=duration_s, step_s=step_s, config=config
            )
            if get_script_run_ctx() is not None:
                st.session_state["latest_propagated_ephemeris"] = ephem
            return ephem

        _wrapped_propagate._ultra_wrapped = True  # type: ignore[attr-defined]
        num_mod.propagate_orekit_numerical = _wrapped_propagate


def _fetch_url_text(url: str, timeout_s: float = 10.0) -> str:
    """Fetch UTF-8 text from an HTTPS endpoint with a descriptive User-Agent."""
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "OrbitDynamicsConsole/2.0 (Astrodynamics Research)"},
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _fetch_live_noaa_space_weather() -> dict[str, Any]:
    """Fetch real-time F10.7 solar flux and planetary Kp/Ap from NOAA SWPC JSON feeds."""
    f107_val = 100.0
    kp_val = 2.0
    ap_val = 7.0
    flux_time = "Fallback (Dec 2026 Nominal)"
    status = "Cached Nominal"

    try:
        flux_raw = _fetch_url_text(
            "https://services.swpc.noaa.gov/json/f107_cm_flux.json", 6.0
        )
        flux_list = json.loads(flux_raw)
        if isinstance(flux_list, list) and flux_list:
            latest_flux = flux_list[-1]
            f107_val = float(latest_flux.get("flux", 100.0))
            flux_time = str(latest_flux.get("time_tag", "Latest NOAA"))

        kp_raw = _fetch_url_text(
            "https://services.swpc.noaa.gov/products/noaa-planetary-k-index.json", 6.0
        )
        kp_rows = json.loads(kp_raw)
        if isinstance(kp_rows, list) and len(kp_rows) > 1:
            latest_kp = kp_rows[-1]
            kp_val = float(latest_kp[1])
            kp_to_ap = {
                0: 0,
                1: 4,
                2: 7,
                3: 15,
                4: 27,
                5: 48,
                6: 80,
                7: 140,
                8: 240,
                9: 400,
            }
            ap_val = float(kp_to_ap.get(min(9, max(0, round(kp_val))), 7))
        status = "Live NOAA SWPC"
    except (
        urllib.error.URLError,
        TimeoutError,
        ValueError,
        KeyError,
        json.JSONDecodeError,
        OSError,
    ):
        status = "Offline Nominal Fallback"

    return {
        "status": status,
        "f107": round(f107_val, 1),
        "kp": round(kp_val, 2),
        "ap": round(ap_val, 1),
        "timestamp": flux_time,
    }


def _mean_to_true_anomaly_deg(mean_anom_deg: float, ecc: float) -> float:
    """Solve Kepler's equation M = E - e*sin(E) via Newton-Raphson and return nu (deg)."""
    e_clamped = min(max(ecc, 0.0), 0.99)
    m_rad = math.radians(mean_anom_deg % 360.0)
    e_anom = m_rad if e_clamped < 0.8 else math.pi
    for _ in range(18):
        f_val = e_anom - e_clamped * math.sin(e_anom) - m_rad
        f_der = 1.0 - e_clamped * math.cos(e_anom)
        e_anom -= f_val / max(f_der, 1e-12)
    denom = 1.0 - e_clamped * math.cos(e_anom)
    sin_nu = (
        math.sqrt(max(0.0, 1.0 - e_clamped * e_clamped)) * math.sin(e_anom)
    ) / denom
    cos_nu = (math.cos(e_anom) - e_clamped) / denom
    return math.degrees(math.atan2(sin_nu, cos_nu)) % 360.0


def _keplerian_6dof_to_gcrf(
    a_km: float,
    ecc: float,
    inc_deg: float,
    raan_deg: float,
    argp_deg: float,
    true_anom_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert classical 6-element Keplerian parameters to GCRF position (m) and velocity (m/s)."""
    a_m = max(a_km, 6400.0) * 1000.0
    e_clamped = min(max(ecc, 0.0), 0.99)
    p_m = a_m * (1.0 - e_clamped * e_clamped)
    nu = math.radians(true_anom_deg)
    r_mag = p_m / (1.0 + e_clamped * math.cos(nu))
    r_pqw = np.array([r_mag * math.cos(nu), r_mag * math.sin(nu), 0.0], dtype=float)
    v_scale = math.sqrt(MU_EARTH / p_m)
    v_pqw = np.array(
        [-v_scale * math.sin(nu), v_scale * (e_clamped + math.cos(nu)), 0.0],
        dtype=float,
    )

    raan, inc, argp = (
        math.radians(raan_deg),
        math.radians(inc_deg),
        math.radians(argp_deg),
    )
    c_o, s_o = math.cos(raan), math.sin(raan)
    c_i, s_i = math.cos(inc), math.sin(inc)
    c_w, s_w = math.cos(argp), math.sin(argp)
    rot = np.array(
        [
            [c_o * c_w - s_o * s_w * c_i, -c_o * s_w - s_o * c_w * c_i, s_o * s_i],
            [s_o * c_w + c_o * s_w * c_i, -s_o * s_w + c_o * c_w * c_i, -c_o * s_i],
            [s_w * s_i, c_w * s_i, c_i],
        ],
        dtype=float,
    )
    return rot @ r_pqw, rot @ v_pqw


def _kepler_elements_to_gcrf(
    mean_motion_rev_day: float,
    ecc: float,
    inc_deg: float,
    raan_deg: float,
    argp_deg: float,
    mean_anom_deg: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Convert mean motion + orbital elements to GCRF position (m), velocity (m/s), and a (km)."""
    n_rad_s = mean_motion_rev_day * 2.0 * math.pi / 86400.0
    a_m = (MU_EARTH / (n_rad_s * n_rad_s)) ** (1.0 / 3.0)
    nu_deg = _mean_to_true_anomaly_deg(mean_anom_deg, ecc)
    r_vec, v_vec = _keplerian_6dof_to_gcrf(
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
    """Convert non-singular Broucke-Cefola Equinoctial elements to GCRF state vectors."""
    a_m = max(a_km, 6400.0) * 1000.0
    ecc_sq = min(h_eq * h_eq + k_eq * k_eq, 0.98)
    p_m = a_m * (1.0 - ecc_sq)
    l_rad = math.radians(true_lon_deg)
    cos_l, sin_l = math.cos(l_rad), math.sin(l_rad)

    w_val = max(1.0 + k_eq * cos_l + h_eq * sin_l, 1e-6)
    r_mag = p_m / w_val
    alpha_sq = p_eq * p_eq - q_eq * q_eq
    s_sq = 1.0 + p_eq * p_eq + q_eq * q_eq

    x_orb = r_mag * cos_l
    y_orb = r_mag * sin_l
    vx_orb = -math.sqrt(MU_EARTH / p_m) * (sin_l + h_eq)
    vy_orb = math.sqrt(MU_EARTH / p_m) * (cos_l + k_eq)

    f_vec = (
        np.array([1.0 - alpha_sq, 2.0 * p_eq * q_eq, -2.0 * p_eq], dtype=float) / s_sq
    )
    g_vec = (
        np.array([2.0 * p_eq * q_eq, 1.0 + alpha_sq, 2.0 * q_eq], dtype=float) / s_sq
    )
    return x_orb * f_vec + y_orb * g_vec, vx_orb * f_vec + vy_orb * g_vec


def _geodetic_launch_to_gcrf(
    lat_deg: float,
    lon_deg: float,
    alt_km: float,
    speed_m_s: float,
    azimuth_deg: float,
    fpa_deg: float,
    epoch_utc: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert launch/SECO Geodetic (lat, lon, alt) + speed, azimuth, FPA to GCRF state vectors."""
    try:
        dt = datetime.fromisoformat(epoch_utc.replace("Z", "+00:00")).astimezone(
            timezone.utc
        )
    except ValueError:
        dt = datetime(2026, 12, 16, 0, 0, 0, tzinfo=timezone.utc)
    yr, mo, dy = dt.year, dt.month, dt.day
    hr = dt.hour + dt.minute / 60.0 + (dt.second + dt.microsecond / 1e6) / 3600.0
    if mo <= 2:
        yr -= 1
        mo += 12
    a_val = yr // 100
    b_val = 2 - a_val + (a_val // 4)
    jd = (
        int(365.25 * (yr + 4716))
        + int(30.6001 * (mo + 1))
        + dy
        + hr / 24.0
        + b_val
        - 1524.5
    )
    t_ut1 = jd - 2451545.0
    era = (2.0 * math.pi * (0.7790572732640 + 1.00273781191135448 * t_ut1)) % (
        2.0 * math.pi
    )

    lat = math.radians(lat_deg)
    lon_eci = math.radians(lon_deg) + era
    f = 1.0 / 298.257223563
    e2 = f * (2.0 - f)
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
    az = math.radians(azimuth_deg)
    gamma = math.radians(fpa_deg)
    v_h = speed_m_s * math.cos(gamma)
    v_v = speed_m_s * math.sin(gamma)
    v_gcrf = v_h * math.sin(az) * east + v_h * math.cos(az) * north + v_v * up
    return r_gcrf, v_gcrf


def _parse_tle_block(tle_block: str) -> dict[str, Any]:
    """Parse 2-line or 3-line NORAD TLE text, auto-repair checksums, and extract state."""
    lines = [ln.strip() for ln in tle_block.strip().splitlines() if ln.strip()]
    l1: str | None = None
    l2: str | None = None
    name = "TLE-SATELLITE"
    for idx, ln in enumerate(lines):
        if ln.startswith("1 ") and len(ln) >= 68:
            l1 = ln
            if idx > 0 and not lines[idx - 1].startswith(("1 ", "2 ")):
                name = lines[idx - 1]
        elif ln.startswith("2 ") and len(ln) >= 68:
            l2 = ln
    if not l1 or not l2:
        raise ValueError("Provide valid 69-character TLE Line 1 and Line 2.")

    def _chk(s: str) -> int:
        total = 0
        for ch in s[:68]:
            if ch.isdigit():
                total += int(ch)
            elif ch == "-":
                total += 1
        return total % 10

    c1, c2 = _chk(l1), _chk(l2)
    chk1_ok = len(l1) >= 69 and l1[68].isdigit() and int(l1[68]) == c1
    chk2_ok = len(l2) >= 69 and l2[68].isdigit() and int(l2[68]) == c2
    repaired_l1 = f"{l1[:68]:<68}{c1}"
    repaired_l2 = f"{l2[:68]:<68}{c2}"

    norad_id = int(l1[2:7].strip())
    epoch_yr_2d = int(l1[18:20].strip())
    epoch_yr = 2000 + epoch_yr_2d if epoch_yr_2d < 57 else 1900 + epoch_yr_2d
    epoch_doy = float(l1[20:32].strip())
    dt_epoch = datetime(epoch_yr, 1, 1, tzinfo=timezone.utc) + timedelta(
        days=epoch_doy - 1.0
    )
    epoch_iso = dt_epoch.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"

    return {
        "OBJECT_NAME": name,
        "NORAD_CAT_ID": norad_id,
        "EPOCH": epoch_iso,
        "MEAN_MOTION": float(l2[52:63].strip()),
        "ECCENTRICITY": float("0." + l2[26:33].strip()),
        "INCLINATION": float(l2[8:16].strip()),
        "RA_OF_ASC_NODE": float(l2[17:25].strip()),
        "ARG_OF_PERICENTER": float(l2[34:42].strip()),
        "MEAN_ANOMALY": float(l2[43:51].strip()),
        "checksum_valid": chk1_ok and chk2_ok,
        "line1": repaired_l1,
        "line2": repaired_l2,
    }


def _state_to_operator_exports(
    sat_name: str,
    epoch_iso: str,
    coord_frame: str,
    r_gcrf: np.ndarray,
    v_gcrf: np.ndarray,
) -> dict[str, str]:
    """Generate standardized JSON, CSV, and CCSDS OEM messages from any operator input state."""
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    ep_clean = epoch_iso if epoch_iso.endswith("Z") else f"{epoch_iso}Z"
    oem_text = (
        "CCSDS_OEM_VERS = 2.0\n"
        f"CREATION_DATE = {now_iso}\n"
        "ORIGINATOR = SATELLITE-OPERATOR-CONSOLE\n"
        "META_START\n"
        f"OBJECT_NAME = {sat_name}\n"
        "OBJECT_ID = 2026-OPS\n"
        "CENTER_NAME = EARTH\n"
        f"REF_FRAME = {coord_frame}\n"
        "TIME_SYSTEM = UTC\n"
        f"START_TIME = {ep_clean}\n"
        f"STOP_TIME = {ep_clean}\n"
        "META_STOP\n\n"
        f"{ep_clean.replace('Z', '')} "
        f"{r_gcrf[0] / 1000.0:.6f} {r_gcrf[1] / 1000.0:.6f} {r_gcrf[2] / 1000.0:.6f} "
        f"{v_gcrf[0] / 1000.0:.6f} {v_gcrf[1] / 1000.0:.6f} {v_gcrf[2] / 1000.0:.6f}"
    )
    json_text = json.dumps(
        {
            "satellite_name": sat_name,
            "epoch_utc": ep_clean,
            "coordinate_frame": coord_frame,
            "position_m": {
                "x": round(float(r_gcrf[0]), 3),
                "y": round(float(r_gcrf[1]), 3),
                "z": round(float(r_gcrf[2]), 3),
            },
            "velocity_m_s": {
                "x": round(float(v_gcrf[0]), 5),
                "y": round(float(v_gcrf[1]), 5),
                "z": round(float(v_gcrf[2]), 5),
            },
        },
        indent=2,
    )
    csv_text = (
        "satellite_name,epoch_utc,frame,x_m,y_m,z_m,vx_m_s,vy_m_s,vz_m_s\n"
        f"{sat_name},{ep_clean},{coord_frame},"
        f"{r_gcrf[0]:.3f},{r_gcrf[1]:.3f},{r_gcrf[2]:.3f},"
        f"{v_gcrf[0]:.5f},{v_gcrf[1]:.5f},{v_gcrf[2]:.5f}"
    )
    return {"json": json_text, "oem": oem_text, "csv": csv_text}


def _omm_record_to_bundle(
    omm: dict[str, Any], source_format_label: str
) -> dict[str, Any]:
    """Convert a CCSDS OMM dictionary into a 6-DOF GCRF SatelliteInput + multi-format views."""
    epoch_raw = str(omm["EPOCH"]).strip()
    epoch_iso = epoch_raw if epoch_raw.endswith("Z") else f"{epoch_raw}Z"
    mm = float(omm["MEAN_MOTION"])
    ecc = float(omm["ECCENTRICITY"])
    inc = float(omm["INCLINATION"])
    raan = float(omm["RA_OF_ASC_NODE"])
    argp = float(omm["ARG_OF_PERICENTER"])
    ma = float(omm["MEAN_ANOMALY"])
    bstar = float(omm.get("BSTAR", 0.0001))
    sat_name = str(omm.get("OBJECT_NAME", "LIVE-SAT")).strip()
    norad_id = int(omm.get("NORAD_CAT_ID", 0))

    r_gcrf, v_gcrf, a_km = _kepler_elements_to_gcrf(mm, ecc, inc, raan, argp, ma)
    sat_input = SatelliteInput(
        satellite_name=sat_name,
        epoch=epoch_iso,
        coordinate_frame="GCRF",
        position_m=Vector3D(x=float(r_gcrf[0]), y=float(r_gcrf[1]), z=float(r_gcrf[2])),
        velocity_m_s=Vector3D(
            x=float(v_gcrf[0]), y=float(v_gcrf[1]), z=float(v_gcrf[2])
        ),
        source_format="manual",
    )

    xml_str = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<omm id="CCSDS_OMM_VERS" version="2.0">\n'
        "  <body><segment>\n"
        f"    <metadata><OBJECT_NAME>{sat_name}</OBJECT_NAME></metadata>\n"
        "    <data>\n"
        "      <meanElements>\n"
        f"        <EPOCH>{epoch_iso}</EPOCH>\n"
        f"        <MEAN_MOTION>{mm:.8f}</MEAN_MOTION>\n"
        f"        <ECCENTRICITY>{ecc:.7f}</ECCENTRICITY>\n"
        f"        <INCLINATION>{inc:.4f}</INCLINATION>\n"
        f"        <RA_OF_ASC_NODE>{raan:.4f}</RA_OF_ASC_NODE>\n"
        f"        <ARG_OF_PERICENTER>{argp:.4f}</ARG_OF_PERICENTER>\n"
        f"        <MEAN_ANOMALY>{ma:.4f}</MEAN_ANOMALY>\n"
        "      </meanElements>\n"
        "      <tleParameters>\n"
        f"        <NORAD_CAT_ID>{norad_id}</NORAD_CAT_ID>\n"
        f"        <BSTAR>{bstar:.8f}</BSTAR>\n"
        "      </tleParameters>\n"
        "    </data>\n"
        "  </segment></body>\n"
        "</omm>"
    )
    exports = _state_to_operator_exports(sat_name, epoch_iso, "GCRF", r_gcrf, v_gcrf)

    return {
        "satellite_input": sat_input,
        "source_format": source_format_label,
        "norad_id": norad_id,
        "mean_alt_km": a_km - RE_WGS84 / 1000.0,
        "speed_km_s": float(np.linalg.norm(v_gcrf)) / 1000.0,
        "inclination_deg": inc,
        "eccentricity": ecc,
        "omm_json": json.dumps(omm, indent=2),
        "omm_xml": xml_str,
        "ccsds_oem": exports["oem"],
        "state_json": exports["json"],
    }


def _parse_omm_xml_to_dict(xml_text: str) -> dict[str, Any]:
    """Parse CCSDS OMM XML string into an OMM element dictionary."""
    root = ET.fromstring(xml_text.strip())
    data: dict[str, str] = {}
    for elem in root.iter():
        tag = elem.tag.split("}")[-1]
        if elem.text and elem.text.strip():
            data[tag] = elem.text.strip()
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
        "BSTAR": float(data.get("BSTAR", 0.0001)),
    }


def _parse_custom_multiformat_text(raw_text: str, fmt_choice: str) -> dict[str, Any]:
    """Parse pasted OMM JSON, OMM XML, CCSDS OEM, or Cartesian CSV/JSON into a GCRF bundle."""
    text = raw_text.strip()
    if not text:
        raise ValueError("Input text box is empty.")

    if fmt_choice == "CCSDS OMM JSON":
        parsed = json.loads(text)
        record = parsed[0] if isinstance(parsed, list) else parsed
        return _omm_record_to_bundle(record, "CCSDS OMM JSON (Imported)")

    if fmt_choice == "CCSDS OMM XML":
        record = _parse_omm_xml_to_dict(text)
        return _omm_record_to_bundle(record, "CCSDS OMM XML (Imported)")

    if fmt_choice == "CCSDS OEM Ephemeris":
        sat_name = "CCSDS-OEM-SAT"
        ref_frame = "GCRF"
        state_row: list[str] | None = None
        for line in text.splitlines():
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
        epoch_iso = state_row[0] if state_row[0].endswith("Z") else f"{state_row[0]}Z"
        rx, ry, rz = (
            float(state_row[1]) * 1000.0,
            float(state_row[2]) * 1000.0,
            float(state_row[3]) * 1000.0,
        )
        vx, vy, vz = (
            float(state_row[4]) * 1000.0,
            float(state_row[5]) * 1000.0,
            float(state_row[6]) * 1000.0,
        )
        frame_valid = ref_frame if ref_frame in {"GCRF", "ITRF", "TEME"} else "GCRF"
        sat_input = SatelliteInput(
            satellite_name=sat_name,
            epoch=epoch_iso,
            coordinate_frame=frame_valid,
            position_m=Vector3D(x=rx, y=ry, z=rz),
            velocity_m_s=Vector3D(x=vx, y=vy, z=vz),
            source_format="manual",
        )
        r_km = math.sqrt(rx * rx + ry * ry + rz * rz) / 1000.0
        v_km_s = math.sqrt(vx * vx + vy * vy + vz * vz) / 1000.0
        exports = _state_to_operator_exports(
            sat_name,
            epoch_iso,
            frame_valid,
            np.array([rx, ry, rz]),
            np.array([vx, vy, vz]),
        )
        return {
            "satellite_input": sat_input,
            "source_format": f"CCSDS OEM ({frame_valid})",
            "norad_id": 0,
            "mean_alt_km": r_km - RE_WGS84 / 1000.0,
            "speed_km_s": v_km_s,
            "inclination_deg": 0.0,
            "eccentricity": 0.0,
            "omm_json": exports["json"],
            "omm_xml": "<!-- Imported from CCSDS OEM state vector -->",
            "ccsds_oem": text,
            "state_json": exports["json"],
        }

    if text.startswith("{"):
        obj = json.loads(text)
        s_name = str(obj.get("satellite_name", "JSON-STATE-SAT"))
        ep = str(obj.get("epoch", obj.get("epoch_utc", "2026-12-16T06:00:00Z")))
        if not ep.endswith("Z"):
            ep += "Z"
        fr = str(obj.get("coordinate_frame", "GCRF")).upper()
        fr_ok = fr if fr in {"GCRF", "ITRF", "TEME"} else "GCRF"
        pos = obj["position_m"]
        vel = obj["velocity_m_s"]
        rx, ry, rz = float(pos["x"]), float(pos["y"]), float(pos["z"])
        vx, vy, vz = float(vel["x"]), float(vel["y"]), float(vel["z"])
    else:
        rows = [r.strip().split(",") for r in text.splitlines() if r.strip()]
        data_rows = [
            r
            for r in rows
            if len(r) >= 7 and not r[0].lower().startswith(("epoch", "sat"))
        ]
        if not data_rows:
            raise ValueError(
                "Provide CSV row: epoch_utc,x_m,y_m,z_m,vx_m_s,vy_m_s,vz_m_s"
            )
        row0 = data_rows[0]
        if len(row0) >= 9 and not row0[0][0].isdigit():
            s_name = row0[0].strip()
            ep = row0[1].strip()
            fr = row0[2].strip().upper()
            fr_ok = fr if fr in {"GCRF", "ITRF", "TEME"} else "GCRF"
            rx, ry, rz = float(row0[3]), float(row0[4]), float(row0[5])
            vx, vy, vz = float(row0[6]), float(row0[7]), float(row0[8])
        else:
            s_name = "CSV-STATE-SAT"
            ep = row0[0].strip()
            fr_ok = "GCRF"
            rx, ry, rz = float(row0[1]), float(row0[2]), float(row0[3])
            vx, vy, vz = float(row0[4]), float(row0[5]), float(row0[6])
        if not ep.endswith("Z"):
            ep += "Z"

    sat_input = SatelliteInput(
        satellite_name=s_name,
        epoch=ep,
        coordinate_frame=fr_ok,
        position_m=Vector3D(x=rx, y=ry, z=rz),
        velocity_m_s=Vector3D(x=vx, y=vy, z=vz),
        source_format="manual",
    )
    r_km = math.sqrt(rx * rx + ry * ry + rz * rz) / 1000.0
    v_km_s = math.sqrt(vx * vx + vy * vy + vz * vz) / 1000.0
    exports = _state_to_operator_exports(
        s_name, ep, fr_ok, np.array([rx, ry, rz]), np.array([vx, vy, vz])
    )
    return {
        "satellite_input": sat_input,
        "source_format": f"Cartesian State ({fr_ok})",
        "norad_id": 0,
        "mean_alt_km": r_km - RE_WGS84 / 1000.0,
        "speed_km_s": v_km_s,
        "inclination_deg": 0.0,
        "eccentricity": 0.0,
        "omm_json": exports["json"],
        "omm_xml": "<!-- Imported from Cartesian CSV/JSON -->",
        "ccsds_oem": exports["oem"],
        "state_json": exports["json"],
    }


def _fetch_live_celestrak_bundle(norad_id: int, api_format: str) -> dict[str, Any]:
    """Fetch live orbital state from CelesTrak GP API in OMM JSON or OMM XML format."""
    fmt_param = "XML" if api_format == "CCSDS OMM XML" else "JSON"
    url = f"https://celestrak.org/NORAD/elements/gp.php?CATNR={norad_id}&FORMAT={fmt_param}"
    raw = _fetch_url_text(url, timeout_s=10.0)
    if "No GP data found" in raw:
        raise ValueError(
            f"NORAD Catalog ID {norad_id} returned no GP data from CelesTrak."
        )
    if fmt_param == "XML":
        record = _parse_omm_xml_to_dict(raw)
        return _omm_record_to_bundle(record, "Live CelesTrak CCSDS OMM XML")
    parsed = json.loads(raw)
    if not isinstance(parsed, list) or not parsed:
        raise ValueError(f"Unexpected JSON payload for NORAD {norad_id}.")
    return _omm_record_to_bundle(parsed[0], "Live CelesTrak CCSDS OMM JSON")


def classify_ground_destination(lat_deg: float, lon_deg: float) -> str:
    """Return human-readable ground overflight region for WGS84 (lat, lon)."""
    lon = ((lon_deg + 180.0) % 360.0) - 180.0
    lat = lat_deg

    if 6.0 <= lat <= 22.0 and 74.0 <= lon <= 86.0:
        if 11.0 <= lat <= 15.5 and 78.5 <= lon <= 82.5:
            return "India — Chennai / Sriharikota Sector"
        return "India — Peninsular / Deccan"
    if 22.0 < lat <= 36.0 and 68.0 <= lon <= 97.0:
        return "India — Northern / Himalayan Sector"
    if 5.0 <= lat <= 22.0 and 86.0 < lon <= 98.0:
        return "Bay of Bengal"
    if 5.0 <= lat <= 25.0 and 55.0 <= lon < 74.0:
        return "Arabian Sea"

    if lat > 66.5:
        return "Arctic Polar Region"
    if lat < -60.0:
        return "Antarctica / Southern Ocean"

    if -35.0 <= lat <= 37.0 and -18.0 <= lon <= 52.0:
        if lat > 15.0 and lon > 32.0:
            return "Middle East / Red Sea Sector"
        return "Africa"
    if 12.0 <= lat <= 42.0 and 32.0 < lon <= 68.0:
        return "Middle East / Arabian Peninsula"
    if 36.0 < lat <= 66.5 and -10.0 <= lon <= 60.0:
        return "Europe / Mediterranean"
    if 36.0 < lat <= 66.5 and 60.0 < lon <= 180.0:
        return "North Asia / Siberia"
    if 0.0 <= lat <= 36.0 and 98.0 < lon <= 145.0:
        return "East & Southeast Asia"
    if -45.0 <= lat <= -10.0 and 110.0 <= lon <= 180.0:
        return "Australia / Oceania"
    if 15.0 <= lat <= 66.5 and -168.0 <= lon <= -52.0:
        return "North America"
    if -56.0 <= lat < 15.0 and -82.0 <= lon <= -34.0:
        return "South America"

    if -60.0 <= lat <= 66.5 and -52.0 < lon < -10.0:
        return "Atlantic Ocean"
    if -60.0 <= lat < 5.0 and 20.0 <= lon <= 115.0:
        return "Indian Ocean"
    return "Pacific Ocean"


def _gcrf_to_wgs84_and_station(
    x_m: float,
    y_m: float,
    z_m: float,
    epoch_utc: str,
    gs_lat_deg: float = CHENNAI_LAT,
    gs_lon_deg: float = CHENNAI_LON,
    gs_alt_m: float = CHENNAI_ALT_M,
) -> tuple[float, float, float, float, float]:
    """Convert GCRF (m) to WGS84 (lat, lon, alt_km) plus ground-station range and elevation."""
    dt = datetime.fromisoformat(epoch_utc.replace("Z", "+00:00")).astimezone(
        timezone.utc
    )
    yr, mo, dy = dt.year, dt.month, dt.day
    hr = dt.hour + dt.minute / 60.0 + (dt.second + dt.microsecond / 1e6) / 3600.0
    if mo <= 2:
        yr -= 1
        mo += 12
    a_val = yr // 100
    b_val = 2 - a_val + (a_val // 4)
    jd = (
        int(365.25 * (yr + 4716))
        + int(30.6001 * (mo + 1))
        + dy
        + hr / 24.0
        + b_val
        - 1524.5
    )

    t_ut1 = jd - 2451545.0
    era = (2.0 * math.pi * (0.7790572732640 + 1.00273781191135448 * t_ut1)) % (
        2.0 * math.pi
    )
    cos_e, sin_e = math.cos(era), math.sin(era)
    x_ecef = cos_e * x_m + sin_e * y_m
    y_ecef = -sin_e * x_m + cos_e * y_m
    z_ecef = z_m

    a = RE_WGS84
    f = 1.0 / 298.257223563
    b = a * (1.0 - f)
    e2 = 1.0 - (b * b) / (a * a)
    ep2 = (a * a - b * b) / (b * b)

    p = math.hypot(x_ecef, y_ecef)
    lon_rad = math.atan2(y_ecef, x_ecef)
    theta = math.atan2(z_ecef * a, p * b)
    lat_rad = math.atan2(
        z_ecef + ep2 * b * (math.sin(theta) ** 3),
        p - e2 * a * (math.cos(theta) ** 3),
    )
    sin_lat = math.sin(lat_rad)
    n_val = a / math.sqrt(1.0 - e2 * sin_lat * sin_lat)
    alt_m = (
        (p / math.cos(lat_rad)) - n_val
        if abs(math.cos(lat_rad)) > 1e-10
        else abs(z_ecef) - b
    )

    gs_lat = math.radians(gs_lat_deg)
    gs_lon = math.radians(gs_lon_deg)
    n_gs = a / math.sqrt(1.0 - e2 * (math.sin(gs_lat) ** 2))
    gs_x = (n_gs + gs_alt_m) * math.cos(gs_lat) * math.cos(gs_lon)
    gs_y = (n_gs + gs_alt_m) * math.cos(gs_lat) * math.sin(gs_lon)
    gs_z = (n_gs * (1.0 - e2) + gs_alt_m) * math.sin(gs_lat)

    dx, dy_e, dz = x_ecef - gs_x, y_ecef - gs_y, z_ecef - gs_z
    rng_m = math.sqrt(dx * dx + dy_e * dy_e + dz * dz)
    up_x = math.cos(gs_lat) * math.cos(gs_lon)
    up_y = math.cos(gs_lat) * math.sin(gs_lon)
    up_z = math.sin(gs_lat)
    sin_el = (dx * up_x + dy_e * up_y + dz * up_z) / max(rng_m, 1.0)
    el_deg = math.degrees(math.asin(max(-1.0, min(1.0, sin_el))))

    return (
        math.degrees(lat_rad),
        math.degrees(lon_rad),
        alt_m / 1000.0,
        rng_m / 1000.0,
        el_deg,
    )


def _compute_ground_track_dataframe(
    states: list[Any],
    sat_name: str,
    gs_id: str = "CHENNAI-GS1",
    gs_lat: float = CHENNAI_LAT,
    gs_lon: float = CHENNAI_LON,
    gs_alt_m: float = CHENNAI_ALT_M,
) -> pd.DataFrame:
    """Convert GCRF states to WGS84 Lat, Lon, Altitude, Destination, and ground-station range."""
    t0 = datetime.fromisoformat(states[0].epoch.replace("Z", "+00:00"))
    rows: list[dict[str, Any]] = []

    for idx, state in enumerate(states):
        epoch_str = state.epoch
        dt_now = datetime.fromisoformat(epoch_str.replace("Z", "+00:00"))
        elapsed_hr = (dt_now - t0).total_seconds() / 3600.0
        px = float(state.position_m.x)
        py = float(state.position_m.y)
        pz = float(state.position_m.z)
        vx, vy, vz = (
            float(state.velocity_m_s.x),
            float(state.velocity_m_s.y),
            float(state.velocity_m_s.z),
        )
        lat_deg, lon_deg, alt_km, rng_km, el_deg = _gcrf_to_wgs84_and_station(
            px, py, pz, epoch_str, gs_lat, gs_lon, gs_alt_m
        )
        speed_km_s = math.sqrt(vx * vx + vy * vy + vz * vz) / 1000.0
        dest = classify_ground_destination(lat_deg, lon_deg)

        rows.append(
            {
                "Step": idx,
                "Satellite": sat_name,
                "Epoch (UTC)": epoch_str,
                "Elapsed (hr)": round(elapsed_hr, 4),
                "Latitude (deg)": round(lat_deg, 5),
                "Longitude (deg)": round(lon_deg, 5),
                "Altitude (km)": round(alt_km, 3),
                "Destination / Overflight Region": dest,
                "Speed (km/s)": round(speed_km_s, 4),
                f"{gs_id} Slant Range (km)": round(rng_km, 1),
                f"{gs_id} Elevation (deg)": round(el_deg, 2),
                "X_GCRF (km)": round(px / 1000.0, 3),
                "Y_GCRF (km)": round(py / 1000.0, 3),
                "Z_GCRF (km)": round(pz / 1000.0, 3),
                "Vx_GCRF (km/s)": round(vx / 1000.0, 5),
                "Vy_GCRF (km/s)": round(vy / 1000.0, 5),
                "Vz_GCRF (km/s)": round(vz / 1000.0, 5),
            }
        )

    return pd.DataFrame(rows)


def _extract_station_passes(
    df_gt: pd.DataFrame, gs_id: str, min_el_deg: float
) -> pd.DataFrame:
    """Extract AOS, Max Elevation, LOS, and Duration windows from a ground-track DataFrame."""
    el_col = f"{gs_id} Elevation (deg)"
    rng_col = f"{gs_id} Slant Range (km)"
    if el_col not in df_gt.columns or df_gt.empty:
        return pd.DataFrame()

    elevs = df_gt[el_col].to_numpy()
    rngs = df_gt[rng_col].to_numpy()
    epochs = df_gt["Epoch (UTC)"].tolist()
    hrs = df_gt["Elapsed (hr)"].to_numpy()

    passes: list[dict[str, Any]] = []
    in_pass = False
    start_idx = 0

    for i, el in enumerate(elevs):
        if el >= min_el_deg and not in_pass:
            in_pass = True
            start_idx = i
        elif (el < min_el_deg or i == len(elevs) - 1) and in_pass:
            end_idx = i - 1 if el < min_el_deg else i
            seg_el = elevs[start_idx : end_idx + 1]
            seg_rng = rngs[start_idx : end_idx + 1]
            peak_offset = int(np.argmax(seg_el))
            peak_idx = start_idx + peak_offset
            dur_min = max(0.0, (hrs[end_idx] - hrs[start_idx]) * 60.0)
            passes.append(
                {
                    "Pass #": len(passes) + 1,
                    "Ground Station": gs_id,
                    "AOS (UTC)": epochs[start_idx],
                    "Max El Time (UTC)": epochs[peak_idx],
                    "LOS (UTC)": epochs[end_idx],
                    "Duration (min)": round(dur_min, 2),
                    "Max Elevation (deg)": round(float(seg_el[peak_offset]), 2),
                    "Min Slant Range (km)": round(float(np.min(seg_rng)), 1),
                }
            )
            in_pass = False

    return pd.DataFrame(passes)


def _find_active_ephemeris() -> Any | None:
    """Locate the most recently propagated Ephemeris object in Streamlit session_state."""
    ephem = st.session_state.get("latest_propagated_ephemeris")
    if ephem is not None and getattr(ephem, "segments", None):
        return ephem
    for val in st.session_state.values():
        if hasattr(val, "segments") and getattr(val, "satellite_name", None):
            segs = getattr(val, "segments", [])
            if segs and hasattr(segs[0], "states") and len(segs[0].states) > 1:
                return val
    return None


def _run_preset_propagation(preset: str, duration_days: float, step_s: float) -> Any:
    """Run a clean Orekit numerical propagation for the selected preset in Tab 2."""
    epoch0 = "2026-12-16T00:00:00Z"
    if preset.startswith("MEO"):
        r_m = 26_559_700.0
        inc_rad = math.radians(55.0)
        v_c = math.sqrt(MU_EARTH / r_m)
        sat = SatelliteInput(
            satellite_name="MEO-NAV-30DAY",
            epoch=epoch0,
            coordinate_frame="GCRF",
            position_m=Vector3D(x=r_m, y=0.0, z=0.0),
            velocity_m_s=Vector3D(
                x=0.0, y=v_c * math.cos(inc_rad), z=v_c * math.sin(inc_rad)
            ),
            source_format="manual",
        )
        cfg = num_mod.OrekitPropagatorConfig(
            gravity_degree=12,
            gravity_order=12,
            enable_drag=False,
            enable_srp=True,
            srp_area_m2=20.0,
            mass_kg=2160.0,
            enable_sun_gravity=True,
            enable_moon_gravity=True,
            enable_relativity=True,
        )
    elif preset.startswith("GEO"):
        r_m = 42_164_140.0
        inc_rad = math.radians(0.05)
        v_c = math.sqrt(MU_EARTH / r_m)
        sat = SatelliteInput(
            satellite_name="GEO-SAT-36K",
            epoch=epoch0,
            coordinate_frame="GCRF",
            position_m=Vector3D(x=r_m, y=0.0, z=0.0),
            velocity_m_s=Vector3D(
                x=0.0, y=v_c * math.cos(inc_rad), z=v_c * math.sin(inc_rad)
            ),
            source_format="manual",
        )
        cfg = num_mod.OrekitPropagatorConfig(
            gravity_degree=12,
            gravity_order=12,
            enable_drag=False,
            enable_srp=True,
            enable_sun_gravity=True,
            enable_moon_gravity=True,
        )
    else:
        r_m = RE_WGS84 + 500_000.0
        inc_rad = math.radians(97.4)
        v_c = math.sqrt(MU_EARTH / r_m)
        sat = SatelliteInput(
            satellite_name="LEO-SSO-500KM",
            epoch=epoch0,
            coordinate_frame="GCRF",
            position_m=Vector3D(x=r_m, y=0.0, z=0.0),
            velocity_m_s=Vector3D(
                x=0.0, y=v_c * math.cos(inc_rad), z=v_c * math.sin(inc_rad)
            ),
            source_format="manual",
        )
        cfg = num_mod.OrekitPropagatorConfig(
            gravity_degree=20,
            gravity_order=20,
            enable_drag=True,
            atmosphere_model="nrlmsise00",
            enable_srp=True,
            enable_sun_gravity=True,
            enable_moon_gravity=True,
        )

    ephem = num_mod.propagate_orekit_numerical(
        sat, duration_s=duration_days * 86400.0, step_s=step_s, config=cfg
    )
    st.session_state["latest_propagated_ephemeris"] = ephem
    return ephem


def _build_animated_3d_orbit_figure(
    df: pd.DataFrame, max_frames: int = 90
) -> go.Figure:
    """Build auto-scaled 3D Earth + animated moving orbit line with Play/Pause controls."""
    n_pts = len(df)
    stride = max(1, n_pts // max_frames)
    frame_indices = list(range(0, n_pts, stride))
    if frame_indices[-1] != n_pts - 1:
        frame_indices.append(n_pts - 1)

    u = np.linspace(0, 2 * np.pi, 36)
    v = np.linspace(0, np.pi, 24)
    re_km = RE_WGS84 / 1000.0
    ex = re_km * np.outer(np.cos(u), np.sin(v))
    ey = re_km * np.outer(np.sin(u), np.sin(v))
    ez = re_km * np.outer(np.ones_like(u), np.cos(v))

    x_all = df["X_GCRF (km)"].to_numpy()
    y_all = df["Y_GCRF (km)"].to_numpy()
    z_all = df["Z_GCRF (km)"].to_numpy()

    max_extent = float(np.max(np.abs(np.concatenate([x_all, y_all, z_all])))) * 1.12
    max_extent = max(max_extent, re_km * 1.35)

    trail_len = max(15, n_pts // 12)
    init_end = frame_indices[min(1, len(frame_indices) - 1)]
    init_start = max(0, init_end - trail_len)

    fig = go.Figure(
        data=[
            go.Surface(
                x=ex,
                y=ey,
                z=ez,
                colorscale=[[0.0, "#0c4a6e"], [0.5, "#0284c7"], [1.0, "#38bdf8"]],
                showscale=False,
                opacity=0.88,
                name="Earth (WGS84)",
                hoverinfo="skip",
            ),
            go.Scatter3d(
                x=x_all,
                y=y_all,
                z=z_all,
                mode="lines",
                name="Full Orbit Path",
                line={"color": "rgba(56, 189, 248, 0.28)", "width": 2},
            ),
            go.Scatter3d(
                x=x_all[init_start : init_end + 1],
                y=y_all[init_start : init_end + 1],
                z=z_all[init_start : init_end + 1],
                mode="lines",
                name="Active Moving Trail",
                line={"color": "#22d3ee", "width": 5},
            ),
            go.Scatter3d(
                x=[x_all[init_end]],
                y=[y_all[init_end]],
                z=[z_all[init_end]],
                mode="markers+text",
                name="Satellite Live Position",
                text=[f"{df['Satellite'].iloc[0]}"],
                textposition="top center",
                marker={
                    "size": 7,
                    "color": "#f43f5e",
                    "line": {"color": "#ffffff", "width": 1.5},
                },
            ),
        ]
    )

    frames: list[go.Frame] = []
    slider_steps: list[dict[str, Any]] = []
    for k in frame_indices:
        s0 = max(0, k - trail_len)
        epoch_lbl = str(df["Epoch (UTC)"].iloc[k])[:16].replace("T", " ")
        dest_lbl = str(df["Destination / Overflight Region"].iloc[k])
        frames.append(
            go.Frame(
                name=str(k),
                data=[
                    go.Scatter3d(
                        x=x_all[s0 : k + 1],
                        y=y_all[s0 : k + 1],
                        z=z_all[s0 : k + 1],
                    ),
                    go.Scatter3d(
                        x=[x_all[k]],
                        y=[y_all[k]],
                        z=[z_all[k]],
                        text=[f"{epoch_lbl} | {dest_lbl}"],
                    ),
                ],
                traces=[2, 3],
            )
        )
        slider_steps.append(
            {
                "method": "animate",
                "label": f"{df['Elapsed (hr)'].iloc[k]:.1f}h",
                "args": [
                    [str(k)],
                    {"frame": {"duration": 50, "redraw": True}, "mode": "immediate"},
                ],
            }
        )

    fig.frames = frames
    fig.update_layout(
        height=520,
        margin={"l": 0, "r": 0, "t": 35, "b": 0},
        paper_bgcolor="rgba(0,0,0,0)",
        scene={
            "xaxis": {
                "title": "X GCRF (km)",
                "range": [-max_extent, max_extent],
                "backgroundcolor": "rgba(15,23,42,0.5)",
            },
            "yaxis": {
                "title": "Y GCRF (km)",
                "range": [-max_extent, max_extent],
                "backgroundcolor": "rgba(15,23,42,0.5)",
            },
            "zaxis": {
                "title": "Z GCRF (km)",
                "range": [-max_extent, max_extent],
                "backgroundcolor": "rgba(15,23,42,0.5)",
            },
            "aspectmode": "cube",
        },
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.01, "x": 0.0},
        updatemenus=[
            {
                "type": "buttons",
                "showactive": False,
                "x": 0.02,
                "y": 0.06,
                "buttons": [
                    {
                        "label": "▶ Play Moving Orbit",
                        "method": "animate",
                        "args": [
                            None,
                            {
                                "frame": {"duration": 60, "redraw": True},
                                "fromcurrent": True,
                                "transition": {"duration": 0},
                            },
                        ],
                    },
                    {
                        "label": "⏸ Pause",
                        "method": "animate",
                        "args": [
                            [None],
                            {
                                "frame": {"duration": 0, "redraw": False},
                                "mode": "immediate",
                            },
                        ],
                    },
                ],
            }
        ],
        sliders=[
            {
                "active": 0,
                "x": 0.25,
                "len": 0.72,
                "y": 0.06,
                "currentvalue": {"prefix": "Elapsed Time: "},
                "steps": slider_steps,
            }
        ],
    )
    return fig


def _build_animated_ground_track_figure(
    df: pd.DataFrame, max_frames: int = 90
) -> go.Figure:
    """Build animated 2D world ground track with moving satellite marker and ISRO stations."""
    n_pts = len(df)
    stride = max(1, n_pts // max_frames)
    frame_indices = list(range(0, n_pts, stride))
    if frame_indices[-1] != n_pts - 1:
        frame_indices.append(n_pts - 1)

    lats = df["Latitude (deg)"].to_numpy()
    lons = df["Longitude (deg)"].to_numpy()

    lon_plot: list[float | None] = []
    lat_plot: list[float | None] = []
    for i in range(n_pts):
        if i > 0 and abs(lons[i] - lons[i - 1]) > 180.0:
            lon_plot.append(None)
            lat_plot.append(None)
        lon_plot.append(float(lons[i]))
        lat_plot.append(float(lats[i]))

    fig = go.Figure(
        data=[
            go.Scattergeo(
                lon=lon_plot,
                lat=lat_plot,
                mode="lines",
                name="Ground Track Path",
                line={"color": "#38bdf8", "width": 1.8},
            ),
            go.Scattergeo(
                lon=[77.515, 80.230],
                lat=[13.034, 13.720],
                mode="markers+text",
                name="ISRO Stations (ISTRAC-BLR / SDSC-SHAR)",
                text=["ISTRAC-BLR", "SDSC-SHAR"],
                textposition="bottom right",
                marker={"size": 9, "color": "#22c55e", "symbol": "triangle-up"},
            ),
            go.Scattergeo(
                lon=[float(lons[0])],
                lat=[float(lats[0])],
                mode="markers+text",
                name="Moving Sub-Satellite Point",
                text=[str(df["Destination / Overflight Region"].iloc[0])],
                textposition="top center",
                marker={"size": 11, "color": "#f43f5e"},
            ),
        ]
    )

    frames: list[go.Frame] = []
    for k in frame_indices:
        lat_val = df["Latitude (deg)"].iloc[k]
        lon_val = df["Longitude (deg)"].iloc[k]
        reg_val = df["Destination / Overflight Region"].iloc[k]
        frames.append(
            go.Frame(
                name=str(k),
                data=[
                    go.Scattergeo(
                        lon=[float(lons[k])],
                        lat=[float(lats[k])],
                        text=[f"{lat_val:.2f}°, {lon_val:.2f}° ({reg_val})"],
                    )
                ],
                traces=[2],
            )
        )
    fig.frames = frames
    fig.update_geos(
        projection_type="natural earth",
        showland=True,
        landcolor="rgb(30, 41, 59)",
        showocean=True,
        oceancolor="rgb(15, 23, 42)",
        showcoastlines=True,
        coastlinecolor="rgb(100, 116, 139)",
        showcountries=True,
        countrycolor="rgb(71, 85, 105)",
    )
    fig.update_layout(
        height=420,
        margin={"l": 0, "r": 0, "t": 30, "b": 0},
        paper_bgcolor="rgba(0,0,0,0)",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.01, "x": 0.0},
        updatemenus=[
            {
                "type": "buttons",
                "showactive": False,
                "x": 0.02,
                "y": 0.04,
                "buttons": [
                    {
                        "label": "▶ Play Ground Track",
                        "method": "animate",
                        "args": [
                            None,
                            {
                                "frame": {"duration": 60, "redraw": True},
                                "fromcurrent": True,
                            },
                        ],
                    },
                    {
                        "label": "⏸ Pause",
                        "method": "animate",
                        "args": [
                            [None],
                            {
                                "frame": {"duration": 0, "redraw": False},
                                "mode": "immediate",
                            },
                        ],
                    },
                ],
            }
        ],
    )
    return fig


def _render_satellite_operator_tab() -> None:
    """Render dedicated Satellite Operator tab with all 7 operational input formats."""
    st.subheader("Satellite Operator Input Console (Standard Flight-Dynamics Formats)")
    st.caption(
        "Enter satellite orbital state data in the exact format used by operational flight "
        "dynamics teams: Classical Keplerian Elements, Cartesian State Vectors (Form / CSV / "
        "JSON), CCSDS OMM (Live NORAD Fetch or Paste), Two-Line Elements (TLE), CCSDS OEM "
        "Ephemeris, Equinoctial Elements, or Geodetic Launch/SECO Burnout Telemetry."
    )

    op_format = st.selectbox(
        "Select Satellite Operator Input Format",
        [
            "1. Classical Keplerian Elements (a, e, i, Ω, ω, ν / M)",
            "2. Cartesian State Vector (X, Y, Z, VX, VY, VZ — Form or CSV/JSON)",
            "3. CCSDS OMM (Orbit Mean-Elements Message — Live NORAD Fetch or JSON/XML)",
            "4. Two-Line Element Set (TLE — NORAD 2-Line / 3-Line with Checksum Auto-Fix)",
            "5. CCSDS OEM (Orbit Ephemeris Message — Agency Trajectory File)",
            "6. Equinoctial Elements (a, h, k, p, q, L — GEO / MEO Station-Keeping)",
            "7. Geodetic Launch Injection (SECO Burnout — Lat, Lon, Alt, Speed, Azimuth, γ)",
        ],
        key="op_tab_format_select",
    )

    col_left, col_right = st.columns([1.15, 1.35], gap="large")

    sat_name = "SAT-OPS-01"
    epoch_iso = "2026-12-16T06:00:00Z"
    coord_frame = "GCRF"
    r_gcrf = np.array([6878137.0, 0.0, 0.0], dtype=float)
    v_gcrf = np.array([0.0, -980.470, 7549.204], dtype=float)
    parse_error: str | None = None

    with col_left:
        st.markdown(f"**Operator Input Sheet — `{op_format.split(' (')[0]}`**")

        if op_format.startswith("1. Classical Keplerian"):
            c1, c2 = st.columns(2)
            sat_name = c1.text_input(
                "Satellite ID / Name", value="CARTOSAT-3-OPS", key="op_kep_name"
            )
            epoch_iso = c2.text_input(
                "Epoch (UTC)", value="2026-12-16T06:00:00Z", key="op_kep_ep"
            )
            k1, k2 = st.columns(2)
            a_km = float(
                k1.number_input(
                    "Semi-Major Axis a (km)",
                    min_value=6450.0,
                    max_value=200000.0,
                    value=6887.137,
                    step=10.0,
                    format="%.3f",
                    key="op_kep_a",
                )
            )
            ecc = float(
                k2.number_input(
                    "Eccentricity e",
                    min_value=0.0,
                    max_value=0.98,
                    value=0.001120,
                    step=0.0005,
                    format="%.6f",
                    key="op_kep_e",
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
                    key="op_kep_i",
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
                    key="op_kep_raan",
                )
            )
            k5, k6 = st.columns(2)
            argp_deg = float(
                k5.number_input(
                    "Argument of Perigee ω (°)",
                    min_value=0.0,
                    max_value=360.0,
                    value=112.4000,
                    step=0.5,
                    format="%.4f",
                    key="op_kep_argp",
                )
            )
            anom_type = k6.selectbox(
                "Anomaly Type",
                ["True Anomaly ν (°)", "Mean Anomaly M (°)"],
                key="op_kep_atype",
            )
            anom_val = float(
                st.number_input(
                    anom_type,
                    min_value=0.0,
                    max_value=360.0,
                    value=0.0000,
                    step=1.0,
                    format="%.4f",
                    key="op_kep_anom",
                )
            )
            nu_deg = (
                _mean_to_true_anomaly_deg(anom_val, ecc)
                if anom_type.startswith("Mean")
                else anom_val
            )
            r_gcrf, v_gcrf = _keplerian_6dof_to_gcrf(
                a_km, ecc, inc_deg, raan_deg, argp_deg, nu_deg
            )

        elif op_format.startswith("2. Cartesian State"):
            cart_sub = st.radio(
                "Cartesian Entry Method",
                ["6-Box Operator Form (m, m/s)", "Paste CSV or JSON State Vector"],
                horizontal=True,
                key="op_cart_submode",
            )
            if cart_sub.startswith("6-Box"):
                c1, c2, c3 = st.columns([1.1, 1.1, 0.8])
                sat_name = c1.text_input(
                    "Satellite ID / Name", value="SAT-GCRF-01", key="op_cart_name"
                )
                epoch_iso = c2.text_input(
                    "Epoch (UTC)", value="2026-12-16T06:00:00Z", key="op_cart_ep"
                )
                coord_frame = c3.selectbox(
                    "Frame", ["GCRF", "ITRF", "TEME"], index=0, key="op_cart_fr"
                )
                p1, p2, p3 = st.columns(3)
                rx = float(
                    p1.number_input(
                        "X (m)",
                        value=6878137.00,
                        step=100.0,
                        format="%.2f",
                        key="op_cart_x",
                    )
                )
                ry = float(
                    p2.number_input(
                        "Y (m)", value=0.00, step=100.0, format="%.2f", key="op_cart_y"
                    )
                )
                rz = float(
                    p3.number_input(
                        "Z (m)", value=0.00, step=100.0, format="%.2f", key="op_cart_z"
                    )
                )
                v1, v2, v3 = st.columns(3)
                vx = float(
                    v1.number_input(
                        "VX (m/s)",
                        value=0.000,
                        step=1.0,
                        format="%.3f",
                        key="op_cart_vx",
                    )
                )
                vy = float(
                    v2.number_input(
                        "VY (m/s)",
                        value=-980.470,
                        step=1.0,
                        format="%.3f",
                        key="op_cart_vy",
                    )
                )
                vz = float(
                    v3.number_input(
                        "VZ (m/s)",
                        value=7549.204,
                        step=1.0,
                        format="%.3f",
                        key="op_cart_vz",
                    )
                )
                r_gcrf = np.array([rx, ry, rz], dtype=float)
                v_gcrf = np.array([vx, vy, vz], dtype=float)
            else:
                default_csv = (
                    "satellite_name,epoch_utc,frame,x_m,y_m,z_m,vx_m_s,vy_m_s,vz_m_s\n"
                    "SAT-SSO-500,2026-12-16T06:00:00Z,GCRF,"
                    "6878137.00,0.00,0.00,0.000,-980.470,7549.204"
                )
                raw_cart = st.text_area(
                    "Paste Cartesian CSV or JSON",
                    value=default_csv,
                    height=135,
                    key="op_cart_paste",
                )
                try:
                    b_c = _parse_custom_multiformat_text(raw_cart, "GCRF Cartesian CSV")
                    s_c: SatelliteInput = b_c["satellite_input"]
                    sat_name = s_c.satellite_name
                    epoch_iso = s_c.epoch
                    coord_frame = s_c.coordinate_frame
                    r_gcrf = np.array(
                        [s_c.position_m.x, s_c.position_m.y, s_c.position_m.z],
                        dtype=float,
                    )
                    v_gcrf = np.array(
                        [s_c.velocity_m_s.x, s_c.velocity_m_s.y, s_c.velocity_m_s.z],
                        dtype=float,
                    )
                except (ValueError, KeyError, json.JSONDecodeError) as exc:
                    parse_error = str(exc)
                    st.error(f"Cartesian Parse Error: {exc}")

        elif op_format.startswith("3. CCSDS OMM"):
            omm_mode = st.radio(
                "OMM Acquisition Source",
                ["Live CelesTrak GP Fetch (by NORAD ID)", "Paste CCSDS OMM JSON / XML"],
                horizontal=True,
                key="op_omm_submode",
            )
            if omm_mode.startswith("Live"):
                f1, f2, f3 = st.columns([1.4, 0.9, 0.9])
                cat_choice = f1.selectbox(
                    "Satellite Catalog",
                    list(LIVE_SATELLITE_CATALOG.keys()),
                    key="op_omm_cat",
                )
                norad_val = LIVE_SATELLITE_CATALOG[cat_choice]
                if norad_val == 0:
                    norad_val = int(
                        f2.number_input(
                            "NORAD ID",
                            min_value=1,
                            max_value=999999999,
                            value=44804,
                            step=1,
                            key="op_omm_custom_id",
                        )
                    )
                else:
                    f2.text_input(
                        "NORAD ID", value=str(norad_val), disabled=True, key="op_id_ro"
                    )
                wire_type = f3.selectbox(
                    "Wire Format",
                    ["CCSDS OMM JSON", "CCSDS OMM XML"],
                    key="op_omm_wire",
                )
                if st.button(
                    "🌐 Fetch Live CCSDS OMM",
                    use_container_width=True,
                    key="op_fetch_btn",
                ):
                    with st.spinner(
                        f"Fetching live {wire_type} for NORAD {norad_val}..."
                    ):
                        try:
                            b_live = _fetch_live_celestrak_bundle(norad_val, wire_type)
                            st.session_state["op_cached_omm_bundle"] = b_live
                        except (
                            urllib.error.URLError,
                            TimeoutError,
                            ValueError,
                            KeyError,
                            json.JSONDecodeError,
                            OSError,
                        ) as exc:
                            st.error(f"CelesTrak fetch error: {exc}")

                cached_b = st.session_state.get("op_cached_omm_bundle")
                if cached_b is not None:
                    s_in: SatelliteInput = cached_b["satellite_input"]
                    sat_name = s_in.satellite_name
                    epoch_iso = s_in.epoch
                    r_gcrf = np.array(
                        [s_in.position_m.x, s_in.position_m.y, s_in.position_m.z],
                        dtype=float,
                    )
                    v_gcrf = np.array(
                        [s_in.velocity_m_s.x, s_in.velocity_m_s.y, s_in.velocity_m_s.z],
                        dtype=float,
                    )
                    st.code(
                        cached_b["omm_xml"]
                        if wire_type == "CCSDS OMM XML"
                        else cached_b["omm_json"],
                        language="xml" if wire_type == "CCSDS OMM XML" else "json",
                    )
                else:
                    st.info(
                        "Click **🌐 Fetch Live CCSDS OMM** to pull real-time catalog elements."
                    )
            else:
                omm_fmt = st.selectbox(
                    "OMM Format",
                    ["CCSDS OMM JSON", "CCSDS OMM XML"],
                    key="op_omm_paste_fmt",
                )
                default_omm = (
                    json.dumps(
                        {
                            "OBJECT_NAME": "CARTOSAT-3",
                            "OBJECT_ID": "2019-081A",
                            "NORAD_CAT_ID": 44804,
                            "EPOCH": "2026-12-16T06:00:00.000Z",
                            "MEAN_MOTION": 15.192415,
                            "ECCENTRICITY": 0.00112,
                            "INCLINATION": 97.5012,
                            "RA_OF_ASC_NODE": 58.24,
                            "ARG_OF_PERICENTER": 112.40,
                            "MEAN_ANOMALY": 247.80,
                            "BSTAR": 0.000085,
                        },
                        indent=2,
                    )
                    if omm_fmt == "CCSDS OMM JSON"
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
                omm_raw = st.text_area(
                    "Paste CCSDS OMM Payload",
                    value=default_omm,
                    height=180,
                    key="op_omm_raw",
                )
                try:
                    b_omm = _parse_custom_multiformat_text(omm_raw, omm_fmt)
                    s_in = b_omm["satellite_input"]
                    sat_name = s_in.satellite_name
                    epoch_iso = s_in.epoch
                    r_gcrf = np.array(
                        [s_in.position_m.x, s_in.position_m.y, s_in.position_m.z],
                        dtype=float,
                    )
                    v_gcrf = np.array(
                        [s_in.velocity_m_s.x, s_in.velocity_m_s.y, s_in.velocity_m_s.z],
                        dtype=float,
                    )
                except (
                    ValueError,
                    KeyError,
                    json.JSONDecodeError,
                    ET.ParseError,
                ) as exc:
                    parse_error = str(exc)
                    st.error(f"OMM Parse Error: {exc}")

        elif op_format.startswith("4. Two-Line Element"):
            default_tle = (
                "CARTOSAT-3\n"
                "1 44804U 19081A   26350.25000000  .00001234  00000-0  65432-4 0  9996\n"
                "2 44804  97.4000  58.2400 0001200 112.4000 247.7200 15.21936487384128"
            )
            tle_raw = st.text_area(
                "Paste 2-Line or 3-Line NORAD TLE",
                value=default_tle,
                height=130,
                key="op_tle_text",
            )
            try:
                tle_info = _parse_tle_block(tle_raw)
                sat_name = str(tle_info["OBJECT_NAME"])
                epoch_iso = str(tle_info["EPOCH"])
                r_gcrf, v_gcrf, _ = _kepler_elements_to_gcrf(
                    float(tle_info["MEAN_MOTION"]),
                    float(tle_info["ECCENTRICITY"]),
                    float(tle_info["INCLINATION"]),
                    float(tle_info["RA_OF_ASC_NODE"]),
                    float(tle_info["ARG_OF_PERICENTER"]),
                    float(tle_info["MEAN_ANOMALY"]),
                )
                chk_msg = (
                    "Modulo-10 Checksums Verified"
                    if tle_info["checksum_valid"]
                    else "Auto-Repaired Modulo-10 Checksum Digit"
                )
                st.caption(
                    f"NORAD ID {tle_info['NORAD_CAT_ID']} | Epoch {epoch_iso} | {chk_msg}"
                )
            except ValueError as exc:
                parse_error = str(exc)
                st.error(f"TLE Parse Error: {exc}")

        elif op_format.startswith("5. CCSDS OEM"):
            default_oem = (
                "CCSDS_OEM_VERS = 2.0\n"
                "CREATION_DATE = 2026-12-16T05:55:00Z\n"
                "ORIGINATOR = ISTRAC-FLIGHT-DYNAMICS\n"
                "META_START\n"
                "OBJECT_NAME = EOS-06-OPS\n"
                "OBJECT_ID = 2022-158A\n"
                "CENTER_NAME = EARTH\n"
                "REF_FRAME = GCRF\n"
                "TIME_SYSTEM = UTC\n"
                "START_TIME = 2026-12-16T06:00:00.000\n"
                "STOP_TIME = 2026-12-16T06:02:00.000\n"
                "META_STOP\n\n"
                "2026-12-16T06:00:00.000 7120.137000 0.000000 0.000000 "
                "0.000000 -1.078420 7.404150"
            )
            oem_raw = st.text_area(
                "Paste CCSDS OEM Ephemeris Message",
                value=default_oem,
                height=205,
                key="op_oem_raw",
            )
            try:
                b_oem = _parse_custom_multiformat_text(oem_raw, "CCSDS OEM Ephemeris")
                s_in = b_oem["satellite_input"]
                sat_name = s_in.satellite_name
                epoch_iso = s_in.epoch
                coord_frame = s_in.coordinate_frame
                r_gcrf = np.array(
                    [s_in.position_m.x, s_in.position_m.y, s_in.position_m.z],
                    dtype=float,
                )
                v_gcrf = np.array(
                    [s_in.velocity_m_s.x, s_in.velocity_m_s.y, s_in.velocity_m_s.z],
                    dtype=float,
                )
            except ValueError as exc:
                parse_error = str(exc)
                st.error(f"OEM Parse Error: {exc}")

        elif op_format.startswith("6. Equinoctial Elements"):
            c1, c2 = st.columns(2)
            sat_name = c1.text_input(
                "Satellite ID / Name", value="NAVIC-GEO-01", key="op_eq_name"
            )
            epoch_iso = c2.text_input(
                "Epoch (UTC)", value="2026-12-16T06:00:00Z", key="op_eq_ep"
            )
            e1, e2 = st.columns(2)
            a_km = float(
                e1.number_input(
                    "Semi-Major Axis a (km)",
                    min_value=6450.0,
                    max_value=200000.0,
                    value=42164.140,
                    step=10.0,
                    format="%.3f",
                    key="op_eq_a",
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
                    key="op_eq_l",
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
                    key="op_eq_h",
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
                    key="op_eq_k",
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
                    key="op_eq_p",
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
                    key="op_eq_q",
                )
            )
            r_gcrf, v_gcrf = _equinoctial_to_gcrf(
                a_km, h_eq, k_eq, p_eq, q_eq, true_lon
            )

        else:
            c1, c2 = st.columns(2)
            sat_name = c1.text_input(
                "Launch Vehicle / Stage", value="LV-SECO-500", key="op_sec_n"
            )
            epoch_iso = c2.text_input(
                "SECO Epoch (UTC)", value="2026-12-16T06:00:00Z", key="op_sec_e"
            )
            g1, g2 = st.columns(2)
            lat_deg = float(
                g1.number_input(
                    "Burnout Latitude (°)",
                    min_value=-90.0,
                    max_value=90.0,
                    value=13.720,
                    step=0.1,
                    format="%.4f",
                    key="op_sec_lat",
                )
            )
            lon_deg = float(
                g2.number_input(
                    "Burnout Longitude (°)",
                    min_value=-180.0,
                    max_value=180.0,
                    value=80.230,
                    step=0.1,
                    format="%.4f",
                    key="op_sec_lon",
                )
            )
            g3, g4 = st.columns(2)
            alt_km = float(
                g3.number_input(
                    "Injection Altitude (km)",
                    min_value=100.0,
                    max_value=100000.0,
                    value=500.0,
                    step=10.0,
                    format="%.2f",
                    key="op_sec_alt",
                )
            )
            speed_ms = float(
                g4.number_input(
                    "Inertial Velocity (m/s)",
                    min_value=1000.0,
                    max_value=15000.0,
                    value=7612.61,
                    step=10.0,
                    format="%.2f",
                    key="op_sec_spd",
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
                    key="op_sec_az",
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
                    key="op_sec_fpa",
                )
            )
            r_gcrf, v_gcrf = _geodetic_launch_to_gcrf(
                lat_deg, lon_deg, alt_km, speed_ms, az_deg, fpa_deg, epoch_iso
            )

        st.markdown("**Spacecraft Bus Properties (Drag & Solar Radiation Pressure)**")
        b1, b2, b3, b4 = st.columns(4)
        mass_kg = float(
            b1.number_input(
                "Mass (kg)", min_value=1.0, max_value=50000.0, value=1200.0, step=50.0
            )
        )
        drag_area = float(
            b2.number_input(
                "Drag Area (m²)", min_value=0.01, max_value=200.0, value=6.0, step=0.5
            )
        )
        drag_cd = float(
            b3.number_input(
                "Drag Cd", min_value=0.5, max_value=4.0, value=2.2, step=0.1
            )
        )
        srp_area = float(
            b4.number_input(
                "SRP Area (m²)", min_value=0.01, max_value=200.0, value=10.0, step=0.5
            )
        )

    with col_right:
        r_norm = float(np.linalg.norm(r_gcrf))
        v_norm = float(np.linalg.norm(v_gcrf))
        inv_a = (2.0 / max(r_norm, 1.0)) - (v_norm * v_norm / MU_EARTH)
        a_km_calc = (1.0 / inv_a) / 1000.0 if inv_a > 0 else 0.0
        h_vec = np.cross(r_gcrf, v_gcrf)
        e_vec = (np.cross(v_gcrf, h_vec) / MU_EARTH) - (r_gcrf / max(r_norm, 1.0))
        ecc_calc = float(np.linalg.norm(e_vec))
        inc_calc = math.degrees(
            math.acos(max(-1.0, min(1.0, h_vec[2] / max(np.linalg.norm(h_vec), 1.0))))
        )
        hp_km = a_km_calc * (1.0 - ecc_calc) - RE_WGS84 / 1000.0
        ha_km = a_km_calc * (1.0 + ecc_calc) - RE_WGS84 / 1000.0
        period_min = (
            2.0 * math.pi * math.sqrt(((a_km_calc * 1000.0) ** 3) / MU_EARTH) / 60.0
            if a_km_calc > 0
            else 0.0
        )

        st.markdown(
            "**Converted 6-DOF Inertial State Vector (`GCRF`) & Orbital Geometry**"
        )
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Perigee × Apogee", f"{hp_km:,.0f} × {ha_km:,.0f} km")
        m2.metric("Inclination", f"{inc_calc:.3f}°")
        m3.metric("Orbital Period", f"{period_min:.2f} min")
        m4.metric("Inertial Speed", f"{v_norm / 1000.0:.3f} km/s")

        state_table = pd.DataFrame(
            [
                {
                    "Satellite": sat_name,
                    "Epoch (UTC)": epoch_iso,
                    "Frame": coord_frame,
                    "X (km)": round(r_gcrf[0] / 1000.0, 3),
                    "Y (km)": round(r_gcrf[1] / 1000.0, 3),
                    "Z (km)": round(r_gcrf[2] / 1000.0, 3),
                    "VX (km/s)": round(v_gcrf[0] / 1000.0, 5),
                    "VY (km/s)": round(v_gcrf[1] / 1000.0, 5),
                    "VZ (km/s)": round(v_gcrf[2] / 1000.0, 5),
                }
            ]
        )
        st.dataframe(state_table, use_container_width=True, hide_index=True)

        with st.expander(
            "📄 View Standardized Operator Handoff Formats (JSON / CSV / CCSDS OEM)"
        ):
            exports = _state_to_operator_exports(
                sat_name, epoch_iso, coord_frame, r_gcrf, v_gcrf
            )
            ex1, ex2, ex3 = st.tabs(
                ["GCRF State JSON", "CCSDS OEM Ephemeris", "Cartesian CSV"]
            )
            with ex1:
                st.code(exports["json"], language="json")
            with ex2:
                st.code(exports["oem"], language="text")
            with ex3:
                st.code(exports["csv"], language="text")

        st.markdown(
            "**Propagation Engine, Force Model & ISRO Ground-Station Tracking**"
        )
        e1, e2, e3 = st.columns([1.35, 0.8, 0.85])
        engine_choice = e1.selectbox(
            "Propagation Engine",
            [
                "Orekit Numerical (Full Force Models)",
                "Orekit DSST (Semi-Analytical Mean/Osculating)",
                "Orekit Analytical (J2-J6 Zonal Harmonics)",
            ],
            key="op_engine_choice",
        )
        prop_days = float(
            e2.number_input(
                "Days",
                min_value=0.05,
                max_value=60.0,
                value=1.0,
                step=0.5,
                key="op_dur_days",
            )
        )
        prop_step = float(
            e3.number_input(
                "Step (s)",
                min_value=15.0,
                max_value=3600.0,
                value=60.0,
                step=15.0,
                key="op_step_s",
            )
        )

        f1, f2, f3, f4 = st.columns([1.35, 0.65, 0.75, 0.75])
        gs_label = f1.selectbox(
            "ISRO Ground Station Preset",
            list(ISRO_GROUND_STATIONS.keys()),
            key="op_isro_gs",
        )
        gs_preset = ISRO_GROUND_STATIONS[gs_label]
        grav_deg = int(
            f2.selectbox("Gravity", [12, 20, 36], index=1, key="op_grav_deg")
        )
        en_drag = f3.checkbox(
            "NRLMSISE-00 Drag", value=bool(hp_km < 1500.0), key="op_en_drag"
        )
        sync_noaa = f4.checkbox("Live NOAA F10.7", value=True, key="op_sync_noaa")

        g_c1, g_c2, g_c3, g_c4 = st.columns(4)
        gs_lat_in = float(
            g_c1.number_input(
                "Station Lat (°)",
                min_value=-90.0,
                max_value=90.0,
                value=float(gs_preset["lat"]),
                format="%.3f",
                key=f"gs_lat_{gs_preset['id']}",
            )
        )
        gs_lon_in = float(
            g_c2.number_input(
                "Station Lon (°)",
                min_value=-180.0,
                max_value=180.0,
                value=float(gs_preset["lon"]),
                format="%.3f",
                key=f"gs_lon_{gs_preset['id']}",
            )
        )
        gs_alt_in = float(
            g_c3.number_input(
                "Alt (m)",
                min_value=-100.0,
                max_value=9000.0,
                value=float(gs_preset["alt_m"]),
                format="%.1f",
                key=f"gs_alt_{gs_preset['id']}",
            )
        )
        gs_el_in = float(
            g_c4.number_input(
                "Min Elev (°)",
                min_value=0.0,
                max_value=60.0,
                value=float(gs_preset["min_el"]),
                format="%.1f",
                key=f"gs_el_{gs_preset['id']}",
            )
        )

        if st.button(
            "🚀 Propagate Orbit & Compute ISRO Station Passes",
            type="primary",
            use_container_width=True,
            disabled=bool(parse_error is not None),
        ):
            with st.spinner(f"Propagating {sat_name} via {engine_choice}..."):
                sw = (
                    _fetch_live_noaa_space_weather()
                    if sync_noaa
                    else {"f107": 120.0, "ap": 10.0, "status": "Nominal"}
                )
                cfg = num_mod.OrekitPropagatorConfig(
                    mass_kg=mass_kg,
                    drag_area_m2=drag_area,
                    drag_coeff_cd=drag_cd,
                    srp_area_m2=srp_area,
                    gravity_degree=grav_deg,
                    gravity_order=grav_deg,
                    enable_drag=en_drag,
                    atmosphere_model="nrlmsise00",
                    space_weather_source="CUSTOM_FLUX",
                    solar_f107_daily=float(sw["f107"]),
                    solar_f107_mean=float(sw["f107"]),
                    geomagnetic_ap=float(sw["ap"]),
                    enable_srp=True,
                    enable_sun_gravity=True,
                    enable_moon_gravity=True,
                    enable_relativity=True,
                )
                valid_fr = (
                    coord_frame if coord_frame in {"GCRF", "ITRF", "TEME"} else "GCRF"
                )
                ep_clean = epoch_iso if epoch_iso.endswith("Z") else f"{epoch_iso}Z"
                sat_in_prop = SatelliteInput(
                    satellite_name=sat_name,
                    epoch=ep_clean,
                    coordinate_frame=valid_fr,
                    position_m=Vector3D(
                        x=float(r_gcrf[0]), y=float(r_gcrf[1]), z=float(r_gcrf[2])
                    ),
                    velocity_m_s=Vector3D(
                        x=float(v_gcrf[0]), y=float(v_gcrf[1]), z=float(v_gcrf[2])
                    ),
                    source_format="manual",
                )
                dur_s = prop_days * 86400.0
                if engine_choice.startswith("Orekit DSST"):
                    ephem = num_mod.propagate_orekit_dsst(
                        sat_in_prop, duration_s=dur_s, step_s=prop_step, config=cfg
                    )
                elif engine_choice.startswith("Orekit Analytical"):
                    ana_cfg = num_mod.OrekitPropagatorConfig(
                        gravity_degree=6, gravity_order=0
                    )
                    ephem = num_mod.propagate_orekit_analytical(
                        sat_in_prop, duration_s=dur_s, step_s=prop_step, config=ana_cfg
                    )
                else:
                    ephem = num_mod.propagate_orekit_numerical(
                        sat_in_prop, duration_s=dur_s, step_s=prop_step, config=cfg
                    )

                st.session_state["latest_propagated_ephemeris"] = ephem
                gs_id_str = str(gs_preset["id"])
                df_gt = _compute_ground_track_dataframe(
                    ephem.segments[0].states,
                    sat_name,
                    gs_id=gs_id_str,
                    gs_lat=gs_lat_in,
                    gs_lon=gs_lon_in,
                    gs_alt_m=gs_alt_in,
                )
                st.session_state["latest_ground_track_df"] = df_gt
                df_passes = _extract_station_passes(
                    df_gt, gs_id=gs_id_str, min_el_deg=gs_el_in
                )
                st.session_state["latest_operator_passes_df"] = df_passes
                st.session_state["latest_operator_gs_id"] = gs_id_str

                fin_lat = df_gt["Latitude (deg)"].iloc[-1]
                fin_lon = df_gt["Longitude (deg)"].iloc[-1]
                fin_reg = df_gt["Destination / Overflight Region"].iloc[-1]
                st.success(
                    f"Propagated {sat_name} ({len(df_gt):,} points, F10.7={sw['f107']} sfu) | "
                    f"Final Overflight: {fin_reg} ({fin_lat:.2f}°, {fin_lon:.2f}°) | "
                    f"Found {len(df_passes)} visibility pass(es) over {gs_id_str}. "
                    "Open Tab 2 for the 3D Moving Orbit or Tab 3 to download the CSV!"
                )

        passes_df: pd.DataFrame | None = st.session_state.get(
            "latest_operator_passes_df"
        )
        if passes_df is not None:
            gs_shown = st.session_state.get("latest_operator_gs_id", "ISRO-GS")
            st.markdown(f"**Visibility Passes (AOS / Max El / LOS) over `{gs_shown}`**")
            if passes_df.empty:
                st.info(f"No passes exceeded minimum elevation mask over {gs_shown}.")
            else:
                st.dataframe(
                    passes_df, use_container_width=True, hide_index=True, height=210
                )


def render_orbit_determination_section() -> None:
    """Render 5-tab Satellite Operator, Moving Orbit, Ground-Track CSV, OD & 1-Yr Decay UI."""
    st.divider()
    st.header("Satellite Operator Console, Moving Orbit & Astrodynamics Suite")

    tab_op, tab_orbit, tab_csv, tab_od, tab_decay = st.tabs(
        [
            "🛰️ Satellite Operator",
            "🌍 Interactive Moving Orbit (3D + Ground Track)",
            "📍 Exact Lat / Lon / Destination & CSV Export",
            "🎯 Batch-LS Orbit Determination",
            "📉 1-Year Orbital Decay & Lifetime",
        ]
    )

    with tab_op:
        _render_satellite_operator_tab()

    with tab_orbit:
        c_src, c_dur, c_step, c_btn = st.columns([1.4, 0.8, 0.8, 1.0])
        preset_choice = c_src.selectbox(
            "Orbit Trajectory Source",
            [
                "Use Active Propagated Orbit (Satellite Operator / Sidebar)",
                "MEO Navigation Satellite (20,182 km, 55°, 30 Days)",
                "LEO Sun-Synchronous Satellite (500 km, 97.4°, 1 Day)",
                "GEO Geostationary Satellite (35,786 km, 0.05°, 3 Days)",
            ],
            key="moving_orbit_source",
        )
        quick_days = float(
            c_dur.number_input(
                "Days",
                min_value=0.1,
                max_value=60.0,
                value=30.0,
                step=1.0,
                key="mv_days",
            )
        )
        quick_step = float(
            c_step.number_input(
                "Step (s)",
                min_value=60.0,
                max_value=3600.0,
                value=900.0,
                step=60.0,
                key="mv_step",
            )
        )
        run_mv = c_btn.button(
            "Generate Moving Orbit", type="primary", use_container_width=True
        )

        ephem = _find_active_ephemeris()
        if run_mv or (ephem is None and not preset_choice.startswith("Use Active")):
            sel = (
                preset_choice
                if not preset_choice.startswith("Use Active")
                else "MEO Navigation Satellite (20,182 km, 55°, 30 Days)"
            )
            with st.spinner(f"Computing high-fidelity trajectory for {sel}..."):
                ephem = _run_preset_propagation(
                    sel, duration_days=quick_days, step_s=quick_step
                )
        elif ephem is None:
            with st.spinner("Loading default 30-day MEO moving orbit..."):
                ephem = _run_preset_propagation(
                    "MEO Navigation Satellite (20,182 km, 55°, 30 Days)",
                    duration_days=30.0,
                    step_s=900.0,
                )

        states = ephem.segments[0].states
        sat_name = getattr(ephem, "satellite_name", "SATELLITE")
        df_track: pd.DataFrame | None = st.session_state.get("latest_ground_track_df")
        if df_track is None or len(df_track) != len(states):
            df_track = _compute_ground_track_dataframe(states, sat_name)
            st.session_state["latest_ground_track_df"] = df_track

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Satellite", sat_name)
        k2.metric("Mean Altitude", f"{df_track['Altitude (km)'].mean():,.1f} km")
        k3.metric(
            "Start Overflight", df_track["Destination / Overflight Region"].iloc[0]
        )
        k4.metric(
            "Final Destination", df_track["Destination / Overflight Region"].iloc[-1]
        )

        st.subheader("3D Auto-Scaled Moving Orbit Line (Click ▶ Play Moving Orbit)")
        fig_3d = _build_animated_3d_orbit_figure(df_track)
        st.plotly_chart(fig_3d, use_container_width=True)

        st.subheader("2D World Sub-Satellite Moving Ground Track")
        fig_2d = _build_animated_ground_track_figure(df_track)
        st.plotly_chart(fig_2d, use_container_width=True)

    with tab_csv:
        st.subheader(
            "Exact Geodetic Coordinates (Latitude, Longitude, Altitude) & Destination"
        )
        st.caption(
            "Computed in the rotating WGS84 Earth-fixed frame. Export the complete time-stamped "
            "Latitude, Longitude, Altitude, and Destination dataset to CSV below."
        )
        df_gt: pd.DataFrame | None = st.session_state.get("latest_ground_track_df")
        if df_gt is None or df_gt.empty:
            st.info(
                "Propagate any orbit in the Satellite Operator tab to populate the table."
            )
        else:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Total Ephemeris Points", f"{len(df_gt):,}")
            fin_lat_v = df_gt["Latitude (deg)"].iloc[-1]
            fin_lon_v = df_gt["Longitude (deg)"].iloc[-1]
            m2.metric(
                "Final Latitude / Longitude", f"{fin_lat_v:.3f}°, {fin_lon_v:.3f}°"
            )
            m3.metric("Final Altitude", f"{df_gt['Altitude (km)'].iloc[-1]:,.2f} km")
            fin_dest = df_gt["Destination / Overflight Region"].iloc[-1]
            m4.metric("Final Ground Destination", fin_dest)

            csv_bytes = df_gt.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📥 Download Exact Lat, Lon, Altitude & Destination (CSV)",
                data=csv_bytes,
                file_name=f"{df_gt['Satellite'].iloc[0]}_lat_lon_destination.csv",
                mime="text/csv",
                type="primary",
            )

            region_filter = st.multiselect(
                "Filter by Destination / Overflight Region (optional)",
                options=sorted(
                    df_gt["Destination / Overflight Region"].unique().tolist()
                ),
                default=[],
                key="gt_region_filter",
            )
            df_view = (
                df_gt[df_gt["Destination / Overflight Region"].isin(region_filter)]
                if region_filter
                else df_gt
            )
            st.dataframe(df_view, use_container_width=True, hide_index=True, height=460)

    with tab_od:
        _render_od_tab_content()

    with tab_decay:
        _render_one_year_decay_tab_content()


def _render_od_tab_content() -> None:
    """Render Batch Least-Squares Orbit Determination workbench inside Tab 4."""
    st.subheader("Orbit Determination (Orekit Batch Least-Squares)")
    st.caption(
        "Fit a 6-DOF perturbed numerical trajectory (20x20 gravity + drag + SRP + Sun/Moon) "
        "to noisy 3D GNSS/tracking fixes via Levenberg-Marquardt BatchLSEstimator."
    )

    col_cfg, col_out = st.columns([1.05, 1.45], gap="large")

    with col_cfg:
        scenario = st.selectbox(
            "Tracking Scenario",
            [
                "LEO 520 km GNSS Tracking (100 m noise, 15 km initial offset)",
                "MEO GPS Block IIF 20,200 km (15 m noise, 25 km initial offset)",
                "Custom CSV Observations (epoch_utc, x_m, y_m, z_m)",
            ],
            key="od_scenario_select",
        )
        c1, c2 = st.columns(2)
        grav_deg = int(
            c1.selectbox("OD Gravity Degree/Order", [10, 20, 36], index=1, key="od_deg")
        )
        solve_cd = c2.checkbox("Solve for Drag Cd", value=False, key="od_solve_cd")

        custom_csv = ""
        if scenario.startswith("Custom"):
            custom_csv = st.text_area(
                "Tracking Fixes (CSV: epoch_utc,x_m,y_m,z_m)",
                value=(
                    "2026-12-16T00:00:00Z,6898137.0,0.0,0.0\n"
                    "2026-12-16T00:05:00Z,6545120.0,1365420.0,1723100.0\n"
                    "2026-12-16T00:10:00Z,5521300.0,2591200.0,3270100.0\n"
                    "2026-12-16T00:15:00Z,3931400.0,3552100.0,4482500.0\n"
                ),
                height=140,
                key="od_custom_csv",
            )
        run_od = st.button(
            "Run Batch Least-Squares OD", type="primary", use_container_width=True
        )

    with col_out:
        if run_od:
            with st.spinner("Running Orekit BatchLSEstimator (Levenberg-Marquardt)..."):
                epoch0 = "2026-12-16T00:00:00Z"
                if scenario.startswith("LEO"):
                    a_m = RE_WGS84 + 520_000.0
                    inc_rad = math.radians(51.6)
                    v_c = math.sqrt(MU_EARTH / a_m)
                    true_r0 = np.array([a_m, 0.0, 0.0], dtype=float)
                    true_v0 = np.array(
                        [0.0, v_c * math.cos(inc_rad), v_c * math.sin(inc_rad)],
                        dtype=float,
                    )
                    sigma_m = 100.0
                    dur_s, step_s = 10800.0, 180.0
                    pos_offset = np.array([9500.0, -7800.0, 6900.0])
                    vel_offset = np.array([-6.5, 6.0, -5.2])
                elif scenario.startswith("MEO"):
                    a_m = RE_WGS84 + 20_200_000.0
                    inc_rad = math.radians(55.0)
                    v_c = math.sqrt(MU_EARTH / a_m)
                    true_r0 = np.array([a_m, 0.0, 0.0], dtype=float)
                    true_v0 = np.array(
                        [0.0, v_c * math.cos(inc_rad), v_c * math.sin(inc_rad)],
                        dtype=float,
                    )
                    sigma_m = 15.0
                    dur_s, step_s = 21600.0, 600.0
                    pos_offset = np.array([16000.0, -14000.0, 12500.0])
                    vel_offset = np.array([-3.0, 2.8, -2.5])
                else:
                    raw_lines = custom_csv.strip().splitlines()
                    rows = [r.strip().split(",") for r in raw_lines if r.strip()]
                    obs = [
                        PositionObservation(
                            epoch_utc=r[0].strip(),
                            position_m=(float(r[1]), float(r[2]), float(r[3])),
                            sigma_m=50.0,
                        )
                        for r in rows
                        if len(r) >= 4 and not r[0].lower().startswith("epoch")
                    ]
                    epoch0 = obs[0].epoch_utc
                    true_r0 = np.array(obs[0].position_m, dtype=float)
                    dt_s = 300.0
                    true_v0 = (
                        np.array(obs[1].position_m, dtype=float) - true_r0
                    ) / dt_s
                    pos_offset = np.array([2500.0, -2500.0, 2000.0])
                    vel_offset = np.array([2.0, -2.0, 1.5])
                    sigma_m = 50.0

                if not scenario.startswith("Custom"):
                    truth_sat = SatelliteInput(
                        satellite_name="OD-TRUTH",
                        epoch=epoch0,
                        coordinate_frame="GCRF",
                        position_m=Vector3D(
                            x=float(true_r0[0]),
                            y=float(true_r0[1]),
                            z=float(true_r0[2]),
                        ),
                        velocity_m_s=Vector3D(
                            x=float(true_v0[0]),
                            y=float(true_v0[1]),
                            z=float(true_v0[2]),
                        ),
                        source_format="manual",
                    )
                    truth_cfg = num_mod.OrekitPropagatorConfig(
                        gravity_degree=grav_deg,
                        gravity_order=grav_deg,
                        enable_drag=True,
                        enable_srp=True,
                        enable_sun_gravity=True,
                        enable_moon_gravity=True,
                    )
                    truth_ephem = num_mod.propagate_orekit_numerical(
                        truth_sat, duration_s=dur_s, step_s=step_s, config=truth_cfg
                    )
                    rng = np.random.default_rng(11)
                    obs = [
                        PositionObservation(
                            epoch_utc=state.epoch,
                            position_m=(
                                state.position_m.x + float(rng.normal(0.0, sigma_m)),
                                state.position_m.y + float(rng.normal(0.0, sigma_m)),
                                state.position_m.z + float(rng.normal(0.0, sigma_m)),
                            ),
                            sigma_m=sigma_m,
                        )
                        for state in truth_ephem.segments[0].states
                    ]

                guess_r0 = true_r0 + pos_offset
                guess_v0 = true_v0 + vel_offset
                guess_sat = SatelliteInput(
                    satellite_name="OD-INITIAL-GUESS",
                    epoch=epoch0,
                    coordinate_frame="GCRF",
                    position_m=Vector3D(
                        x=float(guess_r0[0]), y=float(guess_r0[1]), z=float(guess_r0[2])
                    ),
                    velocity_m_s=Vector3D(
                        x=float(guess_v0[0]), y=float(guess_v0[1]), z=float(guess_v0[2])
                    ),
                    source_format="manual",
                )
                od_res = run_batch_ls_orbit_determination(
                    initial_guess=guess_sat,
                    observations=obs,
                    gravity_degree=grav_deg,
                    gravity_order=grav_deg,
                    estimate_drag_cd=solve_cd,
                )

                init_err_m = float(np.linalg.norm(guess_r0 - true_r0))
                est_err_m = float(
                    np.linalg.norm(np.array(od_res.estimated_position_m) - true_r0)
                )
                est_vel_vec = np.array(od_res.estimated_velocity_m_s)
                est_vel_err = float(np.linalg.norm(est_vel_vec - true_v0))

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Initial Pos Error", f"{init_err_m:,.1f} m")
                m2.metric(
                    "Estimated Pos Error",
                    f"{est_err_m:,.2f} m",
                    delta=f"-{(1 - est_err_m / max(init_err_m, 1e-6)) * 100:.2f}%",
                )
                m3.metric("Estimated Vel Error", f"{est_vel_err * 100:.2f} cm/s")
                m4.metric(
                    "Post-Fit RMS",
                    f"{od_res.post_fit_rms_m:.1f} m",
                    delta=f"{od_res.iterations} iters",
                )

                obs_xyz = np.array([o.position_m for o in obs], dtype=float) / 1000.0
                fig = go.Figure()
                fig.add_trace(
                    go.Scatter3d(
                        x=obs_xyz[:, 0],
                        y=obs_xyz[:, 1],
                        z=obs_xyz[:, 2],
                        mode="markers",
                        name="Noisy Tracking Fixes",
                        marker={"size": 3, "color": "#38bdf8"},
                    )
                )
                fig.add_trace(
                    go.Scatter3d(
                        x=[guess_r0[0] / 1000.0],
                        y=[guess_r0[1] / 1000.0],
                        z=[guess_r0[2] / 1000.0],
                        mode="markers",
                        name="Initial Guess Epoch",
                        marker={"size": 7, "color": "#f43f5e", "symbol": "x"},
                    )
                )
                fig.add_trace(
                    go.Scatter3d(
                        x=[od_res.estimated_position_m[0] / 1000.0],
                        y=[od_res.estimated_position_m[1] / 1000.0],
                        z=[od_res.estimated_position_m[2] / 1000.0],
                        mode="markers",
                        name="Batch-LS Converged Epoch",
                        marker={"size": 7, "color": "#22c55e"},
                    )
                )
                fig.update_layout(
                    height=360,
                    margin={"l": 0, "r": 0, "t": 20, "b": 0},
                    paper_bgcolor="rgba(0,0,0,0)",
                    scene={
                        "xaxis_title": "X (km)",
                        "yaxis_title": "Y (km)",
                        "zaxis_title": "Z (km)",
                    },
                )
                st.plotly_chart(fig, use_container_width=True)

                summary_df = pd.DataFrame(
                    [
                        {
                            "Epoch UTC": od_res.estimated_epoch_utc,
                            "Est X (m)": round(od_res.estimated_position_m[0], 3),
                            "Est Y (m)": round(od_res.estimated_position_m[1], 3),
                            "Est Z (m)": round(od_res.estimated_position_m[2], 3),
                            "Est Vx (m/s)": round(od_res.estimated_velocity_m_s[0], 5),
                            "Est Vy (m/s)": round(od_res.estimated_velocity_m_s[1], 5),
                            "Est Vz (m/s)": round(od_res.estimated_velocity_m_s[2], 5),
                            "Post-Fit RMS (m)": round(od_res.post_fit_rms_m, 3),
                        }
                    ]
                )
                st.dataframe(summary_df, use_container_width=True, hide_index=True)
                st.download_button(
                    "Download OD Solution (JSON)",
                    data=json.dumps(od_res.__dict__, indent=2),
                    file_name="orbit_determination_solution.json",
                    mime="application/json",
                )
        else:
            st.info(
                "Select a tracking scenario on the left and click **Run Batch Least-Squares OD**."
            )


def _extract_mean_alt_and_raan(
    states: list[Any], step_hours: float
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute elapsed days, mean semi-major axis altitude (km), and total RAAN drift (deg)."""
    mean_alts: list[float] = []
    raans: list[float] = []
    for state in states:
        r = np.array(
            [state.position_m.x, state.position_m.y, state.position_m.z], dtype=float
        )
        vx, vy, vz = state.velocity_m_s.x, state.velocity_m_s.y, state.velocity_m_s.z
        v = np.array([vx, vy, vz], dtype=float)
        r_norm = float(np.linalg.norm(r))
        v_sq = float(np.dot(v, v))
        a_m = 1.0 / ((2.0 / r_norm) - (v_sq / MU_EARTH))
        mean_alts.append((a_m - RE_WGS84) / 1000.0)
        h = np.cross(r, v)
        raans.append(math.degrees(math.atan2(h[0], -h[1])))

    days = np.arange(len(states), dtype=float) * (step_hours / 24.0)
    raan_unwrapped = np.unwrap(np.radians(raans)) * (180.0 / math.pi)
    total_draan = (
        float(raan_unwrapped[-1] - raan_unwrapped[0])
        if len(raan_unwrapped) > 1
        else 0.0
    )
    return days, np.array(mean_alts, dtype=float), total_draan


def _propagate_dsst_with_reentry_bisection(
    sat: SatelliteInput, cfg: Any, step_s: float
) -> tuple[list[Any], float | None]:
    """Run 1-year DSST propagation; if atmospheric re-entry occurs, bisect survival day."""
    from org.orekit.errors import OrekitException

    try:
        ephem = num_mod.propagate_orekit_dsst(
            sat, duration_s=YEAR_SECONDS, step_s=step_s, config=cfg
        )
        return ephem.segments[0].states, None
    except (OrekitException, RuntimeError, ValueError) as exc:
        msg = str(exc).lower()
        if (
            "inside ellipsoid" not in msg
            and "reentry" not in msg
            and "altitude" not in msg
        ):
            raise

    lo_s = step_s
    hi_s = YEAR_SECONDS
    best_states: list[Any] = []
    for _ in range(7):
        mid_s = 0.5 * (lo_s + hi_s)
        try:
            ephem = num_mod.propagate_orekit_dsst(
                sat, duration_s=mid_s, step_s=step_s, config=cfg
            )
            best_states = ephem.segments[0].states
            lo_s = mid_s
        except (OrekitException, RuntimeError, ValueError):
            hi_s = mid_s

    reentry_day = lo_s / 86400.0
    return best_states, reentry_day


def _render_one_year_decay_tab_content() -> None:
    """Render 1-Year Orbital Decay & Lifetime Forecast workbench inside Tab 5."""
    st.subheader("1-Year Orbital Decay & Lifetime Forecast (Orekit DSST + NRLMSISE-00)")
    st.caption(
        "Propagate a 365.25-day trajectory using Draper Semianalytical Satellite Theory (DSST) "
        "across Solar Minimum, Moderate, and Solar Maximum space-weather conditions."
    )

    col_cfg, col_out = st.columns([1.05, 1.45], gap="large")

    with col_cfg:
        alt_km = float(
            st.slider(
                "Initial Mean Altitude (km)",
                min_value=280,
                max_value=800,
                value=500,
                step=10,
                key="yr1_alt",
            )
        )
        c1, c2 = st.columns(2)
        inc_deg = float(
            c1.number_input(
                "Inclination (deg)",
                min_value=0.0,
                max_value=180.0,
                value=97.4,
                step=0.1,
                key="yr1_inc",
            )
        )
        mass_kg = float(
            c2.number_input(
                "Spacecraft Mass (kg)",
                min_value=10.0,
                max_value=20000.0,
                value=1000.0,
                step=50.0,
                key="yr1_mass",
            )
        )
        c3, c4 = st.columns(2)
        area_m2 = float(
            c3.number_input(
                "Drag Area (m²)",
                min_value=0.1,
                max_value=100.0,
                value=4.0,
                step=0.5,
                key="yr1_area",
            )
        )
        cd_val = float(
            c4.number_input(
                "Drag Coeff Cd",
                min_value=1.0,
                max_value=4.0,
                value=2.2,
                step=0.1,
                key="yr1_cd",
            )
        )
        run_1yr = st.button(
            "Run 1-Year Space-Weather Forecast",
            type="primary",
            use_container_width=True,
        )

    with col_out:
        if run_1yr:
            with st.spinner(
                "Propagating 365.25 days via Orekit DSST Semianalytical Engine..."
            ):
                step_hours = 12.0
                step_s = step_hours * 3600.0
                a_m = RE_WGS84 + alt_km * 1000.0
                inc_rad = math.radians(inc_deg)
                v_c = math.sqrt(MU_EARTH / a_m)

                sat = SatelliteInput(
                    satellite_name=f"LEO-{int(alt_km)}KM-1YR",
                    epoch="2026-12-16T00:00:00Z",
                    coordinate_frame="GCRF",
                    position_m=Vector3D(x=a_m, y=0.0, z=0.0),
                    velocity_m_s=Vector3D(
                        x=0.0, y=v_c * math.cos(inc_rad), z=v_c * math.sin(inc_rad)
                    ),
                    source_format="manual",
                )

                ana_ephem = num_mod.propagate_orekit_analytical(
                    sat,
                    duration_s=YEAR_SECONDS,
                    step_s=step_s,
                    config=num_mod.OrekitPropagatorConfig(
                        gravity_degree=6, gravity_order=0
                    ),
                )
                days_ana, alts_ana, draan_ana = _extract_mean_alt_and_raan(
                    ana_ephem.segments[0].states, step_hours
                )

                scenarios = [
                    ("Solar Minimum (F10.7=75, Ap=5)", 75.0, 5.0, "#22c55e"),
                    ("Moderate Solar (F10.7=140, Ap=15)", 140.0, 15.0, "#38bdf8"),
                    ("Solar Maximum Storm (F10.7=220, Ap=35)", 220.0, 35.0, "#f43f5e"),
                ]

                fig = go.Figure()
                fig.add_trace(
                    go.Scatter(
                        x=days_ana,
                        y=alts_ana,
                        mode="lines",
                        name="Vacuum J2-J6 Baseline (No Drag)",
                        line={"color": "#94a3b8", "dash": "dot", "width": 2},
                    )
                )

                summary_rows: list[dict[str, Any]] = []
                kpi_texts: list[str] = []

                for label, f107, ap, color in scenarios:
                    cfg = num_mod.OrekitPropagatorConfig(
                        min_step_s=600.0,
                        max_step_s=43200.0,
                        position_tolerance_m=10.0,
                        mass_kg=mass_kg,
                        gravity_degree=6,
                        gravity_order=0,
                        enable_drag=True,
                        atmosphere_model="nrlmsise00",
                        space_weather_source="CUSTOM_FLUX",
                        solar_f107_daily=f107,
                        solar_f107_mean=f107,
                        geomagnetic_ap=ap,
                        drag_coeff_cd=cd_val,
                        drag_area_m2=area_m2,
                        enable_srp=True,
                        enable_sun_gravity=True,
                        enable_moon_gravity=True,
                        dsst_propagation_type="MEAN",
                        dsst_initial_state_type="OSCULATING",
                    )
                    states, reentry_day = _propagate_dsst_with_reentry_bisection(
                        sat, cfg, step_s
                    )
                    if states:
                        days_s, alts_s, draan_s = _extract_mean_alt_and_raan(
                            states, step_hours
                        )
                        fig.add_trace(
                            go.Scatter(
                                x=days_s,
                                y=alts_s,
                                mode="lines",
                                name=label,
                                line={"color": color, "width": 2.5},
                            )
                        )
                        final_alt = float(alts_s[-1])
                        decay_km = final_alt - alt_km
                    else:
                        final_alt = 120.0
                        decay_km = 120.0 - alt_km
                        draan_s = 0.0

                    if reentry_day is not None:
                        status = f"Re-entry (~Day {reentry_day:.0f})"
                        kpi_texts.append(f"Re-entry Day {reentry_day:.0f}")
                    else:
                        status = "Survives 365.25 Days"
                        kpi_texts.append(f"{decay_km:+.1f} km")

                    summary_rows.append(
                        {
                            "Space-Weather Scenario": label,
                            "Initial Alt (km)": round(alt_km, 2),
                            "End Alt (km)": round(final_alt, 2),
                            "1-Yr Decay (km)": round(decay_km, 2),
                            "RAAN Shift (deg)": round(draan_s, 2),
                            "1-Year Status": status,
                        }
                    )

                fig.add_hline(
                    y=120.0,
                    line_dash="dash",
                    line_color="#f59e0b",
                    annotation_text="Re-entry Interface (120 km)",
                )
                fig.update_layout(
                    height=370,
                    margin={"l": 10, "r": 10, "t": 25, "b": 10},
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(15,23,42,0.35)",
                    xaxis_title="Elapsed Time (Days)",
                    yaxis_title="Mean Orbital Altitude (km)",
                    legend={
                        "orientation": "h",
                        "yanchor": "bottom",
                        "y": 1.02,
                        "x": 0.0,
                    },
                )

                m1, m2, m3, m4 = st.columns(4)
                m1.metric(
                    "1-Yr RAAN Shift", f"{draan_ana:+.1f}°", delta="Sun-Sync = +360°"
                )
                m2.metric("Solar Min (F10.7=75)", kpi_texts[0])
                m3.metric("Moderate (F10.7=140)", kpi_texts[1])
                m4.metric("Solar Max (F10.7=220)", kpi_texts[2])

                st.plotly_chart(fig, use_container_width=True)
                df_summary = pd.DataFrame(summary_rows)
                st.dataframe(df_summary, use_container_width=True, hide_index=True)
                st.download_button(
                    "Download 1-Year Forecast (CSV)",
                    data=df_summary.to_csv(index=False),
                    file_name="orbital_decay_1year_forecast.csv",
                    mime="text/csv",
                )
        else:
            st.info(
                "Configure satellite altitude, mass, and drag area on the left, then click "
                "**Run 1-Year Space-Weather Forecast**."
            )


def render_one_year_decay_section() -> None:
    """Backward-compatible entry point (rendered inside Tab 5 of the unified suite)."""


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
            f"SECO -> GCRF r=[{r_vec[0] / 1e3:,.1f}, {r_vec[1] / 1e3:,.1f}, "
            f"{r_vec[2] / 1e3:,.1f}] km"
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
