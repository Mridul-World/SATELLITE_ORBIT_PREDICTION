"""Self-contained Satellite Operator Window for the 02 // Propagation Method dropdown."""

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

from src.input_handlers.models import SatelliteInput, Vector3D
from src.propagation import numerical_propagator as num_mod

OPERATOR_ENGINE_OPTION = "Satellite Operator (Multi-Format Window)"

MU_EARTH = 3.986004418e14
RE_WGS84 = 6378137.0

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
    "ISTRAC-BLR (Bengaluru — Peenya TTC)": {
        "id": "ISTRAC-BLR",
        "lat": 13.034,
        "lon": 77.515,
        "alt_m": 915.0,
        "min_el": 5.0,
    },
    "SDSC-SHAR (Sriharikota — LEOP Range)": {
        "id": "SDSC-SHAR",
        "lat": 13.720,
        "lon": 80.230,
        "alt_m": 20.0,
        "min_el": 5.0,
    },
    "IDSN-BYALALU (Byalalu — Deep Space / NavIC)": {
        "id": "IDSN-BYALALU",
        "lat": 12.902,
        "lon": 77.369,
        "alt_m": 820.0,
        "min_el": 5.0,
    },
    "ISTRAC-LCK (Lucknow — Northern TTC)": {
        "id": "ISTRAC-LCK",
        "lat": 26.912,
        "lon": 80.956,
        "alt_m": 120.0,
        "min_el": 5.0,
    },
    "ISTRAC-PBL (Port Blair — Bay of Bengal)": {
        "id": "ISTRAC-PBL",
        "lat": 11.637,
        "lon": 92.712,
        "alt_m": 30.0,
        "min_el": 5.0,
    },
    "ISTRAC-TVM (Thiruvananthapuram — VSSC)": {
        "id": "ISTRAC-TVM",
        "lat": 8.524,
        "lon": 76.936,
        "alt_m": 30.0,
        "min_el": 5.0,
    },
    "MCF-HASSAN (Hassan — GEO Master Control)": {
        "id": "MCF-HASSAN",
        "lat": 13.070,
        "lon": 76.098,
        "alt_m": 980.0,
        "min_el": 5.0,
    },
    "MCF-BHOPAL (Bhopal — Secondary GEO)": {
        "id": "MCF-BHOPAL",
        "lat": 23.242,
        "lon": 77.318,
        "alt_m": 520.0,
        "min_el": 5.0,
    },
    "ISTRAC-MAU (Mauritius — Indian Ocean)": {
        "id": "ISTRAC-MAU",
        "lat": -20.160,
        "lon": 57.490,
        "alt_m": 60.0,
        "min_el": 5.0,
    },
    "CHENNAI-GS1 (Chennai / Thaiyur)": {
        "id": "CHENNAI-GS1",
        "lat": 13.082,
        "lon": 80.270,
        "alt_m": 50.0,
        "min_el": 10.0,
    },
}


def _fetch_url_text(url: str, timeout_s: float = 10.0) -> str:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "OrbitDynamicsConsole/2.0 (Astrodynamics Research)"},
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _fetch_live_noaa_space_weather() -> dict[str, Any]:
    f107_val = 100.0
    kp_val = 2.0
    ap_val = 7.0
    status = "Cached Nominal"
    try:
        flux_raw = _fetch_url_text(
            "https://services.swpc.noaa.gov/json/f107_cm_flux.json", 6.0
        )
        flux_list = json.loads(flux_raw)
        if isinstance(flux_list, list) and flux_list:
            f107_val = float(flux_list[-1].get("flux", 100.0))
        kp_raw = _fetch_url_text(
            "https://services.swpc.noaa.gov/products/noaa-planetary-k-index.json", 6.0
        )
        kp_rows = json.loads(kp_raw)
        if isinstance(kp_rows, list) and len(kp_rows) > 1:
            kp_val = float(kp_rows[-1][1])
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
    }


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


def _tle_checksum(line: str) -> int:
    total = 0
    for ch in line[:68]:
        if ch.isdigit():
            total += int(ch)
        elif ch == "-":
            total += 1
    return total % 10


def _parse_tle(tle_text: str) -> dict[str, Any]:
    lines = [ln.strip() for ln in tle_text.strip().splitlines() if ln.strip()]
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
    c1, c2 = _tle_checksum(l1), _tle_checksum(l2)
    ok = (
        len(l1) >= 69
        and l1[68].isdigit()
        and int(l1[68]) == c1
        and len(l2) >= 69
        and l2[68].isdigit()
        and int(l2[68]) == c2
    )
    ep_yr_2d = int(l1[18:20].strip())
    ep_yr = 2000 + ep_yr_2d if ep_yr_2d < 57 else 1900 + ep_yr_2d
    ep_doy = float(l1[20:32].strip())
    dt_ep = datetime(ep_yr, 1, 1, tzinfo=timezone.utc) + timedelta(days=ep_doy - 1.0)
    return {
        "OBJECT_NAME": name,
        "NORAD_CAT_ID": int(l1[2:7].strip()),
        "EPOCH": dt_ep.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z",
        "MEAN_MOTION": float(l2[52:63].strip()),
        "ECCENTRICITY": float("0." + l2[26:33].strip()),
        "INCLINATION": float(l2[8:16].strip()),
        "RA_OF_ASC_NODE": float(l2[17:25].strip()),
        "ARG_OF_PERICENTER": float(l2[34:42].strip()),
        "MEAN_ANOMALY": float(l2[43:51].strip()),
        "checksum_valid": ok,
        "line1": f"{l1[:68]:<68}{c1}",
        "line2": f"{l2[:68]:<68}{c2}",
    }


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


def _parse_cartesian_text(
    raw_text: str,
) -> tuple[str, str, str, np.ndarray, np.ndarray]:
    text = raw_text.strip()
    if text.startswith("{"):
        obj = json.loads(text)
        ep = str(obj.get("epoch", obj.get("epoch_utc", "2026-12-16T06:00:00Z")))
        fr = str(obj.get("coordinate_frame", "GCRF")).upper()
        pos, vel = obj["position_m"], obj["velocity_m_s"]
        r_v = np.array([float(pos["x"]), float(pos["y"]), float(pos["z"])], dtype=float)
        v_v = np.array([float(vel["x"]), float(vel["y"]), float(vel["z"])], dtype=float)
        return (
            str(obj.get("satellite_name", "JSON-STATE-SAT")),
            ep if ep.endswith("Z") else f"{ep}Z",
            fr if fr in {"GCRF", "ITRF", "TEME"} else "GCRF",
            r_v,
            v_v,
        )
    rows = [r.strip().split(",") for r in text.splitlines() if r.strip()]
    data = [
        r for r in rows if len(r) >= 7 and not r[0].lower().startswith(("epoch", "sat"))
    ]
    if not data:
        raise ValueError("Provide CSV row: epoch_utc,x_m,y_m,z_m,vx_m_s,vy_m_s,vz_m_s")
    row0 = data[0]
    if len(row0) >= 9 and not row0[0][0].isdigit():
        s_name, ep, fr = row0[0].strip(), row0[1].strip(), row0[2].strip().upper()
        r_v = np.array([float(row0[i]) for i in (3, 4, 5)], dtype=float)
        v_v = np.array([float(row0[i]) for i in (6, 7, 8)], dtype=float)
    else:
        s_name, ep, fr = "CSV-STATE-SAT", row0[0].strip(), "GCRF"
        r_v = np.array([float(row0[i]) for i in (1, 2, 3)], dtype=float)
        v_v = np.array([float(row0[i]) for i in (4, 5, 6)], dtype=float)
    return (
        s_name,
        ep if ep.endswith("Z") else f"{ep}Z",
        fr if fr in {"GCRF", "ITRF", "TEME"} else "GCRF",
        r_v,
        v_v,
    )


def _exports_from_state(
    sat_name: str, epoch_iso: str, frame: str, r_vec: np.ndarray, v_vec: np.ndarray
) -> dict[str, str]:
    ep = epoch_iso if epoch_iso.endswith("Z") else f"{epoch_iso}Z"
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    oem = (
        "CCSDS_OEM_VERS = 2.0\n"
        f"CREATION_DATE = {now_iso}\n"
        "ORIGINATOR = SATELLITE-OPERATOR-CONSOLE\n"
        "META_START\n"
        f"OBJECT_NAME = {sat_name}\n"
        "CENTER_NAME = EARTH\n"
        f"REF_FRAME = {frame}\n"
        "TIME_SYSTEM = UTC\n"
        f"START_TIME = {ep}\n"
        f"STOP_TIME = {ep}\n"
        "META_STOP\n\n"
        f"{ep.replace('Z', '')} "
        f"{r_vec[0] / 1000.0:.6f} {r_vec[1] / 1000.0:.6f} {r_vec[2] / 1000.0:.6f} "
        f"{v_vec[0] / 1000.0:.6f} {v_vec[1] / 1000.0:.6f} {v_vec[2] / 1000.0:.6f}"
    )
    js = json.dumps(
        {
            "satellite_name": sat_name,
            "epoch_utc": ep,
            "coordinate_frame": frame,
            "position_m": {
                "x": round(float(r_vec[0]), 3),
                "y": round(float(r_vec[1]), 3),
                "z": round(float(r_vec[2]), 3),
            },
            "velocity_m_s": {
                "x": round(float(v_vec[0]), 5),
                "y": round(float(v_vec[1]), 5),
                "z": round(float(v_vec[2]), 5),
            },
        },
        indent=2,
    )
    csv_txt = (
        "satellite_name,epoch_utc,frame,x_m,y_m,z_m,vx_m_s,vy_m_s,vz_m_s\n"
        f"{sat_name},{ep},{frame},"
        f"{r_vec[0]:.3f},{r_vec[1]:.3f},{r_vec[2]:.3f},"
        f"{v_vec[0]:.5f},{v_vec[1]:.5f},{v_vec[2]:.5f}"
    )
    return {"json": js, "oem": oem, "csv": csv_txt}


def _classify_region(lat_deg: float, lon_deg: float) -> str:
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


def _compute_ground_track_df(
    states: list[Any],
    sat_name: str,
    gs_id: str,
    gs_lat_deg: float,
    gs_lon_deg: float,
    gs_alt_m: float,
) -> pd.DataFrame:
    t0 = datetime.fromisoformat(states[0].epoch.replace("Z", "+00:00"))
    a = RE_WGS84
    f_val = 1.0 / 298.257223563
    b = a * (1.0 - f_val)
    e2 = 1.0 - (b * b) / (a * a)
    ep2 = (a * a - b * b) / (b * b)
    gs_lat, gs_lon = math.radians(gs_lat_deg), math.radians(gs_lon_deg)
    n_gs = a / math.sqrt(1.0 - e2 * (math.sin(gs_lat) ** 2))
    gs_x = (n_gs + gs_alt_m) * math.cos(gs_lat) * math.cos(gs_lon)
    gs_y = (n_gs + gs_alt_m) * math.cos(gs_lat) * math.sin(gs_lon)
    gs_z = (n_gs * (1.0 - e2) + gs_alt_m) * math.sin(gs_lat)
    up_x = math.cos(gs_lat) * math.cos(gs_lon)
    up_y = math.cos(gs_lat) * math.sin(gs_lon)
    up_z = math.sin(gs_lat)

    rows: list[dict[str, Any]] = []
    for idx, state in enumerate(states):
        ep_str = state.epoch
        dt = datetime.fromisoformat(ep_str.replace("Z", "+00:00")).astimezone(
            timezone.utc
        )
        elapsed_hr = (dt - t0).total_seconds() / 3600.0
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
        px = float(state.position_m.x)
        py = float(state.position_m.y)
        pz = float(state.position_m.z)
        vx = float(state.velocity_m_s.x)
        vy = float(state.velocity_m_s.y)
        vz = float(state.velocity_m_s.z)
        cos_e, sin_e = math.cos(era), math.sin(era)
        xe = cos_e * px + sin_e * py
        ye = -sin_e * px + cos_e * py
        ze = pz
        p_xy = math.hypot(xe, ye)
        lon_deg = math.degrees(math.atan2(ye, xe))
        theta = math.atan2(ze * a, p_xy * b)
        lat_rad = math.atan2(
            ze + ep2 * b * (math.sin(theta) ** 3),
            p_xy - e2 * a * (math.cos(theta) ** 3),
        )
        lat_deg = math.degrees(lat_rad)
        n_val = a / math.sqrt(1.0 - e2 * (math.sin(lat_rad) ** 2))
        alt_m = (
            (p_xy / math.cos(lat_rad)) - n_val
            if abs(math.cos(lat_rad)) > 1e-10
            else abs(ze) - b
        )
        dx, dy_e, dz = xe - gs_x, ye - gs_y, ze - gs_z
        rng_m = math.sqrt(dx * dx + dy_e * dy_e + dz * dz)
        sin_el = (dx * up_x + dy_e * up_y + dz * up_z) / max(rng_m, 1.0)
        el_deg = math.degrees(math.asin(max(-1.0, min(1.0, sin_el))))
        rows.append(
            {
                "Step": idx,
                "Satellite": sat_name,
                "Epoch (UTC)": ep_str,
                "Elapsed (hr)": round(elapsed_hr, 4),
                "Latitude (deg)": round(lat_deg, 5),
                "Longitude (deg)": round(lon_deg, 5),
                "Altitude (km)": round(alt_m / 1000.0, 3),
                "Destination / Overflight Region": _classify_region(lat_deg, lon_deg),
                "Speed (km/s)": round(
                    math.sqrt(vx * vx + vy * vy + vz * vz) / 1000.0, 4
                ),
                f"{gs_id} Slant Range (km)": round(rng_m / 1000.0, 1),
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


def _extract_passes(df_gt: pd.DataFrame, gs_id: str, min_el: float) -> pd.DataFrame:
    el_col = f"{gs_id} Elevation (deg)"
    rng_col = f"{gs_id} Slant Range (km)"
    if el_col not in df_gt.columns or df_gt.empty:
        return pd.DataFrame()
    elevs, rngs = df_gt[el_col].to_numpy(), df_gt[rng_col].to_numpy()
    epochs, hrs = df_gt["Epoch (UTC)"].tolist(), df_gt["Elapsed (hr)"].to_numpy()
    passes: list[dict[str, Any]] = []
    in_pass, start_idx = False, 0
    for i, el in enumerate(elevs):
        if el >= min_el and not in_pass:
            in_pass, start_idx = True, i
        elif (el < min_el or i == len(elevs) - 1) and in_pass:
            end_idx = i - 1 if el < min_el else i
            seg_el, seg_rng = (
                elevs[start_idx : end_idx + 1],
                rngs[start_idx : end_idx + 1],
            )
            pk = start_idx + int(np.argmax(seg_el))
            passes.append(
                {
                    "Pass #": len(passes) + 1,
                    "Station": gs_id,
                    "AOS (UTC)": epochs[start_idx],
                    "Max El Time (UTC)": epochs[pk],
                    "LOS (UTC)": epochs[end_idx],
                    "Duration (min)": round(
                        max(0.0, (hrs[end_idx] - hrs[start_idx]) * 60.0), 2
                    ),
                    "Max Elev (deg)": round(float(np.max(seg_el)), 2),
                    "Min Range (km)": round(float(np.min(seg_rng)), 1),
                }
            )
            in_pass = False
    return pd.DataFrame(passes)


def _build_3d_orbit_fig(df: pd.DataFrame) -> go.Figure:
    re_km = RE_WGS84 / 1000.0
    u, v = np.linspace(0, 2 * np.pi, 32), np.linspace(0, np.pi, 20)
    ex = re_km * np.outer(np.cos(u), np.sin(v))
    ey = re_km * np.outer(np.sin(u), np.sin(v))
    ez = re_km * np.outer(np.ones_like(u), np.cos(v))
    xa = df["X_GCRF (km)"].to_numpy()
    ya = df["Y_GCRF (km)"].to_numpy()
    za = df["Z_GCRF (km)"].to_numpy()
    ext = max(float(np.max(np.abs(np.concatenate([xa, ya, za])))) * 1.12, re_km * 1.35)
    stride = max(1, len(df) // 80)
    idxs = list(range(0, len(df), stride))
    if idxs[-1] != len(df) - 1:
        idxs.append(len(df) - 1)
    trail = max(12, len(df) // 12)
    fig = go.Figure(
        data=[
            go.Surface(
                x=ex,
                y=ey,
                z=ez,
                colorscale=[[0.0, "#0c4a6e"], [0.5, "#0284c7"], [1.0, "#38bdf8"]],
                showscale=False,
                opacity=0.88,
                hoverinfo="skip",
                name="Earth",
            ),
            go.Scatter3d(
                x=xa,
                y=ya,
                z=za,
                mode="lines",
                name="Full Orbit",
                line={"color": "rgba(56,189,248,0.28)", "width": 2},
            ),
            go.Scatter3d(
                x=xa[: min(trail, len(xa))],
                y=ya[: min(trail, len(ya))],
                z=za[: min(trail, len(za))],
                mode="lines",
                name="Active Trail",
                line={"color": "#22d3ee", "width": 5},
            ),
            go.Scatter3d(
                x=[xa[0]],
                y=[ya[0]],
                z=[za[0]],
                mode="markers+text",
                name="Satellite",
                text=[str(df["Satellite"].iloc[0])],
                textposition="top center",
                marker={
                    "size": 7,
                    "color": "#f43f5e",
                    "line": {"color": "#ffffff", "width": 1.5},
                },
            ),
        ]
    )
    fig.frames = [
        go.Frame(
            name=str(k),
            data=[
                go.Scatter3d(
                    x=xa[max(0, k - trail) : k + 1],
                    y=ya[max(0, k - trail) : k + 1],
                    z=za[max(0, k - trail) : k + 1],
                ),
                go.Scatter3d(
                    x=[xa[k]],
                    y=[ya[k]],
                    z=[za[k]],
                    text=[str(df["Destination / Overflight Region"].iloc[k])],
                ),
            ],
            traces=[2, 3],
        )
        for k in idxs
    ]
    fig.update_layout(
        height=490,
        margin={"l": 0, "r": 0, "t": 30, "b": 0},
        paper_bgcolor="rgba(0,0,0,0)",
        scene={
            "xaxis": {"title": "X (km)", "range": [-ext, ext]},
            "yaxis": {"title": "Y (km)", "range": [-ext, ext]},
            "zaxis": {"title": "Z (km)", "range": [-ext, ext]},
            "aspectmode": "cube",
        },
        updatemenus=[
            {
                "type": "buttons",
                "showactive": False,
                "x": 0.02,
                "y": 0.05,
                "buttons": [
                    {
                        "label": "▶ Play",
                        "method": "animate",
                        "args": [None, {"frame": {"duration": 55, "redraw": True}}],
                    },
                    {
                        "label": "⏸ Pause",
                        "method": "animate",
                        "args": [[None], {"frame": {"duration": 0, "redraw": False}}],
                    },
                ],
            }
        ],
    )
    return fig


def _build_2d_track_fig(
    df: pd.DataFrame, gs_lat: float, gs_lon: float, gs_id: str
) -> go.Figure:
    lats, lons = df["Latitude (deg)"].to_numpy(), df["Longitude (deg)"].to_numpy()
    lon_p: list[float | None] = []
    lat_p: list[float | None] = []
    for i in range(len(df)):
        if i > 0 and abs(lons[i] - lons[i - 1]) > 180.0:
            lon_p.append(None)
            lat_p.append(None)
        lon_p.append(float(lons[i]))
        lat_p.append(float(lats[i]))
    fig = go.Figure(
        data=[
            go.Scattergeo(
                lon=lon_p,
                lat=lat_p,
                mode="lines",
                name="Ground Track",
                line={"color": "#38bdf8", "width": 2},
            ),
            go.Scattergeo(
                lon=[gs_lon],
                lat=[gs_lat],
                mode="markers+text",
                name=gs_id,
                text=[gs_id],
                textposition="bottom right",
                marker={"size": 10, "color": "#22c55e", "symbol": "triangle-up"},
            ),
            go.Scattergeo(
                lon=[float(lons[-1])],
                lat=[float(lats[-1])],
                mode="markers+text",
                name="Final Sub-Satellite Point",
                text=[str(df["Destination / Overflight Region"].iloc[-1])],
                textposition="top center",
                marker={"size": 10, "color": "#f43f5e"},
            ),
        ]
    )
    fig.update_geos(
        projection_type="natural earth",
        showland=True,
        landcolor="rgb(30,41,59)",
        showocean=True,
        oceancolor="rgb(15,23,42)",
        showcoastlines=True,
        coastlinecolor="rgb(100,116,139)",
    )
    fig.update_layout(
        height=390,
        margin={"l": 0, "r": 0, "t": 20, "b": 0},
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def render_satellite_operator_window() -> None:
    """Render the complete Satellite Operator Window inside the main dashboard view."""
    st.sidebar.info(
        "Satellite Operator Window is active in the main panel. "
        "Select your operator input format, bus constants, and solver there."
    )
    st.title("Satellite Operator Window — Multi-Format Propagation Console")
    st.caption(
        "Ingest satellite orbital state data in all 7 standard flight-dynamics formats, "
        "inspect the converted 6-DOF GCRF state vector, propagate via Orekit Numerical / DSST / "
        "Analytical, compute ISRO ground-station AOS/LOS passes, view 3D/2D orbits, and export CSV."
    )

    op_format = st.selectbox(
        "Operator Input Format",
        [
            "1. Classical Keplerian Elements (a, e, i, Ω, ω, ν / M)",
            "2. Cartesian State Vector (X, Y, Z, VX, VY, VZ — Form or CSV/JSON)",
            "3. CCSDS OMM (JSON / XML + Live CelesTrak NORAD Fetch)",
            "4. Two-Line Element Set (TLE — 2/3-Line with Checksum Auto-Fix)",
            "5. CCSDS OEM (Orbit Ephemeris Message)",
            "6. Equinoctial Elements (a, h, k, p, q, L — GEO / MEO)",
            "7. Geodetic Launch Injection (SECO — Lat, Lon, Alt, Speed, Azimuth, γ)",
        ],
        key="sow_format",
    )

    col_in, col_out = st.columns([1.15, 1.35], gap="large")
    sat_name = "SAT-OPS-01"
    epoch_iso = "2026-12-16T06:00:00Z"
    coord_frame = "GCRF"
    r_gcrf = np.array([6878137.0, 0.0, 0.0], dtype=float)
    v_gcrf = np.array([0.0, -980.470, 7549.204], dtype=float)
    parse_error: str | None = None

    with col_in:
        if op_format.startswith("1. Classical Keplerian"):
            c1, c2 = st.columns(2)
            sat_name = c1.text_input(
                "Satellite Name", value="CARTOSAT-3-OPS", key="sow_k_name"
            )
            epoch_iso = c2.text_input(
                "Epoch (UTC)", value="2026-12-16T06:00:00Z", key="sow_k_ep"
            )
            k1, k2 = st.columns(2)
            a_km = float(
                k1.number_input(
                    "Semi-Major Axis a (km)", 6450.0, 200000.0, 6887.137, 10.0, "%.3f"
                )
            )
            ecc = float(
                k2.number_input("Eccentricity e", 0.0, 0.98, 0.00112, 0.0005, "%.6f")
            )
            k3, k4 = st.columns(2)
            inc_d = float(
                k3.number_input("Inclination i (°)", 0.0, 180.0, 97.5012, 0.1, "%.4f")
            )
            raan_d = float(
                k4.number_input("RAAN Ω (°)", 0.0, 360.0, 58.2400, 0.5, "%.4f")
            )
            k5, k6 = st.columns(2)
            argp_d = float(
                k5.number_input("Arg Perigee ω (°)", 0.0, 360.0, 112.4000, 0.5, "%.4f")
            )
            atype = k6.selectbox(
                "Anomaly Type", ["True ν (°)", "Mean M (°)"], key="sow_k_at"
            )
            aval = float(
                st.number_input(atype, 0.0, 360.0, 0.0, 1.0, "%.4f", key="sow_k_av")
            )
            nu_d = (
                _mean_to_true_anomaly_deg(aval, ecc)
                if atype.startswith("Mean")
                else aval
            )
            r_gcrf, v_gcrf = _keplerian_to_gcrf(a_km, ecc, inc_d, raan_d, argp_d, nu_d)

        elif op_format.startswith("2. Cartesian"):
            sub = st.radio(
                "Entry Mode",
                ["6-Box Form (m, m/s)", "Paste CSV / JSON"],
                horizontal=True,
                key="sow_c_sub",
            )
            if sub.startswith("6-Box"):
                c1, c2, c3 = st.columns([1.1, 1.1, 0.8])
                sat_name = c1.text_input(
                    "Satellite Name", value="SAT-GCRF-01", key="sow_c_name"
                )
                epoch_iso = c2.text_input(
                    "Epoch (UTC)", value="2026-12-16T06:00:00Z", key="sow_c_ep"
                )
                coord_frame = c3.selectbox(
                    "Frame", ["GCRF", "ITRF", "TEME"], key="sow_c_fr"
                )
                p1, p2, p3 = st.columns(3)
                rx = float(
                    p1.number_input("X (m)", value=6878137.0, step=100.0, format="%.2f")
                )
                ry = float(
                    p2.number_input("Y (m)", value=0.0, step=100.0, format="%.2f")
                )
                rz = float(
                    p3.number_input("Z (m)", value=0.0, step=100.0, format="%.2f")
                )
                v1, v2, v3 = st.columns(3)
                vx = float(
                    v1.number_input("VX (m/s)", value=0.0, step=1.0, format="%.3f")
                )
                vy = float(
                    v2.number_input("VY (m/s)", value=-980.470, step=1.0, format="%.3f")
                )
                vz = float(
                    v3.number_input("VZ (m/s)", value=7549.204, step=1.0, format="%.3f")
                )
                r_gcrf = np.array([rx, ry, rz], dtype=float)
                v_gcrf = np.array([vx, vy, vz], dtype=float)
            else:
                sample_csv = (
                    "satellite_name,epoch_utc,frame,x_m,y_m,z_m,vx_m_s,vy_m_s,vz_m_s\n"
                    "SAT-SSO-500,2026-12-16T06:00:00Z,GCRF,"
                    "6878137.00,0.00,0.00,0.000,-980.470,7549.204"
                )
                raw_c = st.text_area("Paste CSV or JSON", value=sample_csv, height=130)
                try:
                    sat_name, epoch_iso, coord_frame, r_gcrf, v_gcrf = (
                        _parse_cartesian_text(raw_c)
                    )
                except (ValueError, KeyError, json.JSONDecodeError) as exc:
                    parse_error = str(exc)
                    st.error(f"Cartesian Parse Error: {exc}")

        elif op_format.startswith("3. CCSDS OMM"):
            omode = st.radio(
                "OMM Source",
                ["Live CelesTrak Fetch", "Paste JSON / XML"],
                horizontal=True,
                key="sow_o_mode",
            )
            if omode.startswith("Live"):
                f1, f2, f3 = st.columns([1.4, 0.9, 0.9])
                csel = f1.selectbox("Satellite", list(LIVE_SATELLITE_CATALOG.keys()))
                nid = LIVE_SATELLITE_CATALOG[csel]
                if nid == 0:
                    nid = int(f2.number_input("NORAD ID", 1, 999999999, 44804, 1))
                else:
                    f2.text_input("NORAD ID", value=str(nid), disabled=True)
                wf = f3.selectbox("Format", ["JSON", "XML"], key="sow_o_wf")
                if st.button("🌐 Fetch Live OMM", width="stretch", key="sow_o_fetch"):
                    with st.spinner(f"Fetching live OMM {wf} for NORAD {nid}..."):
                        try:
                            url = (
                                "https://celestrak.org/NORAD/elements/gp.php"
                                f"?CATNR={nid}&FORMAT={wf}"
                            )
                            raw = _fetch_url_text(url, 10.0)
                            if "No GP data found" in raw:
                                raise ValueError(
                                    f"No GP data returned for NORAD {nid}."
                                )
                            omm_d = _parse_omm_dict(raw, wf == "XML")
                            st.session_state["sow_live_omm"] = (omm_d, raw, wf)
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
                saved = st.session_state.get("sow_live_omm")
                if saved is not None:
                    omm_d, raw_str, wf_s = saved
                    sat_name = str(omm_d.get("OBJECT_NAME", "LIVE-SAT"))
                    ep_r = str(omm_d["EPOCH"]).strip()
                    epoch_iso = ep_r if ep_r.endswith("Z") else f"{ep_r}Z"
                    r_gcrf, v_gcrf, _ = _mean_elements_to_gcrf(
                        float(omm_d["MEAN_MOTION"]),
                        float(omm_d["ECCENTRICITY"]),
                        float(omm_d["INCLINATION"]),
                        float(omm_d["RA_OF_ASC_NODE"]),
                        float(omm_d["ARG_OF_PERICENTER"]),
                        float(omm_d["MEAN_ANOMALY"]),
                    )
                    st.code(raw_str, language="xml" if wf_s == "XML" else "json")
                else:
                    st.info(
                        "Click **🌐 Fetch Live OMM** to load live catalog orbital elements."
                    )
            else:
                pf = st.selectbox("OMM Format", ["JSON", "XML"], key="sow_o_pf")
                sample_o = (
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
                raw_o = st.text_area("Paste CCSDS OMM", value=sample_o, height=175)
                try:
                    omm_d = _parse_omm_dict(raw_o, pf == "XML")
                    sat_name = str(omm_d.get("OBJECT_NAME", "OMM-SAT"))
                    ep_r = str(omm_d["EPOCH"]).strip()
                    epoch_iso = ep_r if ep_r.endswith("Z") else f"{ep_r}Z"
                    r_gcrf, v_gcrf, _ = _mean_elements_to_gcrf(
                        float(omm_d["MEAN_MOTION"]),
                        float(omm_d["ECCENTRICITY"]),
                        float(omm_d["INCLINATION"]),
                        float(omm_d["RA_OF_ASC_NODE"]),
                        float(omm_d["ARG_OF_PERICENTER"]),
                        float(omm_d["MEAN_ANOMALY"]),
                    )
                except (
                    ValueError,
                    KeyError,
                    json.JSONDecodeError,
                    ET.ParseError,
                ) as exc:
                    parse_error = str(exc)
                    st.error(f"OMM Parse Error: {exc}")

        elif op_format.startswith("4. Two-Line"):
            sample_tle = (
                "CARTOSAT-3\n"
                "1 44804U 19081A   26350.25000000  .00001234  00000-0  65432-4 0  9996\n"
                "2 44804  97.4000  58.2400 0001200 112.4000 247.7200 15.21936487384128"
            )
            raw_tle = st.text_area(
                "Paste 2/3-Line NORAD TLE", value=sample_tle, height=120
            )
            try:
                ti = _parse_tle(raw_tle)
                sat_name, epoch_iso = str(ti["OBJECT_NAME"]), str(ti["EPOCH"])
                r_gcrf, v_gcrf, _ = _mean_elements_to_gcrf(
                    float(ti["MEAN_MOTION"]),
                    float(ti["ECCENTRICITY"]),
                    float(ti["INCLINATION"]),
                    float(ti["RA_OF_ASC_NODE"]),
                    float(ti["ARG_OF_PERICENTER"]),
                    float(ti["MEAN_ANOMALY"]),
                )
                msg = (
                    "Checksums VALID"
                    if ti["checksum_valid"]
                    else "Checksums Auto-Repaired"
                )
                st.caption(f"NORAD {ti['NORAD_CAT_ID']} | Epoch {epoch_iso} | {msg}")
            except ValueError as exc:
                parse_error = str(exc)
                st.error(f"TLE Parse Error: {exc}")

        elif op_format.startswith("5. CCSDS OEM"):
            sample_oem = (
                "CCSDS_OEM_VERS = 2.0\n"
                "ORIGINATOR = ISTRAC-FLIGHT-DYNAMICS\n"
                "META_START\n"
                "OBJECT_NAME = EOS-06-OPS\n"
                "CENTER_NAME = EARTH\n"
                "REF_FRAME = GCRF\n"
                "TIME_SYSTEM = UTC\n"
                "META_STOP\n\n"
                "2026-12-16T06:00:00.000 7120.137000 0.000000 0.000000 "
                "0.000000 -1.078420 7.404150"
            )
            raw_oem = st.text_area("Paste CCSDS OEM", value=sample_oem, height=195)
            try:
                sat_name, epoch_iso, coord_frame, r_gcrf, v_gcrf = _parse_oem(raw_oem)
            except ValueError as exc:
                parse_error = str(exc)
                st.error(f"OEM Parse Error: {exc}")

        elif op_format.startswith("6. Equinoctial"):
            c1, c2 = st.columns(2)
            sat_name = c1.text_input(
                "Satellite Name", value="NAVIC-GEO-01", key="sow_e_name"
            )
            epoch_iso = c2.text_input(
                "Epoch (UTC)", value="2026-12-16T06:00:00Z", key="sow_e_ep"
            )
            e1, e2 = st.columns(2)
            a_km = float(
                e1.number_input("a (km)", 6450.0, 200000.0, 42164.140, 10.0, "%.3f")
            )
            lon_l = float(
                e2.number_input("True Lon L (°)", 0.0, 360.0, 82.500, 0.5, "%.4f")
            )
            e3, e4 = st.columns(2)
            h_eq = float(
                e3.number_input("h = e·sin(ω+Ω)", -0.9, 0.9, 0.0001, 0.0001, "%.6f")
            )
            k_eq = float(
                e4.number_input("k = e·cos(ω+Ω)", -0.9, 0.9, 0.0001, 0.0001, "%.6f")
            )
            e5, e6 = st.columns(2)
            p_eq = float(
                e5.number_input(
                    "p = tan(i/2)·sin(Ω)", -5.0, 5.0, 0.0004, 0.0001, "%.6f"
                )
            )
            q_eq = float(
                e6.number_input(
                    "q = tan(i/2)·cos(Ω)", -5.0, 5.0, 0.0004, 0.0001, "%.6f"
                )
            )
            r_gcrf, v_gcrf = _equinoctial_to_gcrf(a_km, h_eq, k_eq, p_eq, q_eq, lon_l)

        else:
            c1, c2 = st.columns(2)
            sat_name = c1.text_input(
                "Vehicle / Stage", value="LV-SECO-500", key="sow_g_name"
            )
            epoch_iso = c2.text_input(
                "SECO UTC", value="2026-12-16T06:00:00Z", key="sow_g_ep"
            )
            g1, g2 = st.columns(2)
            lat_d = float(
                g1.number_input("Burnout Lat (°)", -90.0, 90.0, 13.720, 0.1, "%.4f")
            )
            lon_d = float(
                g2.number_input("Burnout Lon (°)", -180.0, 180.0, 80.230, 0.1, "%.4f")
            )
            g3, g4 = st.columns(2)
            alt_km = float(
                g3.number_input("Alt (km)", 100.0, 100000.0, 500.0, 10.0, "%.2f")
            )
            spd_ms = float(
                g4.number_input("Speed (m/s)", 1000.0, 15000.0, 7612.61, 10.0, "%.2f")
            )
            g5, g6 = st.columns(2)
            az_d = float(
                g5.number_input("Launch Az (°)", 0.0, 360.0, 140.0, 1.0, "%.2f")
            )
            fpa_d = float(
                g6.number_input("Flight-Path γ (°)", -45.0, 45.0, 0.0, 0.1, "%.2f")
            )
            r_gcrf, v_gcrf = _geodetic_seco_to_gcrf(
                lat_d, lon_d, alt_km, spd_ms, az_d, fpa_d, epoch_iso
            )

        st.markdown("**Spacecraft Bus Constants**")
        b1, b2, b3, b4 = st.columns(4)
        mass_kg = float(
            b1.number_input("Mass (kg)", 1.0, 50000.0, 1200.0, 50.0, key="sow_m")
        )
        drag_a = float(b2.number_input("Drag m²", 0.01, 200.0, 6.0, 0.5, key="sow_da"))
        drag_cd = float(b3.number_input("Cd", 0.5, 4.0, 2.2, 0.1, key="sow_cd"))
        srp_a = float(b4.number_input("SRP m²", 0.01, 200.0, 10.0, 0.5, key="sow_sa"))

    with col_out:
        r_norm = float(np.linalg.norm(r_gcrf))
        v_norm = float(np.linalg.norm(v_gcrf))
        inv_a = (2.0 / max(r_norm, 1.0)) - (v_norm * v_norm / MU_EARTH)
        a_km_c = (1.0 / inv_a) / 1000.0 if inv_a > 0 else 0.0
        h_v = np.cross(r_gcrf, v_gcrf)
        e_v = (np.cross(v_gcrf, h_v) / MU_EARTH) - (r_gcrf / max(r_norm, 1.0))
        ecc_c = float(np.linalg.norm(e_v))
        inc_c = math.degrees(
            math.acos(max(-1.0, min(1.0, h_v[2] / max(np.linalg.norm(h_v), 1.0))))
        )
        hp_km = a_km_c * (1.0 - ecc_c) - RE_WGS84 / 1000.0
        ha_km = a_km_c * (1.0 + ecc_c) - RE_WGS84 / 1000.0
        per_min = (
            2.0 * math.pi * math.sqrt(((a_km_c * 1000.0) ** 3) / MU_EARTH) / 60.0
            if a_km_c > 0
            else 0.0
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Perigee × Apogee", f"{hp_km:,.0f} × {ha_km:,.0f} km")
        m2.metric("Inclination", f"{inc_c:.3f}°")
        m3.metric("Period", f"{per_min:.2f} min")
        m4.metric("Speed", f"{v_norm / 1000.0:.3f} km/s")

        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Satellite": sat_name,
                        "Epoch": epoch_iso,
                        "Frame": coord_frame,
                        "X (km)": round(r_gcrf[0] / 1000.0, 3),
                        "Y (km)": round(r_gcrf[1] / 1000.0, 3),
                        "Z (km)": round(r_gcrf[2] / 1000.0, 3),
                        "VX (km/s)": round(v_gcrf[0] / 1000.0, 5),
                        "VY (km/s)": round(v_gcrf[1] / 1000.0, 5),
                        "VZ (km/s)": round(v_gcrf[2] / 1000.0, 5),
                    }
                ]
            ),
            width="stretch",
            hide_index=True,
        )

        with st.expander("View Exported Operator Formats (JSON / CCSDS OEM / CSV)"):
            ex = _exports_from_state(sat_name, epoch_iso, coord_frame, r_gcrf, v_gcrf)
            xt1, xt2, xt3 = st.tabs(["GCRF JSON", "CCSDS OEM", "Cartesian CSV"])
            with xt1:
                st.code(ex["json"], language="json")
            with xt2:
                st.code(ex["oem"], language="text")
            with xt3:
                st.code(ex["csv"], language="text")

        st.markdown("**Solver Engine & ISRO Ground-Station Tracking**")
        s1, s2, s3 = st.columns([1.4, 0.8, 0.8])
        solver = s1.selectbox(
            "Propagation Solver",
            [
                "Orekit Numerical (Full Force Models)",
                "Orekit DSST (Semi-Analytical)",
                "Orekit Analytical (J2-J6)",
            ],
            key="sow_solver",
        )
        days = float(s2.number_input("Days", 0.05, 60.0, 1.0, 0.5, key="sow_days"))
        step_s = float(
            s3.number_input("Step (s)", 15.0, 3600.0, 60.0, 15.0, key="sow_step")
        )

        g1, g2, g3, g4 = st.columns([1.4, 0.65, 0.75, 0.75])
        gs_lbl = g1.selectbox(
            "ISRO Ground Station", list(ISRO_GROUND_STATIONS.keys()), key="sow_gs"
        )
        gs = ISRO_GROUND_STATIONS[gs_lbl]
        grav_deg = int(g2.selectbox("Gravity", [12, 20, 36], index=1, key="sow_grav"))
        en_drag = g3.checkbox("NRLMSISE-00", value=bool(hp_km < 1500.0), key="sow_drag")
        sync_sw = g4.checkbox("Live NOAA", value=True, key="sow_noaa")

        if st.button(
            "🚀 Propagate Orbit & Compute Passes",
            type="primary",
            width="stretch",
            disabled=parse_error is not None,
            key="sow_run",
        ):
            with st.spinner(f"Propagating {sat_name} via {solver}..."):
                sw = (
                    _fetch_live_noaa_space_weather()
                    if sync_sw
                    else {"f107": 120.0, "ap": 10.0, "status": "Nominal"}
                )
                cfg = num_mod.OrekitPropagatorConfig(
                    mass_kg=mass_kg,
                    drag_area_m2=drag_a,
                    drag_coeff_cd=drag_cd,
                    srp_area_m2=srp_a,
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
                fr_ok = (
                    coord_frame if coord_frame in {"GCRF", "ITRF", "TEME"} else "GCRF"
                )
                sat_in = SatelliteInput(
                    satellite_name=sat_name,
                    epoch=epoch_iso if epoch_iso.endswith("Z") else f"{epoch_iso}Z",
                    coordinate_frame=fr_ok,
                    position_m=Vector3D(
                        x=float(r_gcrf[0]), y=float(r_gcrf[1]), z=float(r_gcrf[2])
                    ),
                    velocity_m_s=Vector3D(
                        x=float(v_gcrf[0]), y=float(v_gcrf[1]), z=float(v_gcrf[2])
                    ),
                    source_format="manual",
                )
                dur_s = days * 86400.0
                if solver.startswith("Orekit DSST"):
                    ephem = num_mod.propagate_orekit_dsst(
                        sat_in, duration_s=dur_s, step_s=step_s, config=cfg
                    )
                elif solver.startswith("Orekit Analytical"):
                    ana_cfg = num_mod.OrekitPropagatorConfig(
                        gravity_degree=6, gravity_order=0
                    )
                    ephem = num_mod.propagate_orekit_analytical(
                        sat_in, duration_s=dur_s, step_s=step_s, config=ana_cfg
                    )
                else:
                    ephem = num_mod.propagate_orekit_numerical(
                        sat_in, duration_s=dur_s, step_s=step_s, config=cfg
                    )
                gs_id = str(gs["id"])
                df_gt = _compute_ground_track_df(
                    ephem.segments[0].states,
                    sat_name,
                    gs_id,
                    float(gs["lat"]),
                    float(gs["lon"]),
                    float(gs["alt_m"]),
                )
                df_ps = _extract_passes(df_gt, gs_id, float(gs["min_el"]))
                st.session_state["latest_propagated_ephemeris"] = ephem
                st.session_state["latest_ground_track_df"] = df_gt
                st.session_state["sow_passes_df"] = df_ps
                st.session_state["sow_gs_meta"] = (
                    gs_id,
                    float(gs["lat"]),
                    float(gs["lon"]),
                )
                st.success(
                    f"Done: {len(df_gt):,} points | F10.7={sw['f107']} sfu | "
                    f"Passes over {gs_id}: {len(df_ps)}"
                )

    df_res: pd.DataFrame | None = st.session_state.get("latest_ground_track_df")
    if df_res is not None and not df_res.empty:
        st.divider()
        rt1, rt2, rt3 = st.tabs(
            [
                "📡 Ground-Station AOS/LOS Passes",
                "🌍 3D Moving Orbit & 2D Ground Track",
                "📍 Exact Lat / Lon / Destination CSV",
            ]
        )
        gs_id_m, gs_lat_m, gs_lon_m = st.session_state.get(
            "sow_gs_meta", ("ISTRAC-BLR", 13.034, 77.515)
        )
        with rt1:
            ps_df: pd.DataFrame | None = st.session_state.get("sow_passes_df")
            if ps_df is None or ps_df.empty:
                st.info(
                    f"No passes exceeded the minimum elevation mask over {gs_id_m}."
                )
            else:
                st.dataframe(ps_df, width="stretch", hide_index=True)
                st.download_button(
                    f"Download {gs_id_m} Passes (CSV)",
                    data=ps_df.to_csv(index=False).encode("utf-8"),
                    file_name=f"{df_res['Satellite'].iloc[0]}_{gs_id_m}_passes.csv",
                    mime="text/csv",
                )
        with rt2:
            st.plotly_chart(_build_3d_orbit_fig(df_res), width="stretch")
            st.plotly_chart(
                _build_2d_track_fig(df_res, gs_lat_m, gs_lon_m, gs_id_m),
                width="stretch",
            )
        with rt3:
            st.download_button(
                "📥 Download Exact Lat, Lon, Altitude & Destination (CSV)",
                data=df_res.to_csv(index=False).encode("utf-8"),
                file_name=f"{df_res['Satellite'].iloc[0]}_lat_lon_destination.csv",
                mime="text/csv",
                type="primary",
            )
            st.dataframe(df_res, width="stretch", hide_index=True, height=440)
