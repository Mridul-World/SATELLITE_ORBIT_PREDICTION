"""Zero-flicker TRUE real-time dual 2D map & 3D WebGL globe satellite tracker."""

from __future__ import annotations

import base64
import functools
import io
import json
import math
import re
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, ImageDraw

try:
    from sgp4 import omm as _sgp4_omm
    from sgp4.api import SGP4_ERRORS, WGS72, Satrec
    from sgp4.api import jday as _sgp4_jday

    _HAS_SGP4 = True
except ImportError:
    _sgp4_omm = None
    SGP4_ERRORS = {}
    WGS72 = None
    Satrec = None
    _sgp4_jday = None
    _HAS_SGP4 = False

# WGS84 defining & derived constants (NGA STND 0036)
MU_KM3_S2 = 398600.4418
RE_KM = 6378.137
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)
OMEGA_EARTH_RAD_S = 7.2921150e-5
C20_BAR_WGS84 = -4.84165143790815e-4
J2_WGS84 = -math.sqrt(5.0) * C20_BAR_WGS84  # 1.082626173852e-3

_ROOT = Path(__file__).resolve().parents[2]
_TLE_CACHE_DIR = _ROOT / "data" / "tle"
_TLE_TTL_S = 1800.0  # 30-min CelesTrak cache TTL
_TRACK_SAMPLES = 300
_RING_SAMPLES = 128
_SEC_TO_DEG_DAY = (180.0 / math.pi) * 86400.0
_RK4_FAST_HORIZON_S = 10800.0

_FALLBACK_LAND_POLYGONS: list[list[tuple[float, float]]] = [
    # North America
    [
        (-168, 66),
        (-165, 59),
        (-152, 60),
        (-138, 59),
        (-130, 54),
        (-124, 48),
        (-124, 40),
        (-120, 34),
        (-115, 31),
        (-110, 23),
        (-105, 20),
        (-97, 16),
        (-90, 14),
        (-84, 10),
        (-79, 9),
        (-78, 10),
        (-83, 14),
        (-87, 18),
        (-88, 21),
        (-91, 21),
        (-96, 19),
        (-97, 25),
        (-94, 29),
        (-89, 29),
        (-83, 30),
        (-81, 25),
        (-80, 32),
        (-75, 35),
        (-74, 40),
        (-70, 42),
        (-66, 45),
        (-60, 46),
        (-56, 48),
        (-56, 52),
        (-62, 58),
        (-68, 62),
        (-78, 62),
        (-82, 55),
        (-94, 58),
        (-95, 64),
        (-86, 68),
        (-95, 71),
        (-110, 70),
        (-126, 70),
        (-142, 70),
        (-158, 71),
        (-166, 68),
    ],
    # Greenland
    [
        (-44, 60),
        (-36, 65),
        (-22, 70),
        (-18, 78),
        (-28, 83),
        (-50, 82),
        (-68, 79),
        (-64, 73),
        (-53, 66),
    ],
    # South America
    [
        (-78, 9),
        (-72, 11),
        (-62, 10),
        (-52, 5),
        (-48, 0),
        (-41, -3),
        (-35, -6),
        (-38, -13),
        (-41, -22),
        (-48, -26),
        (-52, -32),
        (-58, -38),
        (-65, -42),
        (-66, -48),
        (-69, -54),
        (-73, -53),
        (-74, -44),
        (-72, -34),
        (-71, -22),
        (-77, -12),
        (-81, -5),
        (-79, 2),
    ],
    # Europe
    [
        (-9, 37),
        (-9, 43),
        (-2, 44),
        (-5, 48),
        (2, 51),
        (8, 54),
        (10, 58),
        (5, 61),
        (10, 65),
        (18, 70),
        (28, 71),
        (36, 68),
        (42, 67),
        (52, 68),
        (60, 68),
        (60, 50),
        (46, 46),
        (39, 46),
        (33, 46),
        (29, 42),
        (24, 37),
        (20, 40),
        (14, 45),
        (17, 41),
        (16, 38),
        (12, 42),
        (8, 44),
        (3, 42),
        (-1, 37),
        (-6, 36),
    ],
    # UK & Ireland
    [(-6, 50), (-5, 55), (-3, 58), (1, 56), (1, 52)],
    # Africa
    [
        (-6, 35),
        (3, 37),
        (11, 37),
        (15, 32),
        (24, 32),
        (33, 31),
        (35, 27),
        (41, 16),
        (43, 12),
        (51, 11),
        (48, 3),
        (41, -4),
        (40, -14),
        (35, -24),
        (29, -32),
        (20, -35),
        (16, -29),
        (12, -16),
        (11, -5),
        (9, 4),
        (2, 6),
        (-8, 5),
        (-14, 10),
        (-17, 15),
        (-16, 22),
        (-11, 29),
        (-7, 34),
    ],
    # Madagascar
    [(44, -25), (47, -24), (50, -13), (48, -13), (44, -19)],
    # Asia
    [
        (27, 41),
        (36, 42),
        (42, 41),
        (48, 45),
        (60, 50),
        (60, 68),
        (74, 72),
        (96, 74),
        (120, 72),
        (146, 72),
        (170, 67),
        (179, 65),
        (170, 61),
        (161, 56),
        (157, 51),
        (142, 54),
        (136, 46),
        (130, 40),
        (128, 35),
        (126, 37),
        (121, 39),
        (122, 31),
        (119, 25),
        (110, 21),
        (108, 16),
        (109, 12),
        (104, 10),
        (101, 13),
        (103, 1),
        (100, 4),
        (98, 14),
        (92, 22),
        (88, 22),
        (83, 17),
        (79, 10),
        (77, 8),
        (73, 16),
        (72, 22),
        (66, 25),
        (56, 26),
        (59, 22),
        (52, 16),
        (44, 13),
        (39, 21),
        (35, 29),
        (35, 36),
        (27, 37),
    ],
    # Sri Lanka, Japan & Maritime SE Asia
    [(79.7, 9.7), (81.8, 7.6), (80.6, 5.9), (79.8, 7.2)],
    [
        (130, 31),
        (134, 34),
        (140, 35),
        (142, 41),
        (144, 44),
        (140, 43),
        (136, 37),
        (131, 34),
    ],
    [(95, 5), (105, -6), (102, -5), (95, 3)],
    [(106, -6), (114, -8), (114, -7), (106, -5)],
    [(109, 2), (116, 6), (119, 1), (116, -4), (110, -2)],
    [(131, -2), (141, -3), (150, -9), (148, -10), (140, -8), (134, -4)],
    # Australia & New Zealand
    [
        (114, -22),
        (122, -17),
        (131, -12),
        (137, -13),
        (142, -11),
        (147, -19),
        (153, -27),
        (150, -37),
        (141, -38),
        (132, -32),
        (122, -34),
        (115, -34),
        (113, -26),
    ],
    [(167, -46), (173, -41), (178, -37), (174, -36), (171, -42)],
    # Antarctica
    [
        (-180, -72),
        (-150, -75),
        (-110, -74),
        (-72, -69),
        (-60, -64),
        (-45, -72),
        (-10, -71),
        (25, -70),
        (65, -68),
        (105, -67),
        (145, -67),
        (180, -72),
        (180, -90),
        (-180, -90),
    ],
]


def datetime_to_jd_fr(dt_utc: datetime) -> tuple[float, float]:
    """Split UTC datetime into (Julian Date, fractional day)."""
    dt = dt_utc.astimezone(timezone.utc)
    if _HAS_SGP4 and _sgp4_jday is not None:
        sec = dt.second + dt.microsecond * 1e-6
        jd, fr = _sgp4_jday(dt.year, dt.month, dt.day, dt.hour, dt.minute, sec)
        return float(jd), float(fr)
    y, m = dt.year, dt.month
    if m <= 2:
        y -= 1
        m += 12
    a = y // 100
    b = 2 - a + a // 4
    jd_day = int(365.25 * (y + 4716)) + int(30.6001 * (m + 1)) + dt.day + b - 1524.5
    sec_in_day = (
        (dt.hour * 3600.0) + (dt.minute * 60.0) + dt.second + dt.microsecond * 1e-6
    )
    return float(jd_day), float(sec_in_day / 86400.0)


def gmst_rad(dt_utc: datetime) -> float:
    """Greenwich Mean Sidereal Time (rad) via IAU-82 / Vallado polynomial."""
    jd, fr = datetime_to_jd_fr(dt_utc)
    tut1 = ((jd - 2451545.0) + fr) / 36525.0
    sec = (
        -6.2e-6 * tut1 * tut1 * tut1
        + 0.093104 * tut1 * tut1
        + (876600.0 * 3600.0 + 8640184.812866) * tut1
        + 67310.54841
    )
    return (sec * (math.pi / 180.0) / 240.0) % (2.0 * math.pi)


def rotate_z_teme_to_ecef(vec_km: np.ndarray, theta_rad: float) -> np.ndarray:
    c, s = math.cos(theta_rad), math.sin(theta_rad)
    return np.array(
        [
            c * float(vec_km[0]) + s * float(vec_km[1]),
            -s * float(vec_km[0]) + c * float(vec_km[1]),
            float(vec_km[2]),
        ],
        dtype=float,
    )


def eci_vel_to_ecef_vel(
    r_ecef_km: np.ndarray, v_eci_kms: np.ndarray, theta_rad: float
) -> np.ndarray:
    """Rotate inertial velocity into ECEF and subtract Earth Coriolis term omega x r."""
    v_rot = rotate_z_teme_to_ecef(v_eci_kms, theta_rad)
    return np.array(
        [
            v_rot[0] + OMEGA_EARTH_RAD_S * float(r_ecef_km[1]),
            v_rot[1] - OMEGA_EARTH_RAD_S * float(r_ecef_km[0]),
            v_rot[2],
        ],
        dtype=float,
    )


def ecef_to_geodetic_wgs84(r_ecef_km: np.ndarray) -> tuple[float, float, float]:
    """Convert ECEF (km) to WGS84 geodetic (lat_deg, lon_deg, alt_km)."""
    x, y, z = float(r_ecef_km[0]), float(r_ecef_km[1]), float(r_ecef_km[2])
    lon = math.degrees(math.atan2(y, x))
    p = math.hypot(x, y)
    if p < 1e-9:
        lat = 90.0 if z >= 0.0 else -90.0
        return lat, 0.0, abs(z) - RE_KM * (1.0 - WGS84_F)
    lat = math.atan2(z, p * (1.0 - WGS84_E2))
    alt = 0.0
    for _ in range(6):
        s_l = math.sin(lat)
        n_val = RE_KM / math.sqrt(1.0 - WGS84_E2 * s_l * s_l)
        alt = p / max(1e-12, math.cos(lat)) - n_val
        lat = math.atan2(z, p * (1.0 - WGS84_E2 * (n_val / max(1e-12, n_val + alt))))
    return math.degrees(lat), lon, alt


def ecef_to_latlonalt(r_ecef_km: np.ndarray) -> tuple[float, float, float]:
    """Backward-compatible wrapper returning WGS84 geodetic (lat, lon, alt_km)."""
    return ecef_to_geodetic_wgs84(r_ecef_km)


def j2_accel_km_s2(r_km: np.ndarray) -> np.ndarray:
    rn2 = float(np.dot(r_km, r_km))
    rn = math.sqrt(max(1e-12, rn2))
    z2_r2 = (float(r_km[2]) * float(r_km[2])) / max(1e-12, rn2)
    coef = -1.5 * J2_WGS84 * MU_KM3_S2 * (RE_KM * RE_KM) / max(1e-12, rn2 * rn2 * rn)
    fxy = 1.0 - 5.0 * z2_r2
    fz = 3.0 - 5.0 * z2_r2
    return coef * np.array(
        [float(r_km[0]) * fxy, float(r_km[1]) * fxy, float(r_km[2]) * fz], dtype=float
    )


def j2_secular_rates_rad_s(
    a_km: float, ecc: float, inc_rad: float
) -> tuple[float, float, float]:
    a_safe = max(RE_KM + 80.0, float(a_km))
    n = math.sqrt(MU_KM3_S2 / (a_safe**3))
    if ecc >= 0.99:
        return 0.0, 0.0, n
    p = max(RE_KM + 50.0, a_safe * (1.0 - ecc * ecc))
    fac = 1.5 * J2_WGS84 * ((RE_KM / p) ** 2) * n
    ci = math.cos(inc_rad)
    ci2 = ci * ci
    raan_dot = -fac * ci
    argp_dot = 0.5 * fac * (5.0 * ci2 - 1.0)
    m_dot = n + 0.5 * fac * math.sqrt(max(0.0, 1.0 - ecc * ecc)) * (3.0 * ci2 - 1.0)
    return raan_dot, argp_dot, m_dot


def j2_secular_rates_deg_day(
    a_km: float, ecc: float, inc_deg: float
) -> tuple[float, float]:
    raan_dot, argp_dot, _m_dot = j2_secular_rates_rad_s(
        a_km, ecc, math.radians(inc_deg)
    )
    return raan_dot * _SEC_TO_DEG_DAY, argp_dot * _SEC_TO_DEG_DAY


def rv_to_coe(
    r_km: np.ndarray, v_kms: np.ndarray
) -> tuple[float, float, float, float, float, float]:
    r = np.asarray(r_km, dtype=float)
    v = np.asarray(v_kms, dtype=float)
    rm = max(1e-6, float(np.linalg.norm(r)))
    vm2 = float(np.dot(v, v))
    h = np.cross(r, v)
    hm = max(1e-9, float(np.linalg.norm(h)))
    inc = math.acos(max(-1.0, min(1.0, float(h[2]) / hm)))
    n_vec = np.cross(np.array([0.0, 0.0, 1.0], dtype=float), h)
    nm = float(np.linalg.norm(n_vec))
    raan = (
        math.atan2(float(n_vec[1]), float(n_vec[0])) % (2.0 * math.pi)
        if nm > 1e-9
        else 0.0
    )
    rv_dot = float(np.dot(r, v))
    e_vec = ((vm2 - MU_KM3_S2 / rm) * r - rv_dot * v) / MU_KM3_S2
    ecc = float(np.linalg.norm(e_vec))
    inv_a = (2.0 / rm) - (vm2 / MU_KM3_S2)
    a_km = 1.0 / inv_a if inv_a > 1e-9 else rm
    if nm > 1e-9 and ecc > 1e-7:
        cos_w = max(-1.0, min(1.0, float(np.dot(n_vec, e_vec)) / (nm * ecc)))
        argp = (
            math.acos(cos_w)
            if float(e_vec[2]) >= 0.0
            else 2.0 * math.pi - math.acos(cos_w)
        )
    else:
        argp = 0.0
    if ecc > 1e-7:
        cos_nu = max(-1.0, min(1.0, float(np.dot(e_vec, r)) / (ecc * rm)))
        nu = math.acos(cos_nu) if rv_dot >= 0.0 else 2.0 * math.pi - math.acos(cos_nu)
    elif nm > 1e-9:
        cos_u = max(-1.0, min(1.0, float(np.dot(n_vec, r)) / (nm * rm)))
        nu = (
            math.acos(cos_u) if float(r[2]) >= 0.0 else 2.0 * math.pi - math.acos(cos_u)
        )
    else:
        nu = math.atan2(float(r[1]), float(r[0])) % (2.0 * math.pi)
    if ecc < 1.0:
        tan_half_e = math.sqrt(
            max(0.0, (1.0 - ecc) / max(1e-12, 1.0 + ecc))
        ) * math.tan(0.5 * nu)
        ecc_anom = 2.0 * math.atan(tan_half_e)
        mean_anom = (ecc_anom - ecc * math.sin(ecc_anom)) % (2.0 * math.pi)
    else:
        mean_anom = nu
    return a_km, min(ecc, 0.98), inc, raan, argp, mean_anom


def coe_to_rv(
    a_km: float,
    ecc: float,
    inc_rad: float,
    raan_rad: float,
    argp_rad: float,
    mean_anom_rad: float,
) -> tuple[np.ndarray, np.ndarray]:
    e_c = max(0.0, min(0.98, float(ecc)))
    m_wrapped = float(mean_anom_rad) % (2.0 * math.pi)
    ecc_anom = m_wrapped if e_c < 0.8 else math.pi
    for _ in range(12):
        f_val = ecc_anom - e_c * math.sin(ecc_anom) - m_wrapped
        fp_val = max(1e-12, 1.0 - e_c * math.cos(ecc_anom))
        delta = f_val / fp_val
        ecc_anom -= delta
        if abs(delta) < 1e-12:
            break
    sin_e, cos_e = math.sin(ecc_anom), math.cos(ecc_anom)
    r_p = max(1e-6, a_km * (1.0 - e_c * cos_e))
    sqrt_1me2 = math.sqrt(max(0.0, 1.0 - e_c * e_c))
    x_p = a_km * (cos_e - e_c)
    y_p = a_km * sqrt_1me2 * sin_e
    fac_v = math.sqrt(MU_KM3_S2 * a_km) / r_p
    vx_p = -fac_v * sin_e
    vy_p = fac_v * sqrt_1me2 * cos_e
    co, so = math.cos(raan_rad), math.sin(raan_rad)
    cw, sw = math.cos(argp_rad), math.sin(argp_rad)
    ci, si = math.cos(inc_rad), math.sin(inc_rad)
    r_eci = np.array(
        [
            (co * cw - so * sw * ci) * x_p + (-co * sw - so * cw * ci) * y_p,
            (so * cw + co * sw * ci) * x_p + (-so * sw + co * cw * ci) * y_p,
            (sw * si) * x_p + (cw * si) * y_p,
        ],
        dtype=float,
    )
    v_eci = np.array(
        [
            (co * cw - so * sw * ci) * vx_p + (-co * sw - so * cw * ci) * vy_p,
            (so * cw + co * sw * ci) * vx_p + (-so * sw + co * cw * ci) * vy_p,
            (sw * si) * vx_p + (cw * si) * vy_p,
        ],
        dtype=float,
    )
    return r_eci, v_eci


def propagate_j2_secular_elements(
    a_km: float,
    ecc: float,
    inc_rad: float,
    raan_rad: float,
    argp_rad: float,
    mean_anom_rad: float,
    dt_s: float,
    *,
    enable_j2: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    if enable_j2:
        raan_dot, argp_dot, m_dot = j2_secular_rates_rad_s(a_km, ecc, inc_rad)
    else:
        raan_dot = argp_dot = 0.0
        m_dot = math.sqrt(MU_KM3_S2 / (max(RE_KM + 80.0, a_km) ** 3))
    return coe_to_rv(
        a_km,
        ecc,
        inc_rad,
        (raan_rad + raan_dot * dt_s) % (2.0 * math.pi),
        (argp_rad + argp_dot * dt_s) % (2.0 * math.pi),
        (mean_anom_rad + m_dot * dt_s) % (2.0 * math.pi),
    )


def state_from_latlon(
    lat_deg: float,
    lon_deg: float,
    alt_km: float,
    inc_deg: float,
    *,
    ascending: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    clamped_lat = max(-89.9, min(89.9, float(lat_deg)))
    phi = math.radians(clamped_lat)
    lam = math.radians(float(lon_deg))
    r_mag = RE_KM + max(100.0, float(alt_km))
    v_mag = math.sqrt(MU_KM3_S2 / r_mag)
    inc = math.radians(max(abs(clamped_lat) + 1e-4, min(179.9, float(inc_deg))))
    r_hat = np.array(
        [math.cos(phi) * math.cos(lam), math.cos(phi) * math.sin(lam), math.sin(phi)],
        dtype=float,
    )
    e_hat = np.array([-math.sin(lam), math.cos(lam), 0.0], dtype=float)
    n_hat = np.array(
        [-math.sin(phi) * math.cos(lam), -math.sin(phi) * math.sin(lam), math.cos(phi)],
        dtype=float,
    )
    sin_beta = max(-1.0, min(1.0, math.cos(inc) / max(1e-9, math.cos(phi))))
    cos_beta = math.sqrt(max(0.0, 1.0 - sin_beta * sin_beta)) * (
        1.0 if ascending else -1.0
    )
    v_hat = sin_beta * e_hat + cos_beta * n_hat
    v_hat = v_hat / max(1e-12, float(np.linalg.norm(v_hat)))
    return r_mag * r_hat, v_mag * v_hat


def propagate_state_rk4(
    r0_km: np.ndarray,
    v0_kms: np.ndarray,
    dt_s: float,
    *,
    enable_j2: bool = True,
    max_step_s: float = 25.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r0 = np.asarray(r0_km, dtype=float)
    v0 = np.asarray(v0_kms, dtype=float)
    if abs(dt_s) > _RK4_FAST_HORIZON_S:
        a0, e0, i0, o0, w0, m0 = rv_to_coe(r0, v0)
        r, v = propagate_j2_secular_elements(
            a0, e0, i0, o0, w0, m0, dt_s, enable_j2=enable_j2
        )
    else:
        r, v = r0.copy(), v0.copy()
        if abs(dt_s) > 1e-9:
            steps = max(1, math.ceil(abs(dt_s) / max(1.0, float(max_step_s))))
            h = float(dt_s) / steps

            def _acc(pos: np.ndarray) -> np.ndarray:
                rn2 = float(np.dot(pos, pos))
                rn = math.sqrt(max(1e-12, rn2))
                a_tb = -MU_KM3_S2 * pos / max(1e-12, rn2 * rn)
                return a_tb + j2_accel_km_s2(pos) if enable_j2 else a_tb

            for _ in range(steps):
                a1 = _acc(r)
                r2, v2 = r + 0.5 * h * v, v + 0.5 * h * a1
                a2 = _acc(r2)
                r3, v3 = r + 0.5 * h * v2, v + 0.5 * h * a2
                a3 = _acc(r3)
                r4, v4 = r + h * v3, v + h * a3
                a4 = _acc(r4)
                r = r + (h / 6.0) * (v + 2.0 * v2 + 2.0 * v3 + v4)
                v = v + (h / 6.0) * (a1 + 2.0 * a2 + 2.0 * a3 + a4)
    r_ecef = rotate_z_teme_to_ecef(r, OMEGA_EARTH_RAD_S * float(dt_s))
    return r, v, r_ecef


def propagate_two_body(
    r0_km: np.ndarray,
    v0_kms: np.ndarray,
    dt_s: float,
    *,
    enable_j2: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return propagate_state_rk4(r0_km, v0_kms, dt_s, enable_j2=enable_j2)


def orbital_period_s(r_km: np.ndarray, v_kms: np.ndarray) -> float:
    r_mag = float(np.linalg.norm(r_km))
    v_sq = float(np.dot(v_kms, v_kms))
    inv_a = (2.0 / max(1e-6, r_mag)) - (v_sq / MU_KM3_S2)
    if inv_a <= 1e-9:
        return 5400.0
    return 2.0 * math.pi * math.sqrt(((1.0 / inv_a) ** 3) / MU_KM3_S2)


def parse_tle_elements(
    line1: str, line2: str, name: str = "LIVE-TLE"
) -> dict[str, Any] | None:
    l1, l2 = line1.strip(), line2.strip()
    if not (
        l1.startswith("1 ") and l2.startswith("2 ") and len(l1) >= 32 and len(l2) >= 63
    ):
        return None
    try:
        yy = int(l1[18:20])
        year = 1900 + yy if yy >= 57 else 2000 + yy
        doy = float(l1[20:32])
        epoch_utc = datetime(year, 1, 1, tzinfo=timezone.utc) + timedelta(
            days=doy - 1.0
        )
        inc_deg = float(l2[8:16])
        raan_deg = float(l2[17:25])
        ecc = float(f"0.{l2[26:33].strip()}")
        argp_deg = float(l2[34:42])
        ma_deg = float(l2[43:51])
        mm_rev_day = float(l2[52:63])
        n_rad_s = mm_rev_day * 2.0 * math.pi / 86400.0
        a_km = (MU_KM3_S2 / max(1e-12, n_rad_s * n_rad_s)) ** (1.0 / 3.0)
        return {
            "kind": "TLE",
            "name": name.strip() or "LIVE-TLE",
            "line1": l1,
            "line2": l2,
            "epoch_utc": epoch_utc,
            "a_km": a_km,
            "ecc": min(0.98, max(0.0, ecc)),
            "inc_rad": math.radians(inc_deg),
            "raan_rad": math.radians(raan_deg),
            "argp_rad": math.radians(argp_deg),
            "mean_anom_rad": math.radians(ma_deg),
            "period_s": 86400.0 / max(1e-6, mm_rev_day),
        }
    except ValueError:
        return None


def _parse_tle_text_block(raw_text: str) -> tuple[str, str, str] | None:
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    for i, ln in enumerate(lines):
        if (
            ln.startswith("1 ")
            and len(ln) >= 68
            and i + 1 < len(lines)
            and lines[i + 1].startswith("2 ")
        ):
            nm = (
                lines[i - 1]
                if i > 0 and not lines[i - 1].startswith(("1 ", "2 "))
                else "LIVE-TLE"
            )
            return nm, ln, lines[i + 1]
    return None


def _parse_iso_utc(raw_epoch: str) -> datetime:
    s = str(raw_epoch).strip()
    if s.endswith("Z"):
        s = f"{s[:-1]}+00:00"
    elif "+" not in s[10:] and "-" not in s[10:]:
        s = f"{s}+00:00"
    return datetime.fromisoformat(s).astimezone(timezone.utc)


def extract_ephem_trajectory(ephem: Any) -> dict[str, Any] | None:
    """Convert an Orekit/SGP4 Ephemeris object with segments[0].states into OEM rows."""
    segs = getattr(ephem, "segments", None)
    if not segs:
        return None
    seg = segs[0]
    states = getattr(seg, "states", None)
    if not states:
        return None
    sat_name = (
        getattr(seg, "satellite_name", None)
        or getattr(seg, "object_id", None)
        or getattr(ephem, "satellite_name", None)
        or "PROPAGATED"
    )
    frame_raw = str(
        getattr(seg, "coordinate_frame", None)
        or getattr(seg, "frame", None)
        or getattr(ephem, "coordinate_frame", None)
        or "GCRF"
    ).upper()
    is_ecef = any(tag in frame_raw for tag in ("ITRF", "ECEF", "WGS84", "PZ90"))

    rows: list[tuple[datetime, np.ndarray, np.ndarray]] = []
    for st_pt in states:
        pos = getattr(st_pt, "position_m", None)
        vel = getattr(st_pt, "velocity_m_s", None)
        ep_raw = getattr(st_pt, "epoch", None)
        if pos is None or vel is None or ep_raw is None:
            continue
        try:
            ep_dt = _parse_iso_utc(str(ep_raw))
            r_km = (
                np.array([float(pos.x), float(pos.y), float(pos.z)], dtype=float)
                / 1000.0
            )
            v_kms = (
                np.array([float(vel.x), float(vel.y), float(vel.z)], dtype=float)
                / 1000.0
            )
            rows.append((ep_dt, r_km, v_kms))
        except (AttributeError, TypeError, ValueError):
            continue
    if not rows:
        return None
    rows.sort(key=lambda item: item[0])
    return {"name": str(sat_name), "rows": rows, "is_ecef": is_ecef}


def parse_oem_ephemeris(raw_oem: str) -> dict[str, Any] | None:
    """Parse all state vector rows from a CCSDS OEM payload for exact interpolation."""
    sat_name = "LIVE-OEM"
    ref_frame = "EME2000"
    in_meta = False
    rows: list[tuple[datetime, np.ndarray, np.ndarray]] = []
    for ln in raw_oem.splitlines():
        s = ln.strip()
        if not s:
            continue
        up = s.upper()
        if up.startswith("META_START"):
            in_meta = True
            continue
        if up.startswith("META_STOP"):
            in_meta = False
            continue
        if in_meta and "=" in s:
            k_str, v_str = s.split("=", 1)
            k_up = k_str.strip().upper()
            if k_up == "OBJECT_NAME" and v_str.strip():
                sat_name = v_str.strip()
            elif k_up == "REF_FRAME" and v_str.strip():
                ref_frame = v_str.strip().upper()
            continue
        if not in_meta and s[0].isdigit():
            parts = s.split()
            if len(parts) >= 7:
                try:
                    ep = _parse_iso_utc(parts[0])
                    r_v = np.array(
                        [float(parts[1]), float(parts[2]), float(parts[3])], dtype=float
                    )
                    v_v = np.array(
                        [float(parts[4]), float(parts[5]), float(parts[6])], dtype=float
                    )
                    rows.append((ep, r_v, v_v))
                except ValueError:
                    continue
    if not rows:
        return None
    rows.sort(key=lambda item: item[0])
    is_ecef = any(tag in ref_frame for tag in ("ITRF", "ECEF", "WGS84"))
    return {"name": sat_name, "rows": rows, "is_ecef": is_ecef}


def _hermite_pos_vel(
    p0: np.ndarray,
    v0: np.ndarray,
    p1: np.ndarray,
    v1: np.ndarray,
    dt_s: float,
    u: float,
) -> tuple[np.ndarray, np.ndarray]:
    u2 = u * u
    u3 = u2 * u
    h00 = 2.0 * u3 - 3.0 * u2 + 1.0
    h10 = u3 - 2.0 * u2 + u
    h01 = -2.0 * u3 + 3.0 * u2
    h11 = u3 - u2
    pos = h00 * p0 + h10 * dt_s * v0 + h01 * p1 + h11 * dt_s * v1
    inv_dt = 1.0 / max(1e-9, dt_s)
    dh00 = 6.0 * u2 - 6.0 * u
    dh10 = 3.0 * u2 - 4.0 * u + 1.0
    dh01 = -6.0 * u2 + 6.0 * u
    dh11 = 3.0 * u2 - 2.0 * u
    vel = dh00 * inv_dt * p0 + dh10 * v0 + dh01 * inv_dt * p1 + dh11 * v1
    return pos, vel


def eval_oem_at(
    oem: dict[str, Any], target_utc: datetime
) -> tuple[np.ndarray, np.ndarray, str]:
    """Return (r_km, v_kms, source_label) via Hermite interp or J2 propagation."""
    rows: list[tuple[datetime, np.ndarray, np.ndarray]] = oem["rows"]
    t_target = target_utc.timestamp()
    t_first = rows[0][0].timestamp()
    t_last = rows[-1][0].timestamp()
    base_lbl = str(oem.get("label") or "OEM Ephemeris")

    if len(rows) >= 2 and t_first <= t_target <= t_last:
        lo, hi = 0, len(rows) - 1
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if rows[mid][0].timestamp() <= t_target:
                lo = mid
            else:
                hi = mid
        t0, p0, v0 = rows[lo][0].timestamp(), rows[lo][1], rows[lo][2]
        t1, p1, v1 = rows[hi][0].timestamp(), rows[hi][1], rows[hi][2]
        dt_span = max(1e-6, t1 - t0)
        u = max(0.0, min(1.0, (t_target - t0) / dt_span))
        r_i, v_i = _hermite_pos_vel(p0, v0, p1, v1, dt_span, u)
        return r_i, v_i, base_lbl

    nearest = rows[0] if abs(t_target - t_first) <= abs(t_target - t_last) else rows[-1]
    dt_s = (target_utc - nearest[0]).total_seconds()
    r_p, v_p, _ = propagate_state_rk4(nearest[1], nearest[2], dt_s, enable_j2=True)
    return r_p, v_p, f"{base_lbl} + J2"


def fetch_celestrak_tle(
    norad_id: str, *, force_refresh: bool = False
) -> tuple[str, str, str] | None:
    """Fetch live TLE from CelesTrak GP endpoint with 30-min disk cache."""
    clean_id = "".join(ch for ch in str(norad_id) if ch.isdigit())
    if not clean_id:
        return None
    _TLE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = _TLE_CACHE_DIR / f"live_{clean_id}.tle"

    if not force_refresh and cache_file.is_file():
        age_s = time.time() - cache_file.stat().st_mtime
        if age_s < _TLE_TTL_S:
            tri = _parse_tle_text_block(
                cache_file.read_text(encoding="utf-8", errors="ignore")
            )
            if tri is not None:
                return tri

    url = f"https://celestrak.org/NORAD/elements/gp.php?CATNR={clean_id}&FORMAT=TLE"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "SatelliteOrbitPrediction/1.0 (LiveTracker)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=6.0) as resp:
            raw_txt = resp.read().decode("utf-8", errors="ignore")
        tri = _parse_tle_text_block(raw_txt)
        if tri is not None:
            cache_file.write_text(f"{tri[0]}\n{tri[1]}\n{tri[2]}\n", encoding="utf-8")
            return tri
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        tri = None

    if cache_file.is_file():
        return _parse_tle_text_block(
            cache_file.read_text(encoding="utf-8", errors="ignore")
        )
    fallback = _TLE_CACHE_DIR / "live_celestrak.tle"
    if clean_id == "25544" and fallback.is_file():
        txt = fallback.read_text(encoding="utf-8", errors="ignore")
        if "25544" in txt:
            return _parse_tle_text_block(txt)
    return None


def _descriptor_from_omm(rec: dict[str, Any]) -> dict[str, Any]:
    mm = float(rec["MEAN_MOTION"])
    n_rad_s = mm * 2.0 * math.pi / 86400.0
    a_km = (MU_KM3_S2 / max(1e-12, n_rad_s * n_rad_s)) ** (1.0 / 3.0)
    epoch_utc = _parse_iso_utc(
        str(rec.get("EPOCH", datetime.now(timezone.utc).isoformat()))
    )
    return {
        "source_type": "omm",
        "name": str(rec.get("OBJECT_NAME") or "LIVE-OMM"),
        "omm_rec": rec,
        "tle": {
            "kind": "OMM",
            "name": str(rec.get("OBJECT_NAME") or "LIVE-OMM"),
            "epoch_utc": epoch_utc,
            "a_km": a_km,
            "ecc": min(0.98, max(0.0, float(rec.get("ECCENTRICITY", 0.0005)))),
            "inc_rad": math.radians(float(rec.get("INCLINATION", 51.64))),
            "raan_rad": math.radians(float(rec.get("RA_OF_ASC_NODE", 0.0))),
            "argp_rad": math.radians(float(rec.get("ARG_OF_PERICENTER", 0.0))),
            "mean_anom_rad": math.radians(float(rec.get("MEAN_ANOMALY", 0.0))),
            "period_s": 86400.0 / max(1e-6, mm),
        },
    }


def _find_active_propagated_ephem() -> dict[str, Any] | None:
    preferred_keys = (
        "__lt_active_ephem__",
        "last_ephem",
        "active_ephem",
        "ephem",
        "ephemeris",
        "prop_result",
        "last_result",
    )
    checked: set[str] = set()
    for key in preferred_keys:
        if key in st.session_state:
            checked.add(key)
            parsed = extract_ephem_trajectory(st.session_state.get(key))
            if parsed is not None:
                parsed["label"] = "Propagated Live"
                return parsed
    for key, val in st.session_state.items():
        if key in checked:
            continue
        k_low = str(key).lower()
        if any(tok in k_low for tok in ("ephem", "propagat", "result", "orbit")):
            parsed = extract_ephem_trajectory(val)
            if parsed is not None:
                parsed["label"] = "Propagated Live"
                return parsed
    return None


def _tle_from_session_or_preset(*, force_refresh: bool) -> tuple[str, str, str] | None:
    for k in ("auto_tle_text_widget", "_ct_last_tle"):
        raw = st.session_state.get(k)
        if isinstance(raw, dict) and "line1" in raw and "line2" in raw:
            return (
                str(raw.get("name") or raw.get("object_name") or "LIVE-TLE"),
                str(raw["line1"]).strip(),
                str(raw["line2"]).strip(),
            )
        if isinstance(raw, str):
            tri = _parse_tle_text_block(raw)
            if tri is not None:
                return tri
    preset_txt = str(st.session_state.get("_ct_preset_select") or "")
    m_norad = re.search(r"NORAD\s+(\d+)", preset_txt, re.IGNORECASE)
    if m_norad:
        return fetch_celestrak_tle(m_norad.group(1), force_refresh=force_refresh)
    return None


def _resolve_live_descriptor(
    mode: str, custom_norad: str, *, force_refresh: bool
) -> dict[str, Any] | None:
    if mode == "Propagated Satellite (Auto)":
        now_u = datetime.now(timezone.utc)
        active_ephem = _find_active_propagated_ephem()
        if active_ephem is not None:
            rows = active_ephem["rows"]
            if (
                rows[0][0] - timedelta(hours=12)
                <= now_u
                <= rows[-1][0] + timedelta(hours=12)
            ):
                return {
                    "source_type": "oem",
                    "name": active_ephem["name"],
                    "oem": active_ephem,
                }

        active_engine = str(st.session_state.get("auto_engine_widget") or "").upper()
        if "SGP4" in active_engine or "TLE" in active_engine:
            tri_active = _tle_from_session_or_preset(force_refresh=force_refresh)
            if tri_active is not None:
                parsed = parse_tle_elements(
                    tri_active[1], tri_active[2], name=tri_active[0]
                )
                if parsed is not None:
                    return {"source_type": "tle", "name": parsed["name"], "tle": parsed}

        for oem_key in ("sb_op_oem_raw", "live_orekit_oem_raw"):
            raw_oem = st.session_state.get(oem_key)
            if isinstance(raw_oem, str) and "META_STOP" in raw_oem:
                oem = parse_oem_ephemeris(raw_oem)
                if oem is not None:
                    return {"source_type": "oem", "name": oem["name"], "oem": oem}

        for omm_key in ("sb_op_omm_raw", "live_orekit_omm_raw"):
            raw_omm = st.session_state.get(omm_key)
            if isinstance(raw_omm, str) and raw_omm.strip().startswith(("{", "[")):
                try:
                    obj = json.loads(raw_omm)
                    rec = obj[0] if isinstance(obj, list) and obj else obj
                    if isinstance(rec, dict) and "MEAN_MOTION" in rec:
                        return _descriptor_from_omm(rec)
                except json.JSONDecodeError:
                    raw_omm = None

        tri_any = _tle_from_session_or_preset(force_refresh=force_refresh)
        if tri_any is not None:
            parsed = parse_tle_elements(tri_any[1], tri_any[2], name=tri_any[0])
            if parsed is not None:
                return {"source_type": "tle", "name": parsed["name"], "tle": parsed}

        if active_ephem is not None:
            return {
                "source_type": "oem",
                "name": active_ephem["name"],
                "oem": active_ephem,
            }

        return _resolve_live_descriptor(
            "ISS Live (25544)", "25544", force_refresh=force_refresh
        )

    if mode == "ISS Live (25544)":
        tri = fetch_celestrak_tle("25544", force_refresh=force_refresh)
        if tri is None:
            raw_tle = st.session_state.get("_ct_last_tle")
            if isinstance(raw_tle, dict) and "25544" in str(raw_tle.get("line1", "")):
                tri = (
                    str(raw_tle.get("name") or "ISS (ZARYA)"),
                    str(raw_tle["line1"]),
                    str(raw_tle["line2"]),
                )
            elif isinstance(raw_tle, str) and "25544" in raw_tle:
                tri = _parse_tle_text_block(raw_tle)
        if tri is not None:
            parsed = parse_tle_elements(tri[1], tri[2], name=tri[0])
            if parsed is not None:
                return {"source_type": "tle", "name": parsed["name"], "tle": parsed}
        return None

    if mode == "Custom NORAD ID":
        tri = fetch_celestrak_tle(custom_norad, force_refresh=force_refresh)
        if tri is not None:
            parsed = parse_tle_elements(tri[1], tri[2], name=tri[0])
            if parsed is not None:
                return {"source_type": "tle", "name": parsed["name"], "tle": parsed}
        return None

    latest_grp = str(st.session_state.get("__auto_fetch_latest_grp__") or "")
    raw_tle = st.session_state.get("_ct_last_tle")
    tri_tle: tuple[str, str, str] | None = None
    if isinstance(raw_tle, dict) and "line1" in raw_tle and "line2" in raw_tle:
        tri_tle = (
            str(raw_tle.get("name") or raw_tle.get("object_name") or "LIVE-TLE"),
            str(raw_tle["line1"]).strip(),
            str(raw_tle["line2"]).strip(),
        )
    elif isinstance(raw_tle, str):
        tri_tle = _parse_tle_text_block(raw_tle)

    if latest_grp == "tle" and tri_tle is not None:
        parsed = parse_tle_elements(tri_tle[1], tri_tle[2], name=tri_tle[0])
        if parsed is not None:
            return {"source_type": "tle", "name": parsed["name"], "tle": parsed}

    raw_oem = st.session_state.get("live_orekit_oem_raw")
    if isinstance(raw_oem, str) and "META_STOP" in raw_oem:
        oem = parse_oem_ephemeris(raw_oem)
        if oem is not None:
            return {"source_type": "oem", "name": oem["name"], "oem": oem}

    raw_omm = st.session_state.get("live_orekit_omm_raw")
    if isinstance(raw_omm, str) and raw_omm.strip().startswith(("{", "[")):
        try:
            obj = json.loads(raw_omm)
            rec = obj[0] if isinstance(obj, list) and obj else obj
            if isinstance(rec, dict) and "MEAN_MOTION" in rec:
                return _descriptor_from_omm(rec)
        except json.JSONDecodeError:
            raw_omm = None

    if tri_tle is not None:
        parsed = parse_tle_elements(tri_tle[1], tri_tle[2], name=tri_tle[0])
        if parsed is not None:
            return {"source_type": "tle", "name": parsed["name"], "tle": parsed}

    return _resolve_live_descriptor("ISS Live (25544)", "25544", force_refresh=False)


def _eval_descriptor_vec(
    desc: dict[str, Any],
    dt_u: datetime,
    satrec: Any | None,
) -> tuple[np.ndarray, np.ndarray, str, bool]:
    """Return (r_vec_km, v_vec_kms, model_label, is_already_ecef) at dt_u."""
    stype = desc["source_type"]
    if satrec is not None:
        jd, fr = datetime_to_jd_fr(dt_u)
        err, rt, vt = satrec.sgp4(jd, fr)
        if err == 0:
            lbl = "SGP4 Live" if stype == "tle" else "OMM-SGP4 Live"
            return np.asarray(rt, dtype=float), np.asarray(vt, dtype=float), lbl, False
        tle = desc["tle"]
        dt_ep = (dt_u - tle["epoch_utc"]).total_seconds()
        r_v, v_v = propagate_j2_secular_elements(
            tle["a_km"],
            tle["ecc"],
            tle["inc_rad"],
            tle["raan_rad"],
            tle["argp_rad"],
            tle["mean_anom_rad"],
            dt_ep,
            enable_j2=True,
        )
        return r_v, v_v, "J2 Fallback", False

    if stype in {"tle", "omm"}:
        tle = desc["tle"]
        dt_ep = (dt_u - tle["epoch_utc"]).total_seconds()
        r_v, v_v = propagate_j2_secular_elements(
            tle["a_km"],
            tle["ecc"],
            tle["inc_rad"],
            tle["raan_rad"],
            tle["argp_rad"],
            tle["mean_anom_rad"],
            dt_ep,
            enable_j2=True,
        )
        return r_v, v_v, "J2 Live", False

    r_v, v_v, lbl = eval_oem_at(desc["oem"], dt_u)
    is_ecef = bool(desc["oem"].get("is_ecef", False)) and "J2" not in lbl
    return r_v, v_v, lbl, is_ecef


def sample_live_trajectory(
    desc: dict[str, Any],
    center_utc: datetime,
    *,
    past_s: float | None = None,
    future_s: float | None = None,
    step_s: float | None = None,
) -> dict[str, Any]:
    """Sample full-orbit ECEF ground track AND closed 3D inertial orbital ring."""
    stype = desc["source_type"]
    satrec = None
    if _HAS_SGP4 and Satrec is not None:
        if stype == "tle":
            satrec = Satrec.twoline2rv(
                desc["tle"]["line1"], desc["tle"]["line2"], WGS72
            )
        elif stype == "omm" and _sgp4_omm is not None:
            try:
                sr = Satrec()
                _sgp4_omm.initialize(sr, desc["omm_rec"])
                satrec = sr
            except (KeyError, TypeError, ValueError, RuntimeError):
                satrec = None

    if stype in {"tle", "omm"}:
        period_s = float(desc["tle"]["period_s"])
    elif stype == "oem":
        first_row = desc["oem"]["rows"][0]
        period_s = orbital_period_s(first_row[1], first_row[2])
    else:
        period_s = 5575.0

    # Adaptive window: ALWAYS covers at least 1.15 full orbits for LEO, MEO, and GEO!
    eff_past_s = float(past_s) if past_s is not None else max(2700.0, 0.52 * period_s)
    eff_future_s = (
        float(future_s) if future_s is not None else max(6000.0, 0.63 * period_s)
    )
    total_s = eff_past_s + eff_future_s
    if step_s is not None:
        n_steps = max(2, math.ceil(total_s / float(step_s)))
    else:
        n_steps = _TRACK_SAMPLES
    actual_step_s = total_s / n_steps

    t0_s = center_utc.timestamp() - eff_past_s
    pts: list[list[float]] = []
    model_lbl = "SGP4" if satrec is not None else "J2"
    speed_ref_kms = 7.66
    max_r_re = 1.10

    for i in range(n_steps + 1):
        t_cur = t0_s + i * actual_step_s
        dt_u = datetime.fromtimestamp(t_cur, tz=timezone.utc)
        theta = gmst_rad(dt_u)
        r_vec, v_vec, model_lbl, is_ecef = _eval_descriptor_vec(desc, dt_u, satrec)

        if is_ecef:
            r_ecef = r_vec
            v_ecef = v_vec
        else:
            r_ecef = rotate_z_teme_to_ecef(r_vec, theta)
            v_ecef = eci_vel_to_ecef_vel(r_ecef, v_vec, theta)

        r_mag_re = float(np.linalg.norm(r_ecef)) / RE_KM
        max_r_re = max(max_r_re, r_mag_re)
        if i == round(eff_past_s / actual_step_s):
            speed_ref_kms = float(np.linalg.norm(v_vec))
        pts.append(
            [
                round(float(r_ecef[0]), 4),
                round(float(r_ecef[1]), 4),
                round(float(r_ecef[2]), 4),
                round(float(v_ecef[0]), 6),
                round(float(v_ecef[1]), 6),
                round(float(v_ecef[2]), 6),
                round(float(np.linalg.norm(v_vec)), 5),
            ]
        )

    # Closed 360-degree 3D inertial orbital ring frozen at center_utc GMST
    center_ms = center_utc.timestamp() * 1000.0
    theta_center = gmst_rad(center_utc)
    ring_pts: list[list[float]] = []
    ring_step_s = period_s / _RING_SAMPLES
    for k in range(_RING_SAMPLES + 1):
        dt_r = center_utc + timedelta(seconds=k * ring_step_s)
        r_vec, _v_vec, _lbl, is_ecef = _eval_descriptor_vec(desc, dt_r, satrec)
        if is_ecef:
            d_th = gmst_rad(dt_r) - theta_center
            r_ring = rotate_z_teme_to_ecef(r_vec, -d_th)
        else:
            r_ring = rotate_z_teme_to_ecef(r_vec, theta_center)
        ring_pts.append(
            [
                round(float(r_ring[0]), 2),
                round(float(r_ring[1]), 2),
                round(float(r_ring[2]), 2),
            ]
        )

    return {
        "name": str(desc["name"]),
        "model": model_lbl,
        "t0_ms": round(t0_s * 1000.0, 1),
        "center_ms": round(center_ms, 1),
        "step_ms": round(actual_step_s * 1000.0, 1),
        "period_min": round(period_s / 60.0, 2),
        "speed_kms_ref": round(speed_ref_kms, 3),
        "max_r_re": round(max_r_re, 3),
        "pts": pts,
        "ring_pts": ring_pts,
    }


@functools.lru_cache(maxsize=1)
def _load_earth_texture_data_uri() -> str:
    """Reuse existing local Blue Marble / Earth texture if present, else generate crisp high-contrast map."""
    keywords = (
        "blue_marble",
        "bluemarble",
        "marble",
        "earth",
        "world",
        "globe",
        "equirect",
    )
    for folder in (_ROOT / "assets", _ROOT / "data"):
        if not folder.is_dir():
            continue
        for fp in sorted(folder.rglob("*")):
            if fp.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                continue
            name_low = fp.name.lower()
            if not any(kw in name_low for kw in keywords):
                continue
            try:
                with Image.open(fp) as im:
                    w, h = im.size
                    ratio = w / max(1, h)
                    if w >= 400 and 1.8 <= ratio <= 2.2:
                        conv = im.convert("RGB").resize(
                            (1024, 512), resample=Image.Resampling.LANCZOS
                        )
                        buf = io.BytesIO()
                        conv.save(buf, format="JPEG", quality=84, optimize=True)
                        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                        return f"data:image/jpeg;base64,{b64}"
            except OSError:
                continue

    w, h = 1024, 512
    lat_frac = np.abs(np.linspace(1.0, -1.0, h))[:, None]
    arr = np.empty((h, w, 3), dtype=np.uint8)
    arr[..., 0] = np.clip(12.0 + 8.0 * (1.0 - lat_frac), 0, 255).astype(np.uint8)
    arr[..., 1] = np.clip(48.0 + 28.0 * (1.0 - lat_frac), 0, 255).astype(np.uint8)
    arr[..., 2] = np.clip(92.0 + 42.0 * (1.0 - lat_frac), 0, 255).astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    dr = ImageDraw.Draw(img)
    for lon in range(-150, 180, 30):
        x = (lon + 180.0) / 360.0 * w
        dr.line([(x, 0), (x, h)], fill=(30, 76, 118), width=1)
    for lat in range(-60, 90, 30):
        y = (90.0 - lat) / 180.0 * h
        dr.line([(0, y), (w, y)], fill=(30, 76, 118), width=1)
    for poly in _FALLBACK_LAND_POLYGONS:
        xy = [
            ((lon + 180.0) / 360.0 * w, (90.0 - lat) / 180.0 * h) for lon, lat in poly
        ]
        dr.polygon(xy, fill=(44, 114, 122), outline=(104, 214, 245))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=86, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def build_live_tracker_html(traj: dict[str, Any], tex_uri: str) -> str:
    """Build self-contained zero-flicker 2D Canvas + 3D WebGL real-time tracker HTML."""
    traj_json = json.dumps(traj, separators=(",", ":"))
    tex_json = json.dumps(tex_uri)
    land_json = json.dumps(_FALLBACK_LAND_POLYGONS, separators=(",", ":"))

    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        "<style>"
        "*{box-sizing:border-box;margin:0;padding:0;}"
        "html,body{width:100%;height:100%;background:#060d1b;color:#f1f5f9;"
        "font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;overflow:hidden;}"
        ".bar{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px;"
        "padding:6px 12px;margin:0 2px 8px 2px;border-radius:10px;"
        "background:linear-gradient(180deg,rgba(14,28,52,0.96),rgba(8,17,34,0.96));"
        "border:1px solid #1e3a5f;font-size:11.5px;}"
        ".bname{display:flex;align-items:center;gap:7px;font-weight:800;color:#ffffff;letter-spacing:0.03em;}"
        ".dot{width:8px;height:8px;border-radius:50%;background:#22c55e;"
        "box-shadow:0 0 8px #22c55e;animation:pulse 1.5s infinite;flex-shrink:0;}"
        "@keyframes pulse{0%,100%{opacity:1;transform:scale(1);}50%{opacity:0.45;transform:scale(0.85);}}"
        ".bstats{display:flex;align-items:center;gap:14px;flex-wrap:wrap;}"
        ".st{display:flex;align-items:baseline;gap:4px;}"
        ".sk{font-size:9.5px;color:#94a3b8;font-weight:700;letter-spacing:0.05em;}"
        ".sv{font-size:11.5px;color:#e2e8f0;font-weight:700;font-variant-numeric:tabular-nums;}"
        ".smod{color:#38bdf8;font-size:10.5px;font-weight:700;}"
        ".wrap{display:flex;gap:10px;width:100%;height:426px;padding:0 2px;}"
        ".card{position:relative;border-radius:12px;overflow:hidden;background:#071426;"
        "border:1px solid #1e3a5f;box-shadow:0 8px 24px rgba(0,0,0,0.45);}"
        ".c2d{flex:1.28;min-width:0;}"
        ".c3d{flex:1.0;min-width:0;cursor:grab;}"
        ".c3d:active{cursor:grabbing;}"
        "canvas{display:block;width:100%;height:100%;}"
        ".ov{position:absolute;inset:0;pointer-events:none;}"
        ".hdr{position:absolute;top:10px;left:12px;display:flex;align-items:center;gap:6px;"
        "padding:3px 9px;border-radius:999px;background:rgba(6,13,27,0.78);"
        "border:1px solid rgba(56,189,248,0.35);font-size:10.5px;font-weight:700;letter-spacing:0.06em;}"
        ".vbtns{position:absolute;top:10px;right:10px;display:flex;gap:4px;z-index:4;}"
        ".vb{padding:3px 9px;border-radius:999px;border:1px solid rgba(56,189,248,0.35);"
        "background:rgba(6,13,27,0.78);color:#cbd5e1;font-size:10px;font-weight:700;cursor:pointer;}"
        ".vb.on{background:#0284c7;color:#ffffff;border-color:#38bdf8;}"
        ".hint{position:absolute;bottom:8px;left:10px;font-size:10px;color:rgba(203,213,225,0.74);"
        "background:rgba(6,13,27,0.58);padding:2px 7px;border-radius:6px;}"
        ".warn{position:absolute;bottom:8px;right:10px;font-size:10px;color:#fbbf24;"
        "background:rgba(6,13,27,0.85);padding:3px 8px;border-radius:6px;display:none;}"
        "</style></head><body>"
        "<div class='bar'>"
        "  <div class='bname'><span class='dot'></span><span id='h_name'>--</span><span class='smod' id='h_mod'>--</span></div>"
        "  <div class='bstats'>"
        "    <span class='st'><span class='sk'>LAT</span><span class='sv' id='h_lat'>--</span></span>"
        "    <span class='st'><span class='sk'>LON</span><span class='sv' id='h_lon'>--</span></span>"
        "    <span class='st'><span class='sk'>ALT</span><span class='sv' id='h_alt'>--</span></span>"
        "    <span class='st'><span class='sk'>VEL</span><span class='sv' id='h_vel'>--</span></span>"
        "    <span class='st'><span class='sk'>PERIOD</span><span class='sv' id='h_per'>--</span></span>"
        "    <span class='st'><span class='sk'>UTC</span><span class='sv' style='color:#38bdf8' id='h_utc'>--:--:--Z</span></span>"
        "  </div>"
        "</div>"
        "<div class='wrap'>"
        "  <div class='card c2d'>"
        "    <canvas id='cv2d'></canvas>"
        "    <div class='hdr'><span class='dot'></span><span>2D LIVE</span></div>"
        "    <div class='warn' id='w_exp'>Window expired - click Refresh Live</div>"
        "  </div>"
        "  <div class='card c3d' id='box3d'>"
        "    <canvas id='gl3d'></canvas>"
        "    <canvas id='ov3d' class='ov'></canvas>"
        "    <div class='hdr'><span class='dot'></span><span>3D LIVE</span></div>"
        "    <div class='vbtns'>"
        "      <button class='vb on' id='btn_orb'>Orbit</button>"
        "      <button class='vb' id='btn_glb'>Globe</button>"
        "    </div>"
        "    <div class='hint'>Drag to rotate · Scroll to zoom</div>"
        "  </div>"
        "</div>"
        "<script>"
        "const TRAJ=" + traj_json + ";"
        "const TEX_URI=" + tex_json + ";"
        "const LAND=" + land_json + ";"
        "const RE=6378.137,F_W=1/298.257223563,E2=F_W*(2-F_W),OMEGA_E=7.292115e-5;"
        "const cv2=document.getElementById('cv2d'),ctx2=cv2.getContext('2d');"
        "const glc=document.getElementById('gl3d'),ov3=document.getElementById('ov3d'),ctx3=ov3.getContext('2d');"
        "document.getElementById('h_name').textContent=TRAJ.name;"
        "document.getElementById('h_per').textContent=TRAJ.period_min.toFixed(2)+' min';"
        "document.getElementById('h_mod').textContent='('+TRAJ.model+')';"
        "let gl=null,glOk=false,uR,uU,uF,uRad,uRes,uSun,uHasTex,uTex,glTex=null;"
        "const img=new Image();let imgReady=false,texUploaded=false;"
        "function uploadTex(){if(imgReady&&gl&&glOk&&glTex&&!texUploaded){"
        "  gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,glTex);"
        "  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL,false);"
        "  gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,img);"
        "  gl.uniform1i(uTex,0);texUploaded=true;}}"
        "img.onload=()=>{imgReady=true;uploadTex();};"
        "img.src=TEX_URI;"
        "function ecefToGeo(x,y,z){"
        "  const lon=Math.atan2(y,x)*180/Math.PI,p=Math.hypot(x,y);"
        "  if(p<1e-6)return{lat:z>=0?90:-90,lon:0,alt:Math.abs(z)-RE*(1-F_W)};"
        "  let lat=Math.atan2(z,p*(1-E2)),alt=0;"
        "  for(let i=0;i<6;i++){const sl=Math.sin(lat),N=RE/Math.sqrt(1-E2*sl*sl);"
        "    alt=p/Math.max(1e-9,Math.cos(lat))-N;"
        "    lat=Math.atan2(z,p*(1-E2*(N/Math.max(1e-9,N+alt))));}"
        "  return{lat:lat*180/Math.PI,lon:lon,alt:alt};"
        "}"
        "function subsolar(ms){"
        "  const d=ms/86400000+2440587.5-2451545;"
        "  const g=((357.529+0.98560028*d)%360)*Math.PI/180;"
        "  const q=(280.459+0.98564736*d)%360;"
        "  const lam=((q+1.915*Math.sin(g)+0.02*Math.sin(2*g))%360)*Math.PI/180;"
        "  const eps=(23.439-0.00000036*d)*Math.PI/180;"
        "  const ra=Math.atan2(Math.cos(eps)*Math.sin(lam),Math.cos(lam));"
        "  const dec=Math.asin(Math.sin(eps)*Math.sin(lam));"
        "  const gmst=((280.46061837+360.98564736629*d)%360)*Math.PI/180;"
        "  let lon=(ra-gmst)*180/Math.PI;lon=((lon+180)%360+360)%360-180;"
        "  return{lat:dec*180/Math.PI,lon:lon};"
        "}"
        "function sampleAt(ms){"
        "  const pts=TRAJ.pts,step=TRAJ.step_ms,dt_s=step/1000,maxI=pts.length-1;"
        "  let idx=(ms-TRAJ.t0_ms)/step,expired=false;"
        "  if(idx<0){idx=0;expired=true;}else if(idx>=maxI){idx=maxI-1e-6;expired=true;}"
        "  const i=Math.floor(idx),u=idx-i,u2=u*u,u3=u2*u;"
        "  const p0=pts[i],p1=pts[Math.min(maxI,i+1)];"
        "  const h00=2*u3-3*u2+1,h10=u3-2*u2+u,h01=-2*u3+3*u2,h11=u3-u2;"
        "  const x=h00*p0[0]+h10*dt_s*p0[3]+h01*p1[0]+h11*dt_s*p1[3];"
        "  const y=h00*p0[1]+h10*dt_s*p0[4]+h01*p1[1]+h11*dt_s*p1[4];"
        "  const z=h00*p0[2]+h10*dt_s*p0[5]+h01*p1[2]+h11*dt_s*p1[5];"
        "  const spd=p0[6]+(p1[6]-p0[6])*u;"
        "  return{x,y,z,spd,expired,geo:ecefToGeo(x,y,z)};"
        "}"
        "function footprintPts(latD,lonD,altK,n=72){"
        "  const rho=Math.acos(Math.max(-1,Math.min(1,RE/(RE+Math.max(40,altK)))));"
        "  const p1=latD*Math.PI/180,l1=lonD*Math.PI/180,out=[];"
        "  for(let k=0;k<=n;k++){const az=k*2*Math.PI/n;"
        "    const sp2=Math.sin(p1)*Math.cos(rho)+Math.cos(p1)*Math.sin(rho)*Math.cos(az);"
        "    const p2=Math.asin(Math.max(-1,Math.min(1,sp2)));"
        "    const l2=l1+Math.atan2(Math.sin(az)*Math.sin(rho)*Math.cos(p1),Math.cos(rho)-Math.sin(p1)*Math.sin(p2));"
        "    out.push([p2*180/Math.PI,(((l2*180/Math.PI+180)%360)+360)%360-180]);}"
        "  return out;"
        "}"
        "function resizeAll(){"
        "  const dpr=Math.min(window.devicePixelRatio||1,2);"
        "  for(const c of [cv2,glc,ov3]){"
        "    const r=c.getBoundingClientRect();"
        "    const nw=Math.max(100,Math.round(r.width*dpr)),nh=Math.max(100,Math.round(r.height*dpr));"
        "    if(c.width!==nw||c.height!==nh){c.width=nw;c.height=nh;}"
        "  }"
        "}"
        "window.addEventListener('resize',resizeAll);"
        "const geos=TRAJ.pts.map(p=>({g:ecefToGeo(p[0],p[1],p[2])}));"
        "const ringBase=TRAJ.ring_pts||[];"
        "try{gl=glc.getContext('webgl',{alpha:false,antialias:true});}catch(_e){gl=null;}"
        "if(gl){"
        "  const vs='attribute vec2 a;void main(){gl_Position=vec4(a,0.,1.);}';"
        "  const fs='precision highp float;uniform vec2 uRes;uniform float uRad;uniform vec3 uR,uU,uF,uSun;uniform sampler2D uTex;uniform float uHasTex;'"
        "    +'void main(){vec2 p=(gl_FragCoord.xy-0.5*uRes)/uRad;float r2=dot(p,p);'"
        "    +'vec3 bg=vec3(0.024,0.051,0.106);'"
        "    +'if(r2>1.0){float d=sqrt(r2)-1.0;float halo=exp(-d*12.0)*0.42;vec3 col=mix(bg,vec3(0.20,0.70,1.0),halo);gl_FragColor=vec4(col,1.0);return;}'"
        "    +'float sz=sqrt(max(0.0,1.0-r2));vec3 N=normalize(p.x*uR+p.y*uU+sz*uF);'"
        "    +'float lat=asin(clamp(N.z,-1.0,1.0));float lon=atan(N.y,N.x);'"
        "    +'vec2 uv=vec2(lon/6.283185307+0.5,0.5-lat/3.141592654);'"
        "    +'vec3 tex=uHasTex>0.5?texture2D(uTex,uv).rgb:vec3(0.09,0.28,0.48);'"
        "    +'float ndl=dot(N,uSun);float light=smoothstep(-0.22,0.25,ndl)*0.44+0.62;'"
        "    +'float rim=pow(1.0-sz,2.8)*0.55;'"
        "    +'vec3 col=tex*light+vec3(0.22,0.74,1.0)*rim;'"
        "    +'gl_FragColor=vec4(min(col,vec3(1.0)),1.0);}';"
        "  function mk(t,s){const sh=gl.createShader(t);gl.shaderSource(sh,s);gl.compileShader(sh);return gl.getShaderParameter(sh,gl.COMPILE_STATUS)?sh:null;}"
        "  const vsh=mk(gl.VERTEX_SHADER,vs),fsh=mk(gl.FRAGMENT_SHADER,fs);"
        "  if(vsh&&fsh){"
        "    const pg=gl.createProgram();gl.attachShader(pg,vsh);gl.attachShader(pg,fsh);gl.linkProgram(pg);"
        "    if(gl.getProgramParameter(pg,gl.LINK_STATUS)){"
        "      gl.useProgram(pg);glOk=true;"
        "      const buf=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,buf);"
        "      gl.bufferData(gl.ARRAY_BUFFER,new Float32Array([-1,-1,1,-1,-1,1,1,1]),gl.STATIC_DRAW);"
        "      const loc=gl.getAttribLocation(pg,'a');gl.enableVertexAttribArray(loc);gl.vertexAttribPointer(loc,2,gl.FLOAT,false,0,0);"
        "      uR=gl.getUniformLocation(pg,'uR');uU=gl.getUniformLocation(pg,'uU');uF=gl.getUniformLocation(pg,'uF');"
        "      uRad=gl.getUniformLocation(pg,'uRad');uRes=gl.getUniformLocation(pg,'uRes');uSun=gl.getUniformLocation(pg,'uSun');"
        "      uHasTex=gl.getUniformLocation(pg,'uHasTex');uTex=gl.getUniformLocation(pg,'uTex');"
        "      glTex=gl.createTexture();gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,glTex);"
        "      gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.REPEAT);"
        "      gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);"
        "      gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR);"
        "      gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.LINEAR);"
        "      uploadTex();"
        "    }"
        "  }"
        "}"
        "const initS=sampleAt(Date.now());"
        "const maxR=Math.max(1.12,TRAJ.max_r_re||1.12);"
        "let camLat=initS.geo.lat*0.65,camLon=initS.geo.lon,zoom=1.0,viewMode='orbit',dragging=false,lx=0,ly=0;"
        "const bOrb=document.getElementById('btn_orb'),bGlb=document.getElementById('btn_glb');"
        "function setView(m){viewMode=m;zoom=1.0;bOrb.classList.toggle('on',m==='orbit');bGlb.classList.toggle('on',m==='globe');}"
        "bOrb.onclick=()=>setView('orbit');bGlb.onclick=()=>setView('globe');"
        "const box3=document.getElementById('box3d');"
        "box3.addEventListener('pointerdown',e=>{if(e.target.tagName==='BUTTON')return;dragging=true;lx=e.clientX;ly=e.clientY;box3.setPointerCapture(e.pointerId);});"
        "box3.addEventListener('pointermove',e=>{if(!dragging)return;const dx=e.clientX-lx,dy=e.clientY-ly;lx=e.clientX;ly=e.clientY;"
        "  camLon-=dx*0.42;camLat=Math.max(-85,Math.min(85,camLat+dy*0.42));});"
        "box3.addEventListener('pointerup',()=>{dragging=false;});"
        "box3.addEventListener('wheel',e=>{e.preventDefault();zoom=Math.max(0.45,Math.min(6.0,zoom*(e.deltaY>0?0.90:1.11)));},{passive:false});"
        "function drawSatIcon(ctx,x,y,col){"
        "  ctx.save();ctx.translate(x,y);"
        "  const g=ctx.createRadialGradient(0,0,2,0,0,18);g.addColorStop(0,'rgba(245,158,11,0.78)');g.addColorStop(1,'rgba(245,158,11,0)');"
        "  ctx.fillStyle=g;ctx.beginPath();ctx.arc(0,0,18,0,Math.PI*2);ctx.fill();"
        "  ctx.rotate(-0.45);ctx.fillStyle='#38bdf8';ctx.strokeStyle='#e0f2fe';ctx.lineWidth=1;"
        "  ctx.fillRect(-13,-3.5,8,7);ctx.strokeRect(-13,-3.5,8,7);"
        "  ctx.fillRect(5,-3.5,8,7);ctx.strokeRect(5,-3.5,8,7);"
        "  ctx.fillStyle=col;ctx.strokeStyle='#fff';ctx.fillRect(-4,-4.5,8,9);ctx.strokeRect(-4,-4.5,8,9);"
        "  ctx.restore();"
        "}"
        "function draw2D(ms,cur,sun){"
        "  const w=cv2.width,h=cv2.height,dpr=Math.min(window.devicePixelRatio||1,2);"
        "  ctx2.clearRect(0,0,w,h);"
        "  if(imgReady){ctx2.drawImage(img,0,0,w,h);}else{ctx2.fillStyle='#0c3058';ctx2.fillRect(0,0,w,h);}"
        "  const sLatR=sun.lat*Math.PI/180,sLonR=sun.lon*Math.PI/180;"
        "  const sx=Math.cos(sLatR)*Math.cos(sLonR),sy=Math.cos(sLatR)*Math.sin(sLonR),sz=Math.sin(sLatR);"
        "  ctx2.save();ctx2.fillStyle='rgba(2,8,22,0.34)';ctx2.beginPath();"
        "  const nightNorth=sun.lat<0;let first=true;"
        "  for(let px=0;px<=w;px+=Math.max(4,Math.round(w/120))){"
        "    const lo=((px/w)*360-180)*Math.PI/180;"
        "    const num=-(sx*Math.cos(lo)+sy*Math.sin(lo));"
        "    const tLat=Math.atan2(num,sz)*180/Math.PI;"
        "    const py=(90-tLat)/180*h;"
        "    if(first){ctx2.moveTo(px,py);first=false;}else{ctx2.lineTo(px,py);}}"
        "  ctx2.lineTo(w,nightNorth?0:h);ctx2.lineTo(0,nightNorth?0:h);ctx2.closePath();ctx2.fill();ctx2.restore();"
        "  const sunX=(sun.lon+180)/360*w,sunY=(90-sun.lat)/180*h;"
        "  const sg=ctx2.createRadialGradient(sunX,sunY,1,sunX,sunY,14*dpr);"
        "  sg.addColorStop(0,'rgba(253,224,71,0.95)');sg.addColorStop(1,'rgba(253,224,71,0)');"
        "  ctx2.fillStyle=sg;ctx2.beginPath();ctx2.arc(sunX,sunY,14*dpr,0,Math.PI*2);ctx2.fill();"
        "  const fp=footprintPts(cur.geo.lat,cur.geo.lon,cur.geo.alt,72);"
        "  ctx2.save();ctx2.strokeStyle='rgba(34,211,238,0.88)';ctx2.fillStyle='rgba(34,211,238,0.12)';ctx2.lineWidth=1.5*dpr;"
        "  ctx2.beginPath();for(let k=0;k<fp.length;k++){const fx=(fp[k][1]+180)/360*w,fy=(90-fp[k][0])/180*h;"
        "    if(k===0||Math.abs(fp[k][1]-fp[k-1][1])>180)ctx2.moveTo(fx,fy);else ctx2.lineTo(fx,fy);}ctx2.stroke();ctx2.restore();"
        "  const curIdx=(ms-TRAJ.t0_ms)/TRAJ.step_ms;"
        "  function strokeArc(i0,i1,col,dash){ctx2.save();ctx2.strokeStyle=col;ctx2.lineWidth=2.2*dpr;ctx2.setLineDash(dash);"
        "    ctx2.beginPath();let started=false;for(let k=Math.max(0,i0);k<=Math.min(geos.length-1,i1);k++){"
        "      const gx=(geos[k].g.lon+180)/360*w,gy=(90-geos[k].g.lat)/180*h;"
        "      if(!started||Math.abs(geos[k].g.lon-geos[k-1].g.lon)>180){ctx2.moveTo(gx,gy);started=true;}else ctx2.lineTo(gx,gy);}"
        "    ctx2.stroke();ctx2.restore();}"
        "  strokeArc(0,Math.floor(curIdx),'#38bdf8',[]);"
        "  strokeArc(Math.floor(curIdx),geos.length-1,'rgba(125,211,252,0.88)',[6*dpr,5*dpr]);"
        "  const satX=(cur.geo.lon+180)/360*w,satY=(90-cur.geo.lat)/180*h;"
        "  drawSatIcon(ctx2,satX,satY,'#f59e0b');"
        "}"
        "function draw3D(ms,cur,sun){"
        "  const w=ov3.width,h=ov3.height,dpr=Math.min(window.devicePixelRatio||1,2);"
        "  const isOrbit=(viewMode==='orbit');"
        "  const baseScale=(isOrbit&&maxR>1.35)?(0.42/maxR):0.36;"
        "  const rad=Math.min(w,h)*baseScale*zoom;"
        "  const cl=camLat*Math.PI/180,cn=camLon*Math.PI/180;"
        "  const R=[-Math.sin(cn),Math.cos(cn),0];"
        "  const U=[-Math.sin(cl)*Math.cos(cn),-Math.sin(cl)*Math.sin(cn),Math.cos(cl)];"
        "  const F=[Math.cos(cl)*Math.cos(cn),Math.cos(cl)*Math.sin(cn),Math.sin(cl)];"
        "  const sL=sun.lat*Math.PI/180,sN=sun.lon*Math.PI/180;"
        "  const sunV=[Math.cos(sL)*Math.cos(sN),Math.cos(sL)*Math.sin(sN),Math.sin(sL)];"
        "  if(gl&&glOk){"
        "    uploadTex();gl.viewport(0,0,glc.width,glc.height);"
        "    gl.uniform2f(uRes,glc.width,glc.height);gl.uniform1f(uRad,rad);"
        "    gl.uniform3f(uR,R[0],R[1],R[2]);gl.uniform3f(uU,U[0],U[1],U[2]);gl.uniform3f(uF,F[0],F[1],F[2]);"
        "    gl.uniform3f(uSun,sunV[0],sunV[1],sunV[2]);gl.uniform1f(uHasTex,imgReady?1.0:0.0);"
        "    gl.drawArrays(gl.TRIANGLE_STRIP,0,4);"
        "  }"
        "  ctx3.clearRect(0,0,w,h);"
        "  function proj(x,y,z){const px=x/RE,py=y/RE,pz=z/RE;"
        "    const sx=px*R[0]+py*R[1]+pz*R[2],sy=px*U[0]+py*U[1]+pz*U[2],sz=px*F[0]+py*F[1]+pz*F[2];"
        "    return{x:w/2+sx*rad,y:h/2-sy*rad,occ:(sz<0&&sx*sx+sy*sy<1.0),sz};}"
        "  if(!glOk){"
        "    ctx3.fillStyle='#060d1b';ctx3.fillRect(0,0,w,h);"
        "    const eg=ctx3.createRadialGradient(w/2-rad*0.28,h/2-rad*0.28,rad*0.1,w/2,h/2,rad);"
        "    eg.addColorStop(0,'#1b5c96');eg.addColorStop(1,'#092542');"
        "    ctx3.fillStyle=eg;ctx3.beginPath();ctx3.arc(w/2,h/2,rad,0,Math.PI*2);ctx3.fill();"
        "    ctx3.strokeStyle='rgba(104,214,245,0.75)';ctx3.lineWidth=1.1*dpr;"
        "    for(const poly of LAND){ctx3.beginPath();let a=false;for(const pt of poly){"
        "      const la=pt[1]*Math.PI/180,lo=pt[0]*Math.PI/180;"
        "      const p=proj(RE*Math.cos(la)*Math.cos(lo),RE*Math.cos(la)*Math.sin(lo),RE*Math.sin(la));"
        "      if(p.sz>=0){if(!a){ctx3.moveTo(p.x,p.y);a=true;}else ctx3.lineTo(p.x,p.y);}else a=false;}ctx3.stroke();}"
        "  }"
        "  ctx3.save();ctx3.strokeStyle='rgba(148,163,184,0.28)';ctx3.lineWidth=1.0*dpr;ctx3.beginPath();let eAct=false;"
        "  for(let deg=0;deg<=360;deg+=6){const a=deg*Math.PI/180,p=proj(RE*1.003*Math.cos(a),RE*1.003*Math.sin(a),0);"
        "    if(p.sz>=0){if(!eAct){ctx3.moveTo(p.x,p.y);eAct=true;}else ctx3.lineTo(p.x,p.y);}else eAct=false;}ctx3.stroke();ctx3.restore();"
        "  const dTh=OMEGA_E*((ms-(TRAJ.center_ms||TRAJ.t0_ms))/1000),cT=Math.cos(dTh),sT=Math.sin(dTh);"
        "  const ringWorld=ringBase.map(q=>[cT*q[0]+sT*q[1],-sT*q[0]+cT*q[1],q[2]]);"
        "  function strokeRing(wantOcc,col,lw){ctx3.save();ctx3.strokeStyle=col;ctx3.lineWidth=lw*dpr;ctx3.beginPath();let act=false;"
        "    for(let k=0;k<ringWorld.length;k++){const p=proj(ringWorld[k][0],ringWorld[k][1],ringWorld[k][2]);"
        "      if(p.occ===wantOcc){if(!act){ctx3.moveTo(p.x,p.y);act=true;}else ctx3.lineTo(p.x,p.y);}else{act=false;}}"
        "    ctx3.stroke();ctx3.restore();}"
        "  strokeRing(true,'rgba(56,189,248,0.26)',1.5);"
        "  strokeRing(false,'#38bdf8',2.4);"
        "  const fp=footprintPts(cur.geo.lat,cur.geo.lon,cur.geo.alt,64);"
        "  const isHigh=cur.geo.alt>3000;"
        "  ctx3.save();ctx3.strokeStyle=isHigh?'rgba(34,211,238,0.45)':'rgba(34,211,238,0.88)';"
        "  ctx3.lineWidth=(isHigh?1.1:1.5)*dpr;ctx3.setLineDash(isHigh?[4*dpr,4*dpr]:[]);ctx3.beginPath();let fAct=false;"
        "  for(let k=0;k<fp.length;k++){const la=fp[k][0]*Math.PI/180,lo=fp[k][1]*Math.PI/180;"
        "    const p=proj(RE*1.006*Math.cos(la)*Math.cos(lo),RE*1.006*Math.cos(la)*Math.sin(lo),RE*1.006*Math.sin(la));"
        "    if(!p.occ){if(!fAct){ctx3.moveTo(p.x,p.y);fAct=true;}else ctx3.lineTo(p.x,p.y);}else fAct=false;}"
        "  ctx3.stroke();ctx3.restore();"
        "  const rMag=Math.hypot(cur.x,cur.y,cur.z),nad=proj(cur.x*RE/rMag,cur.y*RE/rMag,cur.z*RE/rMag),sat=proj(cur.x,cur.y,cur.z);"
        "  if(!sat.occ){ctx3.save();ctx3.strokeStyle='rgba(245,158,11,0.88)';ctx3.lineWidth=1.8*dpr;ctx3.setLineDash([3*dpr,3*dpr]);"
        "    ctx3.beginPath();ctx3.moveTo(nad.x,nad.y);ctx3.lineTo(sat.x,sat.y);ctx3.stroke();ctx3.restore();"
        "    ctx3.fillStyle='#fbbf24';ctx3.beginPath();ctx3.arc(nad.x,nad.y,2.8*dpr,0,Math.PI*2);ctx3.fill();"
        "    drawSatIcon(ctx3,sat.x,sat.y,'#f59e0b');}"
        "  else{ctx3.save();ctx3.globalAlpha=0.35;drawSatIcon(ctx3,sat.x,sat.y,'#f59e0b');ctx3.restore();}"
        "}"
        "function frame(){"
        "  resizeAll();"
        "  const ms=Date.now(),cur=sampleAt(ms),sun=subsolar(ms);"
        "  const dt=new Date(ms);"
        "  document.getElementById('h_lat').textContent=(cur.geo.lat>=0?'+':'')+cur.geo.lat.toFixed(4)+'°';"
        "  document.getElementById('h_lon').textContent=(cur.geo.lon>=0?'+':'')+cur.geo.lon.toFixed(4)+'°';"
        "  document.getElementById('h_alt').textContent=cur.geo.alt.toFixed(1)+' km';"
        "  document.getElementById('h_vel').textContent=Math.round(cur.spd*3600).toLocaleString()+' km/h';"
        "  document.getElementById('h_utc').textContent=dt.toISOString().slice(11,19)+'Z';"
        "  document.getElementById('w_exp').style.display=cur.expired?'block':'none';"
        "  draw2D(ms,cur,sun);draw3D(ms,cur,sun);"
        "}"
        "frame();setInterval(frame,250);"
        "</script></body></html>"
    )


def render_live_tracker_panel() -> None:
    """Render minimal, zero-flicker, TRUE real-time 2D & 3D satellite tracker."""
    st.divider()
    st.markdown("### Live 2D & 3D Satellite Tracker")

    mode_options = [
        "Propagated Satellite (Auto)",
        "ISS Live (25544)",
        "Latest Fetch (TLE / OEM / OMM)",
        "Custom NORAD ID",
    ]
    current_mode = st.session_state.get("lt_live_source", mode_options[0])
    if current_mode == "Custom NORAD ID":
        c_src, c_id, c_btn = st.columns([2.2, 1.0, 0.9])
        mode = c_src.selectbox(
            "Satellite",
            mode_options,
            label_visibility="collapsed",
            key="lt_live_source",
        )
        custom_id = c_id.text_input(
            "NORAD ID",
            value="25544",
            label_visibility="collapsed",
            key="lt_custom_norad",
        )
        force_refresh = c_btn.button(
            "Refresh Live", width="stretch", key="lt_refresh_live_btn"
        )
    else:
        c_src, c_btn = st.columns([3.2, 0.9])
        mode = c_src.selectbox(
            "Satellite",
            mode_options,
            label_visibility="collapsed",
            key="lt_live_source",
        )
        custom_id = ""
        force_refresh = c_btn.button(
            "Refresh Live", width="stretch", key="lt_refresh_live_btn"
        )

    now_utc = datetime.now(timezone.utc)
    desc = _resolve_live_descriptor(mode, custom_id, force_refresh=force_refresh)
    if desc is None:
        st.warning(
            "Could not fetch live TLE right now. Check internet or run a propagation in the sidebar first."
        )
        return

    first_ep = ""
    last_ep = ""
    n_rows = 0
    if desc["source_type"] == "oem":
        rows = desc["oem"]["rows"]
        n_rows = len(rows)
        first_ep = rows[0][0].isoformat()
        last_ep = rows[-1][0].isoformat()

    cache_sig = (
        mode,
        custom_id.strip(),
        desc["name"],
        desc["source_type"],
        desc.get("tle", {}).get("line1", "") if desc["source_type"] == "tle" else "",
        n_rows,
        first_ep,
        last_ep,
        int(now_utc.timestamp() // 900),
    )
    cached = st.session_state.get("__lt_cached_traj__")
    if force_refresh or not cached or cached.get("sig") != cache_sig:
        traj = sample_live_trajectory(desc, now_utc)
        st.session_state["__lt_cached_traj__"] = {"sig": cache_sig, "traj": traj}
    else:
        traj = cached["traj"]

    html_doc = build_live_tracker_html(traj, _load_earth_texture_data_uri())
    components.html(html_doc, height=478, scrolling=False)
