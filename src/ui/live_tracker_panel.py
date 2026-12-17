"""Real-time dual 2D ground-track and 3D orbital-plane satellite tracker with SGP4 & J2 drift."""

from __future__ import annotations

import json
import math
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go
import streamlit as st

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
OMEGA_EARTH_RAD_S = 7.2921150e-5
C20_BAR_WGS84 = -4.84165143790815e-4
J2_WGS84 = -math.sqrt(5.0) * C20_BAR_WGS84  # 1.082626173852e-3

DEFAULT_OBS_LAT = 12.790
DEFAULT_OBS_LON = 80.220
DEFAULT_SAT_LAT = 12.790
DEFAULT_SAT_LON = 80.220
DEFAULT_SAT_ALT_KM = 417.0
DEFAULT_INC_DEG = 51.64
_ROOT = Path(__file__).resolve().parents[2]
_SEC_TO_DEG_DAY = (180.0 / math.pi) * 86400.0
_RK4_FAST_HORIZON_S = (
    10800.0  # 3 hr Cartesian RK4; beyond 3 hr uses fast analytical J2 secular
)


def datetime_to_jd_fr(dt_utc: datetime) -> tuple[float, float]:
    """Split UTC datetime into (Julian Date, fractional day) for high precision."""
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
    """Compute Greenwich Mean Sidereal Time (rad) via IAU-82 / Vallado polynomial."""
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
    """Rotate inertial/TEME vector into ECEF/PEF by +theta_rad around Earth spin axis."""
    c, s = math.cos(theta_rad), math.sin(theta_rad)
    return np.array(
        [
            c * float(vec_km[0]) + s * float(vec_km[1]),
            -s * float(vec_km[0]) + c * float(vec_km[1]),
            float(vec_km[2]),
        ],
        dtype=float,
    )


def j2_accel_km_s2(r_km: np.ndarray) -> np.ndarray:
    """Compute zonal J2 oblateness perturbation acceleration in ECI (km/s^2)."""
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
    """Return secular J2 rates (raan_dot, argp_dot, mean_anom_dot) in rad/s."""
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
    """Return secular J2 (dRAAN/dt, dArgP/dt) in deg/day."""
    raan_dot, argp_dot, _m_dot = j2_secular_rates_rad_s(
        a_km, ecc, math.radians(inc_deg)
    )
    return raan_dot * _SEC_TO_DEG_DAY, argp_dot * _SEC_TO_DEG_DAY


def rv_to_coe(
    r_km: np.ndarray, v_kms: np.ndarray
) -> tuple[float, float, float, float, float, float]:
    """Convert ECI (r_km, v_kms) to classical elements (a_km, e, inc, raan, argp, M) in radians."""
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
    """Convert classical elements (angles in radians) to ECI (r_km, v_kms)."""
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
    """Propagate classical elements analytically with optional WGS84 J2 secular drift."""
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
    """Build circular (r_km, v_kms) aligned with ECEF at t=0 from sub-satellite location."""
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
    """Propagate state vector via RK4 (with optional J2 oblateness) -> (r_eci, v_eci, r_ecef)."""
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
    """Backward-compatible helper delegating to propagate_state_rk4."""
    return propagate_state_rk4(r0_km, v0_kms, dt_s, enable_j2=enable_j2)


def march_state_arc(
    r_start_km: np.ndarray,
    v_start_kms: np.ndarray,
    t_start_s: float,
    t_offsets_s: np.ndarray,
    *,
    enable_j2: bool = True,
    max_step_s: float = 30.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Incrementally march RK4 from (r_start, v_start) over monotone t_offsets_s.

    Returns (r_eci_arr[N,3], r_ecef_arr[N,3]) in O(N) time instead of O(N^2).
    """
    n_pts = len(t_offsets_s)
    r_eci_out = np.empty((n_pts, 3), dtype=float)
    r_ecef_out = np.empty((n_pts, 3), dtype=float)
    r = np.asarray(r_start_km, dtype=float).copy()
    v = np.asarray(v_start_kms, dtype=float).copy()
    t_cur = float(t_start_s)

    def _acc(pos: np.ndarray) -> np.ndarray:
        rn2 = float(np.dot(pos, pos))
        rn = math.sqrt(max(1e-12, rn2))
        a_tb = -MU_KM3_S2 * pos / max(1e-12, rn2 * rn)
        return a_tb + j2_accel_km_s2(pos) if enable_j2 else a_tb

    for idx, t_target_raw in enumerate(t_offsets_s):
        t_target = float(t_target_raw)
        dt = t_target - t_cur
        if abs(dt) > 1e-9:
            steps = max(1, math.ceil(abs(dt) / max(1.0, float(max_step_s))))
            h = dt / steps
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
            t_cur = t_target
        r_eci_out[idx] = r
        r_ecef_out[idx] = rotate_z_teme_to_ecef(r, OMEGA_EARTH_RAD_S * t_cur)
    return r_eci_out, r_ecef_out


def ecef_to_latlonalt(r_ecef_km: np.ndarray) -> tuple[float, float, float]:
    """Convert spherical ECEF position (km) to (lat_deg, lon_deg, alt_km)."""
    rm = float(np.linalg.norm(r_ecef_km))
    if rm < 1e-6:
        return 0.0, 0.0, 0.0
    lat = math.degrees(math.asin(max(-1.0, min(1.0, float(r_ecef_km[2]) / rm))))
    lon = math.degrees(math.atan2(float(r_ecef_km[1]), float(r_ecef_km[0])))
    return lat, lon, rm - RE_KM


def orbital_period_s(r_km: np.ndarray, v_kms: np.ndarray) -> float:
    """Compute Keplerian orbital period (s) from vis-viva equation."""
    r_mag = float(np.linalg.norm(r_km))
    v_sq = float(np.dot(v_kms, v_kms))
    inv_a = (2.0 / max(1e-6, r_mag)) - (v_sq / MU_KM3_S2)
    if inv_a <= 1e-9:
        return 5400.0
    return 2.0 * math.pi * math.sqrt(((1.0 / inv_a) ** 3) / MU_KM3_S2)


def footprint_latlon(
    lat_deg: float,
    lon_deg: float,
    alt_km: float,
    n_pts: int = 96,
) -> tuple[list[float], list[float], float]:
    """Compute spherical Earth horizon visibility cap (lats, lons, half_angle_deg)."""
    ratio = max(-1.0, min(1.0, RE_KM / (RE_KM + max(50.0, float(alt_km)))))
    rho = math.acos(ratio)
    phi1 = math.radians(float(lat_deg))
    lam1 = math.radians(float(lon_deg))
    lats: list[float] = []
    lons: list[float] = []
    for az in np.linspace(0.0, 2.0 * math.pi, n_pts):
        sin_p2 = math.sin(phi1) * math.cos(rho) + math.cos(phi1) * math.sin(
            rho
        ) * math.cos(az)
        phi2 = math.asin(max(-1.0, min(1.0, sin_p2)))
        lam2 = lam1 + math.atan2(
            math.sin(az) * math.sin(rho) * math.cos(phi1),
            math.cos(rho) - math.sin(phi1) * math.sin(phi2),
        )
        lats.append(math.degrees(phi2))
        lons.append(((math.degrees(lam2) + 180.0) % 360.0) - 180.0)
    return lats, lons, math.degrees(rho)


def split_antimeridian(
    lats: list[float],
    lons: list[float],
) -> tuple[list[float | None], list[float | None]]:
    """Insert None breaks wherever longitude jumps across +/-180 deg."""
    out_lat: list[float | None] = []
    out_lon: list[float | None] = []
    for i, (la, lo) in enumerate(zip(lats, lons, strict=True)):
        if i > 0 and abs(lo - lons[i - 1]) > 180.0:
            out_lat.append(None)
            out_lon.append(None)
        out_lat.append(la)
        out_lon.append(lo)
    return out_lat, out_lon


def observer_look_angles(
    r_sat_ecef_km: np.ndarray,
    obs_lat_deg: float,
    obs_lon_deg: float,
    obs_alt_km: float = 0.0,
) -> tuple[float, float, float]:
    """Return (azimuth_deg, elevation_deg, slant_range_km) from a ground observer."""
    phi = math.radians(float(obs_lat_deg))
    lam = math.radians(float(obs_lon_deg))
    r_obs = (RE_KM + float(obs_alt_km)) * np.array(
        [math.cos(phi) * math.cos(lam), math.cos(phi) * math.sin(lam), math.sin(phi)],
        dtype=float,
    )
    rho = np.asarray(r_sat_ecef_km, dtype=float) - r_obs
    rng_km = float(np.linalg.norm(rho))
    rho_hat = rho / max(1e-12, rng_km)
    u_hat = np.array(
        [math.cos(phi) * math.cos(lam), math.cos(phi) * math.sin(lam), math.sin(phi)],
        dtype=float,
    )
    e_hat = np.array([-math.sin(lam), math.cos(lam), 0.0], dtype=float)
    n_hat = np.array(
        [-math.sin(phi) * math.cos(lam), -math.sin(phi) * math.sin(lam), math.cos(phi)],
        dtype=float,
    )
    el = math.degrees(math.asin(max(-1.0, min(1.0, float(np.dot(rho_hat, u_hat))))))
    az = (
        math.degrees(
            math.atan2(float(np.dot(rho_hat, e_hat)), float(np.dot(rho_hat, n_hat)))
        )
        % 360.0
    )
    return az, el, rng_km


def latlon_to_ecef(lat_deg: float, lon_deg: float, alt_km: float = 0.0) -> np.ndarray:
    """Convert spherical (lat_deg, lon_deg, alt_km) to ECEF position (km)."""
    phi = math.radians(float(lat_deg))
    lam = math.radians(float(lon_deg))
    r = RE_KM + float(alt_km)
    return np.array(
        [
            r * math.cos(phi) * math.cos(lam),
            r * math.cos(phi) * math.sin(lam),
            r * math.sin(phi),
        ],
        dtype=float,
    )


def parse_tle_elements(
    line1: str, line2: str, name: str = "LIVE-TLE"
) -> dict[str, Any] | None:
    """Parse classic NORAD TLE lines into epoch UTC and classical elements (radians)."""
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


def _extract_source_descriptor() -> dict[str, Any]:
    """Resolve active live tracker source descriptor (SGP4 TLE/OMM or state vector)."""
    mode = st.session_state.get("lt_input_mode", "Lat / Lon / Altitude")
    sat_name = str(
        st.session_state.get("lt_sat_name", "SAT-LIVE") or "SAT-LIVE"
    ).strip()

    if mode == "Manual TLE (Paste)":
        raw = str(st.session_state.get("lt_manual_tle_text", "") or "")
        tri = _parse_tle_text_block(raw)
        if tri is not None:
            parsed = parse_tle_elements(tri[1], tri[2], name=tri[0])
            if parsed is not None:
                return {"source_type": "tle", "name": parsed["name"], "tle": parsed}
        st.warning(
            "Paste valid 2-line or 3-line TLE text above — showing Lat/Lon fallback."
        )

    if mode == "Latest Fetch (TLE / OEM / OMM)":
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

        raw_omm = st.session_state.get("live_orekit_omm_raw")
        omm_rec: dict[str, Any] | None = None
        if isinstance(raw_omm, str) and raw_omm.strip().startswith(("{", "[")):
            try:
                obj = json.loads(raw_omm)
                rec = obj[0] if isinstance(obj, list) and obj else obj
                if isinstance(rec, dict) and "MEAN_MOTION" in rec:
                    omm_rec = rec
            except json.JSONDecodeError:
                omm_rec = None

        oem_state: dict[str, Any] | None = None
        live_state = st.session_state.get("live_orekit_state")
        if isinstance(live_state, dict):
            pos = live_state.get("position_km") or live_state.get("r_km")
            vel = live_state.get("velocity_km_s") or live_state.get("v_kms")
            if (
                isinstance(pos, (list, tuple))
                and len(pos) == 3
                and isinstance(vel, (list, tuple))
                and len(vel) == 3
            ):
                try:
                    oem_state = {
                        "name": str(
                            live_state.get("object_name")
                            or live_state.get("name")
                            or "LIVE-OEM"
                        ),
                        "r0": np.array(
                            [float(pos[0]), float(pos[1]), float(pos[2])], dtype=float
                        ),
                        "v0": np.array(
                            [float(vel[0]), float(vel[1]), float(vel[2])], dtype=float
                        ),
                    }
                except (TypeError, ValueError):
                    oem_state = None

        if oem_state is None:
            raw_oem = st.session_state.get("live_orekit_oem_raw")
            if isinstance(raw_oem, str) and "META_STOP" in raw_oem:
                nm_oem = "LIVE-OEM"
                in_meta = False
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
                    if in_meta and up.startswith("OBJECT_NAME") and "=" in s:
                        nm_oem = s.split("=", 1)[1].strip() or nm_oem
                    elif not in_meta and s[0].isdigit():
                        parts = s.split()
                        if len(parts) >= 7:
                            try:
                                oem_state = {
                                    "name": nm_oem,
                                    "r0": np.array(
                                        [
                                            float(parts[1]),
                                            float(parts[2]),
                                            float(parts[3]),
                                        ],
                                        dtype=float,
                                    ),
                                    "v0": np.array(
                                        [
                                            float(parts[4]),
                                            float(parts[5]),
                                            float(parts[6]),
                                        ],
                                        dtype=float,
                                    ),
                                }
                                break
                            except ValueError:
                                continue

        latest_grp = str(st.session_state.get("__auto_fetch_latest_grp__") or "")
        if latest_grp == "tle" and tri_tle is not None:
            parsed = parse_tle_elements(tri_tle[1], tri_tle[2], name=tri_tle[0])
            if parsed is not None:
                return {"source_type": "tle", "name": parsed["name"], "tle": parsed}
        if oem_state is not None:
            return {"source_type": "state", **oem_state}
        if omm_rec is not None:
            return _descriptor_from_omm(omm_rec)
        if tri_tle is not None:
            parsed = parse_tle_elements(tri_tle[1], tri_tle[2], name=tri_tle[0])
            if parsed is not None:
                return {"source_type": "tle", "name": parsed["name"], "tle": parsed}

        tle_cache = _ROOT / "data" / "tle" / "live_celestrak.tle"
        if tle_cache.is_file():
            tri_c = _parse_tle_text_block(
                tle_cache.read_text(encoding="utf-8", errors="ignore")
            )
            if tri_c is not None:
                parsed = parse_tle_elements(tri_c[1], tri_c[2], name=tri_c[0])
                if parsed is not None:
                    return {"source_type": "tle", "name": parsed["name"], "tle": parsed}

        st.warning(
            "No fetched TLE/OEM/OMM found yet — showing Lat/Lon fallback values."
        )

    if mode == "Cartesian (X, Y, Z, Vx, Vy, Vz)":
        r0 = np.array(
            [
                float(st.session_state.get("lt_x_km", 1152.0)),
                float(st.session_state.get("lt_y_km", 6525.0)),
                float(st.session_state.get("lt_z_km", 1504.0)),
            ],
            dtype=float,
        )
        v0 = np.array(
            [
                float(st.session_state.get("lt_vx_kms", -4.75)),
                float(st.session_state.get("lt_vy_kms", -0.60)),
                float(st.session_state.get("lt_vz_kms", 5.98)),
            ],
            dtype=float,
        )
        if float(np.linalg.norm(r0)) < RE_KM + 80.0:
            r0 = (
                r0 / max(1e-9, float(np.linalg.norm(r0))) * (RE_KM + DEFAULT_SAT_ALT_KM)
            )
        if float(np.linalg.norm(v0)) < 0.5:
            lat0, lon0, alt0 = ecef_to_latlonalt(r0)
            r0, v0 = state_from_latlon(
                lat0, lon0, alt0, DEFAULT_INC_DEG, ascending=True
            )
        return {"source_type": "state", "name": sat_name, "r0": r0, "v0": v0}

    lat = float(st.session_state.get("lt_lat_deg", DEFAULT_SAT_LAT))
    lon = float(st.session_state.get("lt_lon_deg", DEFAULT_SAT_LON))
    alt = float(st.session_state.get("lt_alt_km", DEFAULT_SAT_ALT_KM))
    inc = float(st.session_state.get("lt_inc_deg", DEFAULT_INC_DEG))
    asc = st.session_state.get("lt_pass_dir", "Ascending (NE)") == "Ascending (NE)"
    r0, v0 = state_from_latlon(lat, lon, alt, inc, ascending=asc)
    return {"source_type": "state", "name": sat_name, "r0": r0, "v0": v0}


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


def _build_sgp4_satrec(desc: dict[str, Any]) -> Any | None:
    if not _HAS_SGP4 or Satrec is None:
        return None
    if desc["source_type"] == "tle":
        tle = desc["tle"]
        return Satrec.twoline2rv(tle["line1"], tle["line2"], WGS72)
    if desc["source_type"] == "omm" and _sgp4_omm is not None:
        try:
            sat = Satrec()
            _sgp4_omm.initialize(sat, desc["omm_rec"])
            return sat
        except (KeyError, TypeError, ValueError, RuntimeError):
            return None
    return None


def _eval_sgp4_teme(
    satrec: Any, target_utc: datetime
) -> tuple[np.ndarray, np.ndarray, int]:
    jd, fr = datetime_to_jd_fr(target_utc)
    err, r_t, v_t = satrec.sgp4(jd, fr)
    if err != 0:
        return np.zeros(3, dtype=float), np.zeros(3, dtype=float), int(err)
    return np.asarray(r_t, dtype=float), np.asarray(v_t, dtype=float), 0


def propagate_descriptor_at(
    desc: dict[str, Any],
    target_utc: datetime,
    dt_from_anchor_s: float,
    physics_mode: str,
    satrec: Any | None = None,
) -> dict[str, Any]:
    """Propagate descriptor at target_utc; returns ECI/TEME, ECEF, rates, and label."""
    stype = desc["source_type"]
    use_sgp4 = (
        stype in {"tle", "omm"}
        and physics_mode.startswith("Auto")
        and satrec is not None
    )
    use_j2 = not physics_mode.startswith("Two-Body")

    if use_sgp4:
        r_teme, v_teme, err = _eval_sgp4_teme(satrec, target_utc)
        if err == 0:
            theta = gmst_rad(target_utc)
            r_ecef = rotate_z_teme_to_ecef(r_teme, theta)
            tle = desc["tle"]
            d_raan, d_argp = j2_secular_rates_deg_day(
                tle["a_km"], tle["ecc"], math.degrees(tle["inc_rad"])
            )
            a_osc, e_osc, i_osc, raan_osc, _w_osc, _m_osc = rv_to_coe(r_teme, v_teme)
            age_hr = (target_utc - tle["epoch_utc"]).total_seconds() / 3600.0
            return {
                "r_eci": r_teme,
                "v_eci": v_teme,
                "r_ecef": r_ecef,
                "theta_ecef": theta,
                "period_s": tle["period_s"],
                "raan_dot_deg_day": d_raan,
                "argp_dot_deg_day": d_argp,
                "raan_deg": math.degrees(raan_osc),
                "inc_deg": math.degrees(i_osc),
                "a_km": a_osc,
                "ecc": e_osc,
                "model_label": "SGP4 (WGS72)" if stype == "tle" else "OMM-SGP4 (WGS72)",
                "epoch_age_hr": age_hr,
                "sgp4_error": "",
            }
        sgp4_err_msg = SGP4_ERRORS.get(err, f"SGP4 error {err}")
    else:
        sgp4_err_msg = ""

    if stype in {"tle", "omm"}:
        tle = desc["tle"]
        dt_ep = (target_utc - tle["epoch_utc"]).total_seconds()
        r_eci, v_eci = propagate_j2_secular_elements(
            tle["a_km"],
            tle["ecc"],
            tle["inc_rad"],
            tle["raan_rad"],
            tle["argp_rad"],
            tle["mean_anom_rad"],
            dt_ep,
            enable_j2=use_j2,
        )
        theta = gmst_rad(target_utc)
        r_ecef = rotate_z_teme_to_ecef(r_eci, theta)
        d_raan, d_argp = (
            j2_secular_rates_deg_day(
                tle["a_km"], tle["ecc"], math.degrees(tle["inc_rad"])
            )
            if use_j2
            else (0.0, 0.0)
        )
        _a_o, _e_o, i_o, raan_o, _w_o, _m_o = rv_to_coe(r_eci, v_eci)
        return {
            "r_eci": r_eci,
            "v_eci": v_eci,
            "r_ecef": r_ecef,
            "theta_ecef": theta,
            "period_s": tle["period_s"],
            "raan_dot_deg_day": d_raan,
            "argp_dot_deg_day": d_argp,
            "raan_deg": math.degrees(raan_o),
            "inc_deg": math.degrees(i_o),
            "a_km": tle["a_km"],
            "ecc": tle["ecc"],
            "model_label": "J2 Secular (TLE fallback)"
            if use_j2
            else "Two-Body (Kepler)",
            "epoch_age_hr": dt_ep / 3600.0,
            "sgp4_error": sgp4_err_msg,
        }

    r_eci, v_eci, r_ecef = propagate_state_rk4(
        desc["r0"], desc["v0"], dt_from_anchor_s, enable_j2=use_j2
    )
    a0, e0, i0, _o0, _w0, _m0 = rv_to_coe(desc["r0"], desc["v0"])
    _ac, _ec, i_c, raan_c, _wc, _mc = rv_to_coe(r_eci, v_eci)
    d_raan, d_argp = (
        j2_secular_rates_deg_day(a0, e0, math.degrees(i0)) if use_j2 else (0.0, 0.0)
    )
    lbl = (
        (
            "J2 Secular (WGS84)"
            if abs(dt_from_anchor_s) > _RK4_FAST_HORIZON_S
            else "RK4 + J2 (WGS84)"
        )
        if use_j2
        else "Two-Body RK4"
    )
    return {
        "r_eci": r_eci,
        "v_eci": v_eci,
        "r_ecef": r_ecef,
        "theta_ecef": OMEGA_EARTH_RAD_S * float(dt_from_anchor_s),
        "period_s": orbital_period_s(desc["r0"], desc["v0"]),
        "raan_dot_deg_day": d_raan,
        "argp_dot_deg_day": d_argp,
        "raan_deg": math.degrees(raan_c),
        "inc_deg": math.degrees(i_c),
        "a_km": a0,
        "ecc": e0,
        "model_label": lbl,
        "epoch_age_hr": None,
        "sgp4_error": "",
    }


@st.cache_data(show_spinner=False)
def _earth_surface_arrays() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute lightweight 3D shaded Earth mesh (36x72) for smooth real-time WebGL."""
    u = np.linspace(0.0, 2.0 * math.pi, 72)
    v = np.linspace(0.0, math.pi, 36)
    uu, vv = np.meshgrid(u, v)
    lat = 0.5 * math.pi - vv
    lon = uu
    x = RE_KM * np.cos(lat) * np.cos(lon)
    y = RE_KM * np.cos(lat) * np.sin(lon)
    z = RE_KM * np.sin(lat)
    c_val = (
        0.45 * np.sin(1.7 * lon - 0.5) * np.cos(1.3 * lat)
        + 0.35 * np.cos(2.6 * lon - 1.9) * np.cos(2.0 * (lat - 0.30))
        + 0.25 * np.sin(3.8 * lon + 2.1 * lat)
        + 0.35 * np.exp(-((lon - 1.35) ** 2 / 0.25 + (lat - 0.36) ** 2 / 0.14))
    )
    surface_c = np.clip((c_val - 0.10) / 0.55, 0.0, 1.0)
    return x, y, z, surface_c


def _build_2d_figure(
    sat_name: str,
    model_label: str,
    lat_now: float,
    lon_now: float,
    past_pts: list[tuple[float, float, float]],
    fut_pts: list[tuple[float, float, float]],
    fp_lat: list[float],
    fp_lon: list[float],
    obs_lat: float,
    obs_lon: float,
    in_view: bool,
) -> go.Figure:
    p_la, p_lo = split_antimeridian([p[0] for p in past_pts], [p[1] for p in past_pts])
    f_la, f_lo = split_antimeridian([p[0] for p in fut_pts], [p[1] for p in fut_pts])
    c_la, c_lo = split_antimeridian(fp_lat, fp_lon)

    fig = go.Figure()
    fig.add_trace(
        go.Scattergeo(
            lat=p_la,
            lon=p_lo,
            mode="lines",
            line={"color": "#38bdf8", "width": 2.4},
            name="Past Track (-20 min)",
        )
    )
    fig.add_trace(
        go.Scattergeo(
            lat=f_la,
            lon=f_lo,
            mode="lines",
            line={"color": "#7dd3fc", "width": 1.6, "dash": "dash"},
            name="Future Track (+1 orbit)",
        )
    )
    fig.add_trace(
        go.Scattergeo(
            lat=c_la,
            lon=c_lo,
            mode="lines",
            line={"color": "#22d3ee", "width": 1.5},
            fill="toself",
            fillcolor="rgba(34,211,238,0.10)",
            name="Footprint",
        )
    )
    fig.add_trace(
        go.Scattergeo(
            lat=[obs_lat],
            lon=[obs_lon],
            mode="markers+text",
            marker={
                "color": "#22c55e" if in_view else "#64748b",
                "size": 10,
                "symbol": "triangle-up",
            },
            text=["Observer"],
            textposition="bottom center",
            textfont={"color": "#cbd5e1", "size": 10},
            name="Observer",
        )
    )
    fig.add_trace(
        go.Scattergeo(
            lat=[lat_now],
            lon=[lon_now],
            mode="markers+text",
            marker={
                "color": "#f59e0b",
                "size": 14,
                "line": {"color": "#ffffff", "width": 2},
            },
            text=[sat_name],
            textposition="top center",
            textfont={"color": "#ffffff", "size": 11},
            name="Live Satellite",
        )
    )

    fig.update_layout(
        title={
            "text": f"2D Real-Time Ground Track — {model_label}",
            "font": {"color": "#f8fafc", "size": 13},
        },
        geo={
            "projection_type": "equirectangular",
            "showland": True,
            "landcolor": "#13263d",
            "showocean": True,
            "oceancolor": "#071426",
            "showlakes": True,
            "lakecolor": "#071426",
            "showcoastlines": True,
            "coastlinecolor": "#386891",
            "coastlinewidth": 0.7,
            "showcountries": True,
            "countrycolor": "#1f3c5c",
            "countrywidth": 0.5,
            "bgcolor": "#060d1b",
            "lonaxis": {"showgrid": True, "gridcolor": "#1c3552", "dtick": 60},
            "lataxis": {"showgrid": True, "gridcolor": "#1c3552", "dtick": 30},
            "uirevision": "live_2d_cam",
        },
        paper_bgcolor="#060d1b",
        plot_bgcolor="#060d1b",
        font={"color": "#e2e8f0"},
        margin={"l": 6, "r": 6, "t": 38, "b": 6},
        height=440,
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": -0.06,
            "xanchor": "center",
            "x": 0.5,
            "font": {"size": 10},
        },
    )
    return fig


def _build_3d_figure(
    sat_name: str,
    model_label: str,
    r_ecef_now: np.ndarray,
    ring_ecef: np.ndarray,
    fp_lat: list[float],
    fp_lon: list[float],
    obs_lat: float,
    obs_lon: float,
    in_view: bool,
) -> go.Figure:
    xs, ys, zs, sc = _earth_surface_arrays()
    fig = go.Figure()
    fig.add_trace(
        go.Surface(
            x=xs,
            y=ys,
            z=zs,
            surfacecolor=sc,
            colorscale=[
                [0.0, "#08274a"],
                [0.45, "#0d3d6e"],
                [0.55, "#195e4c"],
                [1.0, "#2f7a59"],
            ],
            showscale=False,
            opacity=0.95,
            lighting={"ambient": 0.55, "diffuse": 0.75, "specular": 0.25},
            hoverinfo="skip",
            name="Earth",
        )
    )

    eq_ang = np.linspace(0.0, 2.0 * math.pi, 96)
    eq_r = RE_KM * 1.003
    fig.add_trace(
        go.Scatter3d(
            x=eq_r * np.cos(eq_ang),
            y=eq_r * np.sin(eq_ang),
            z=np.zeros_like(eq_ang),
            mode="lines",
            line={"color": "rgba(148,163,184,0.35)", "width": 1.2},
            hoverinfo="skip",
            showlegend=False,
        )
    )

    fig.add_trace(
        go.Scatter3d(
            x=ring_ecef[:, 0],
            y=ring_ecef[:, 1],
            z=ring_ecef[:, 2],
            mode="lines",
            line={"color": "#38bdf8", "width": 3.5},
            name="3D Orbital Ring",
        )
    )

    fp_pts = np.array(
        [latlon_to_ecef(la, lo, 40.0) for la, lo in zip(fp_lat, fp_lon, strict=True)],
        dtype=float,
    )
    fig.add_trace(
        go.Scatter3d(
            x=fp_pts[:, 0],
            y=fp_pts[:, 1],
            z=fp_pts[:, 2],
            mode="lines",
            line={"color": "#22d3ee", "width": 2.4},
            name="3D Footprint",
        )
    )

    nadir = (RE_KM / max(1e-6, float(np.linalg.norm(r_ecef_now)))) * r_ecef_now
    fig.add_trace(
        go.Scatter3d(
            x=[float(nadir[0]), float(r_ecef_now[0])],
            y=[float(nadir[1]), float(r_ecef_now[1])],
            z=[float(nadir[2]), float(r_ecef_now[2])],
            mode="lines",
            line={"color": "#f59e0b", "width": 2.8, "dash": "dot"},
            name="Nadir",
        )
    )

    obs_xyz = latlon_to_ecef(obs_lat, obs_lon, 55.0)
    fig.add_trace(
        go.Scatter3d(
            x=[float(obs_xyz[0])],
            y=[float(obs_xyz[1])],
            z=[float(obs_xyz[2])],
            mode="markers",
            marker={
                "color": "#22c55e" if in_view else "#64748b",
                "size": 6,
                "symbol": "diamond",
            },
            name="Observer",
        )
    )

    fig.add_trace(
        go.Scatter3d(
            x=[float(r_ecef_now[0])],
            y=[float(r_ecef_now[1])],
            z=[float(r_ecef_now[2])],
            mode="markers+text",
            marker={
                "color": "#f59e0b",
                "size": 9,
                "line": {"color": "#ffffff", "width": 2},
            },
            text=[sat_name],
            textposition="top center",
            textfont={"color": "#ffffff", "size": 11},
            name="Live Satellite",
        )
    )

    lim = max(RE_KM * 1.28, float(np.linalg.norm(r_ecef_now)) * 1.24)
    fig.update_layout(
        title={
            "text": f"3D Orbital Plane (ECEF) — {model_label}",
            "font": {"color": "#f8fafc", "size": 13},
        },
        scene={
            "xaxis": {"visible": False, "range": [-lim, lim]},
            "yaxis": {"visible": False, "range": [-lim, lim]},
            "zaxis": {"visible": False, "range": [-lim, lim]},
            "aspectmode": "cube",
            "bgcolor": "#060d1b",
            "uirevision": "live_3d_cam",
        },
        paper_bgcolor="#060d1b",
        font={"color": "#e2e8f0"},
        margin={"l": 4, "r": 4, "t": 38, "b": 6},
        height=440,
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": -0.06,
            "xanchor": "center",
            "x": 0.5,
            "font": {"size": 10},
        },
    )
    return fig


def _draw_live_view() -> None:
    if "lt_anchor_wall_s" not in st.session_state:
        st.session_state["lt_anchor_wall_s"] = time.time()
    if "lt_anchor_utc" not in st.session_state:
        st.session_state["lt_anchor_utc"] = datetime.now(timezone.utc)

    desc = _extract_source_descriptor()
    sat_name = str(desc["name"])
    physics_mode = str(
        st.session_state.get("lt_physics_mode", "Auto (SGP4 for TLE/OMM, J2 for State)")
    )
    warp_label = st.session_state.get("lt_time_warp", "60x")
    warp = float(str(warp_label).replace("x", "").strip() or "1")
    is_live = bool(st.session_state.get("lt_is_live", True))

    elapsed_wall_s = max(0.0, time.time() - float(st.session_state["lt_anchor_wall_s"]))
    dt_sim_s = (
        elapsed_wall_s * warp
        if is_live
        else float(st.session_state.get("lt_paused_dt_s", 0.0))
    )
    if is_live:
        st.session_state["lt_paused_dt_s"] = dt_sim_s
    else:
        st.session_state["lt_anchor_wall_s"] = time.time() - (
            dt_sim_s / max(1e-6, warp)
        )

    anchor_utc: datetime = st.session_state["lt_anchor_utc"]
    sim_utc = anchor_utc + timedelta(seconds=dt_sim_s)
    satrec = _build_sgp4_satrec(desc) if physics_mode.startswith("Auto") else None

    now = propagate_descriptor_at(desc, sim_utc, dt_sim_s, physics_mode, satrec=satrec)
    r_ecef_now = now["r_ecef"]
    lat_now, lon_now, alt_now = ecef_to_latlonalt(r_ecef_now)
    spd_kms = float(np.linalg.norm(now["v_eci"]))
    period_s = float(now["period_s"])
    model_label = str(now["model_label"])

    obs_lat = float(st.session_state.get("lt_obs_lat", DEFAULT_OBS_LAT))
    obs_lon = float(st.session_state.get("lt_obs_lon", DEFAULT_OBS_LON))
    az_deg, el_deg, rng_km = observer_look_angles(r_ecef_now, obs_lat, obs_lon)
    in_view = el_deg >= 0.0

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Sim UTC", sim_utc.strftime("%H:%M:%S"))
    k2.metric("Latitude", f"{lat_now:+.3f} deg")
    k3.metric("Longitude", f"{lon_now:+.3f} deg")
    k4.metric("Altitude", f"{alt_now:,.1f} km")
    k5.metric("Speed", f"{spd_kms:.3f} km/s")
    k6.metric(
        "Observer El / Rng",
        f"{el_deg:+.1f} deg ({'VIS' if in_view else 'LOW'})",
        delta=f"{rng_km:,.0f} km · Az {az_deg:.0f} deg",
        delta_color="normal" if in_view else "off",
    )

    cap_parts = [
        f"Propagator: {model_label}",
        f"dRAAN/dt: {now['raan_dot_deg_day']:+.2f} deg/day",
        f"dArgP/dt: {now['argp_dot_deg_day']:+.2f} deg/day",
        f"RAAN: {now['raan_deg']:.1f} deg",
        f"Inc: {now['inc_deg']:.2f} deg",
        f"Period: {period_s / 60.0:.1f} min",
    ]
    if now["epoch_age_hr"] is not None:
        cap_parts.append(f"Element Age: {now['epoch_age_hr']:+.2f} hr")
    if now["sgp4_error"]:
        cap_parts.append(f"SGP4 fallback ({now['sgp4_error']})")
    st.caption(" · ".join(cap_parts))

    # Ground-track past/future arcs & closed 3D ring (O(N) incremental march for state vectors)
    past_span_s = min(1200.0, 0.35 * period_s)
    fut_span_s = min(period_s, 14400.0)
    theta_now = float(now["theta_ecef"])
    t_past_desc = np.linspace(dt_sim_s, dt_sim_s - past_span_s, 42)
    t_fut = np.linspace(dt_sim_s, dt_sim_s + fut_span_s, 96)
    t_ring = np.linspace(dt_sim_s, dt_sim_s + period_s, 108)

    if desc["source_type"] == "state":
        use_j2_arc = not physics_mode.startswith("Two-Body")
        _rp_eci, rp_ecef = march_state_arc(
            now["r_eci"], now["v_eci"], dt_sim_s, t_past_desc, enable_j2=use_j2_arc
        )
        past_pts = [ecef_to_latlonalt(p) for p in rp_ecef[::-1]]
        _rf_eci, rf_ecef = march_state_arc(
            now["r_eci"], now["v_eci"], dt_sim_s, t_fut, enable_j2=use_j2_arc
        )
        fut_pts = [ecef_to_latlonalt(p) for p in rf_ecef]
        rr_eci, _rr_ecef = march_state_arc(
            now["r_eci"], now["v_eci"], dt_sim_s, t_ring, enable_j2=use_j2_arc
        )
        ring_ecef = np.array(
            [rotate_z_teme_to_ecef(p, theta_now) for p in rr_eci], dtype=float
        )
    else:
        past_pts = [
            ecef_to_latlonalt(
                propagate_descriptor_at(
                    desc,
                    anchor_utc + timedelta(seconds=float(t)),
                    float(t),
                    physics_mode,
                    satrec=satrec,
                )["r_ecef"]
            )
            for t in t_past_desc[::-1]
        ]
        fut_pts = [
            ecef_to_latlonalt(
                propagate_descriptor_at(
                    desc,
                    anchor_utc + timedelta(seconds=float(t)),
                    float(t),
                    physics_mode,
                    satrec=satrec,
                )["r_ecef"]
            )
            for t in t_fut
        ]
        ring_ecef = np.array(
            [
                rotate_z_teme_to_ecef(
                    propagate_descriptor_at(
                        desc,
                        anchor_utc + timedelta(seconds=float(t)),
                        float(t),
                        physics_mode,
                        satrec=satrec,
                    )["r_eci"],
                    theta_now,
                )
                for t in t_ring
            ],
            dtype=float,
        )
    fp_lat, fp_lon, _cap_deg = footprint_latlon(lat_now, lon_now, alt_now, n_pts=88)

    col_2d, col_3d = st.columns(2)
    with col_2d:
        fig_2d = _build_2d_figure(
            sat_name,
            model_label,
            lat_now,
            lon_now,
            past_pts,
            fut_pts,
            fp_lat,
            fp_lon,
            obs_lat,
            obs_lon,
            in_view,
        )
        st.plotly_chart(fig_2d, width="stretch", key="live_tracker_2d_plot")
    with col_3d:
        fig_3d = _build_3d_figure(
            sat_name,
            model_label,
            r_ecef_now,
            ring_ecef,
            fp_lat,
            fp_lon,
            obs_lat,
            obs_lon,
            in_view,
        )
        st.plotly_chart(fig_3d, width="stretch", key="live_tracker_3d_plot")


def _reset_anchor() -> None:
    st.session_state["lt_anchor_wall_s"] = time.time()
    st.session_state["lt_anchor_utc"] = datetime.now(timezone.utc)
    st.session_state["lt_paused_dt_s"] = 0.0


if hasattr(st, "fragment"):

    @st.fragment(run_every=1.0)
    def _live_tick_1s() -> None:
        _draw_live_view()

    @st.fragment(run_every=2.0)
    def _live_tick_2s() -> None:
        _draw_live_view()

    @st.fragment(run_every=5.0)
    def _live_tick_5s() -> None:
        _draw_live_view()

else:

    def _live_tick_1s() -> None:
        _draw_live_view()

    def _live_tick_2s() -> None:
        _draw_live_view()

    def _live_tick_5s() -> None:
        _draw_live_view()


def render_live_tracker_panel() -> None:
    """Render the interactive Live 2D & 3D Real-Time Satellite Tracker section."""
    st.divider()
    with st.expander(
        "Live 2D & 3D Real-Time Satellite Tracker (SGP4 + J2 Oblateness)", expanded=True
    ):
        c_mode, c_phys, c_live, c_rate, c_warp, c_btn = st.columns(
            [2.0, 2.1, 0.9, 0.9, 0.9, 1.0]
        )
        mode = c_mode.selectbox(
            "Satellite Location Source",
            [
                "Lat / Lon / Altitude",
                "Cartesian (X, Y, Z, Vx, Vy, Vz)",
                "Latest Fetch (TLE / OEM / OMM)",
                "Manual TLE (Paste)",
            ],
            key="lt_input_mode",
        )
        c_phys.selectbox(
            "Physics Model",
            [
                "Auto (SGP4 for TLE/OMM, J2 for State)",
                "J2 Oblateness (WGS84)",
                "Two-Body (Kepler)",
            ],
            key="lt_physics_mode",
        )
        is_live = c_live.toggle("Live", value=True, key="lt_is_live")
        rate_s = c_rate.selectbox(
            "Tick", ["1.0 s", "2.0 s", "5.0 s"], index=1, key="lt_rate_s"
        )
        c_warp.selectbox(
            "Warp", ["1x", "10x", "60x", "300x", "3600x"], index=2, key="lt_time_warp"
        )
        c_btn.write("")
        c_btn.button(
            "Re-Anchor t=0",
            width="stretch",
            key="lt_reanchor_btn",
            on_click=_reset_anchor,
        )

        if mode == "Lat / Lon / Altitude":
            p0, p1, p2, p3, p4, p5, p6, p7 = st.columns(
                [1.2, 1.0, 1.0, 1.0, 1.0, 1.2, 0.9, 0.9]
            )
            p0.text_input("Name", value="SAT-LIVE", key="lt_sat_name")
            p1.number_input(
                "Lat (deg N)",
                -89.9,
                89.9,
                DEFAULT_SAT_LAT,
                0.5,
                key="lt_lat_deg",
                on_change=_reset_anchor,
            )
            p2.number_input(
                "Lon (deg E)",
                -180.0,
                180.0,
                DEFAULT_SAT_LON,
                1.0,
                key="lt_lon_deg",
                on_change=_reset_anchor,
            )
            p3.number_input(
                "Alt (km)",
                120.0,
                45000.0,
                DEFAULT_SAT_ALT_KM,
                10.0,
                key="lt_alt_km",
                on_change=_reset_anchor,
            )
            p4.number_input(
                "Inc (deg)",
                0.1,
                179.9,
                DEFAULT_INC_DEG,
                0.5,
                key="lt_inc_deg",
                on_change=_reset_anchor,
            )
            p5.selectbox(
                "Pass Dir",
                ["Ascending (NE)", "Descending (SE)"],
                key="lt_pass_dir",
                on_change=_reset_anchor,
            )
            p6.number_input(
                "Obs Lat", -90.0, 90.0, DEFAULT_OBS_LAT, 0.5, key="lt_obs_lat"
            )
            p7.number_input(
                "Obs Lon", -180.0, 180.0, DEFAULT_OBS_LON, 0.5, key="lt_obs_lon"
            )
        elif mode == "Cartesian (X, Y, Z, Vx, Vy, Vz)":
            q0, q1, q2, q3, q4, q5, q6 = st.columns([1.2, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
            q0.text_input("Name", value="SAT-LIVE", key="lt_sat_name")
            q1.number_input(
                "X (km)",
                value=1152.0,
                step=10.0,
                key="lt_x_km",
                on_change=_reset_anchor,
            )
            q2.number_input(
                "Y (km)",
                value=6525.0,
                step=10.0,
                key="lt_y_km",
                on_change=_reset_anchor,
            )
            q3.number_input(
                "Z (km)",
                value=1504.0,
                step=10.0,
                key="lt_z_km",
                on_change=_reset_anchor,
            )
            q4.number_input(
                "Vx (km/s)",
                value=-4.75,
                step=0.1,
                key="lt_vx_kms",
                on_change=_reset_anchor,
            )
            q5.number_input(
                "Vy (km/s)",
                value=-0.60,
                step=0.1,
                key="lt_vy_kms",
                on_change=_reset_anchor,
            )
            q6.number_input(
                "Vz (km/s)",
                value=5.98,
                step=0.1,
                key="lt_vz_kms",
                on_change=_reset_anchor,
            )
        elif mode == "Manual TLE (Paste)":
            t1, t2 = st.columns([3.0, 1.0])
            t1.text_area(
                "Paste 2-line or 3-line TLE",
                value=(
                    "ISS (ZARYA)\n"
                    "1 25544U 98067A   26350.50000000  .00010000  00000-0  18000-3 0  9999\n"
                    "2 25544  51.6400 100.0000 0005000  90.0000 270.0000 15.50000000123456"
                ),
                height=88,
                key="lt_manual_tle_text",
                on_change=_reset_anchor,
            )
            t2.number_input(
                "Observer Lat", -90.0, 90.0, DEFAULT_OBS_LAT, 0.5, key="lt_obs_lat"
            )
            t2.number_input(
                "Observer Lon", -180.0, 180.0, DEFAULT_OBS_LON, 0.5, key="lt_obs_lon"
            )
        else:
            o1, o2, o3 = st.columns([2.0, 1.0, 1.0])
            o1.caption(
                "Tracks the latest live fetch (TLE / OMM JSON via SGP4 WGS72, or OEM state via RK4 + J2). "
                "Re-Anchor snaps Sim UTC to now."
            )
            o2.number_input(
                "Observer Lat (deg N)",
                -90.0,
                90.0,
                DEFAULT_OBS_LAT,
                0.5,
                key="lt_obs_lat",
            )
            o3.number_input(
                "Observer Lon (deg E)",
                -180.0,
                180.0,
                DEFAULT_OBS_LON,
                0.5,
                key="lt_obs_lon",
            )

        if is_live and hasattr(st, "fragment"):
            if rate_s == "1.0 s":
                _live_tick_1s()
            elif rate_s == "5.0 s":
                _live_tick_5s()
            else:
                _live_tick_2s()
        else:
            _draw_live_view()
