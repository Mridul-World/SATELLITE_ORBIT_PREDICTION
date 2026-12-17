"""Real-time dual 2D ground-track and 3D orbital-plane satellite tracker."""

from __future__ import annotations

import json
import math
import time
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import plotly.graph_objects as go
import streamlit as st

MU_KM3_S2 = 398600.4418
RE_KM = 6378.137
OMEGA_EARTH_RAD_S = 7.2921150e-5
DEFAULT_OBS_LAT = 12.790
DEFAULT_OBS_LON = 80.220
DEFAULT_SAT_LAT = 12.790
DEFAULT_SAT_LON = 80.220
DEFAULT_SAT_ALT_KM = 417.0
DEFAULT_INC_DEG = 51.64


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

    # Inclination must reach the requested latitude: inc >= |lat|
    inc = math.radians(max(abs(clamped_lat) + 1e-4, min(179.9, float(inc_deg))))

    r_hat = np.array(
        [
            math.cos(phi) * math.cos(lam),
            math.cos(phi) * math.sin(lam),
            math.sin(phi),
        ],
        dtype=float,
    )
    e_hat = np.array([-math.sin(lam), math.cos(lam), 0.0], dtype=float)
    n_hat = np.array(
        [
            -math.sin(phi) * math.cos(lam),
            -math.sin(phi) * math.sin(lam),
            math.cos(phi),
        ],
        dtype=float,
    )

    sin_beta = max(-1.0, min(1.0, math.cos(inc) / max(1e-9, math.cos(phi))))
    cos_beta_mag = math.sqrt(max(0.0, 1.0 - sin_beta * sin_beta))
    cos_beta = cos_beta_mag if ascending else -cos_beta_mag

    v_hat = sin_beta * e_hat + cos_beta * n_hat
    v_norm = float(np.linalg.norm(v_hat))
    v_hat = v_hat / max(1e-12, v_norm)
    return r_mag * r_hat, v_mag * v_hat


def propagate_two_body(
    r0_km: np.ndarray,
    v0_kms: np.ndarray,
    dt_s: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Propagate two-body state vector with RK4 (step <= 25 s) and return (r_eci, v_eci, r_ecef)."""
    r = np.asarray(r0_km, dtype=float).copy()
    v = np.asarray(v0_kms, dtype=float).copy()

    if abs(dt_s) > 1e-9:
        steps = max(1, math.ceil(abs(dt_s) / 25.0))
        h = float(dt_s) / steps
        for _ in range(steps):
            rn1 = float(np.linalg.norm(r))
            a1 = -MU_KM3_S2 * r / (rn1 * rn1 * rn1)

            r2 = r + 0.5 * h * v
            v2 = v + 0.5 * h * a1
            rn2 = float(np.linalg.norm(r2))
            a2 = -MU_KM3_S2 * r2 / (rn2 * rn2 * rn2)

            r3 = r + 0.5 * h * v2
            v3 = v + 0.5 * h * a2
            rn3 = float(np.linalg.norm(r3))
            a3 = -MU_KM3_S2 * r3 / (rn3 * rn3 * rn3)

            r4 = r + h * v3
            v4 = v + h * a3
            rn4 = float(np.linalg.norm(r4))
            a4 = -MU_KM3_S2 * r4 / (rn4 * rn4 * rn4)

            r = r + (h / 6.0) * (v + 2.0 * v2 + 2.0 * v3 + v4)
            v = v + (h / 6.0) * (a1 + 2.0 * a2 + 2.0 * a3 + a4)

    ang = OMEGA_EARTH_RAD_S * float(dt_s)
    c, s = math.cos(ang), math.sin(ang)
    r_ecef = np.array([c * r[0] + s * r[1], -s * r[0] + c * r[1], r[2]], dtype=float)
    return r, v, r_ecef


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
    a_km = 1.0 / inv_a
    return 2.0 * math.pi * math.sqrt((a_km**3) / MU_KM3_S2)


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
        [
            math.cos(phi) * math.cos(lam),
            math.cos(phi) * math.sin(lam),
            math.sin(phi),
        ],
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


def _extract_fetch_state() -> dict[str, Any] | None:
    """Read latest fetched satellite state from session_state (OEM state or TLE)."""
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
                return {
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
                raw_state_invalid = True
                _ = raw_state_invalid

    raw_oem = st.session_state.get("live_orekit_oem_raw")
    if isinstance(raw_oem, str) and "META_STOP" in raw_oem:
        sat_name = "LIVE-OEM"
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
            if in_meta and s.upper().startswith("OBJECT_NAME") and "=" in s:
                sat_name = s.split("=", 1)[1].strip() or sat_name
            elif not in_meta and s[0].isdigit():
                parts = s.split()
                if len(parts) >= 7:
                    try:
                        return {
                            "name": sat_name,
                            "r0": np.array(
                                [float(parts[1]), float(parts[2]), float(parts[3])],
                                dtype=float,
                            ),
                            "v0": np.array(
                                [float(parts[4]), float(parts[5]), float(parts[6])],
                                dtype=float,
                            ),
                        }
                    except ValueError:
                        continue

    raw_tle = st.session_state.get("_ct_last_tle")
    l1 = l2 = ""
    name = "LIVE-TLE"
    if isinstance(raw_tle, dict) and "line1" in raw_tle and "line2" in raw_tle:
        name = str(raw_tle.get("name") or raw_tle.get("object_name") or name)
        l1 = str(raw_tle["line1"]).strip()
        l2 = str(raw_tle["line2"]).strip()
    elif isinstance(raw_tle, str):
        lines = [ln.strip() for ln in raw_tle.splitlines() if ln.strip()]
        for i, ln in enumerate(lines):
            if (
                ln.startswith("1 ")
                and i + 1 < len(lines)
                and lines[i + 1].startswith("2 ")
            ):
                name = (
                    lines[i - 1]
                    if i > 0 and not lines[i - 1].startswith(("1 ", "2 "))
                    else name
                )
                l1, l2 = ln, lines[i + 1]
                break

    if l1.startswith("1 ") and l2.startswith("2 ") and len(l2) >= 63:
        try:
            inc = float(l2[8:16])
            raan = float(l2[17:25])
            mm = float(l2[52:63])
            n_rad_s = mm * 2.0 * math.pi / 86400.0
            a_km = (MU_KM3_S2 / max(1e-12, n_rad_s * n_rad_s)) ** (1.0 / 3.0)
            alt_km = max(120.0, a_km - RE_KM)
            r0, v0 = state_from_latlon(
                0.0, raan % 360.0 - 180.0, alt_km, inc, ascending=True
            )
            return {"name": name, "r0": r0, "v0": v0}
        except ValueError:
            l1 = ""
            l2 = ""

    raw_omm = st.session_state.get("live_orekit_omm_raw")
    if isinstance(raw_omm, str) and raw_omm.strip().startswith(("{", "[")):
        try:
            obj = json.loads(raw_omm)
            rec = obj[0] if isinstance(obj, list) and obj else obj
            if isinstance(rec, dict) and "MEAN_MOTION" in rec:
                inc = float(rec.get("INCLINATION", 51.64))
                raan = float(rec.get("RA_OF_ASC_NODE", 0.0))
                mm = float(rec["MEAN_MOTION"])
                n_rad_s = mm * 2.0 * math.pi / 86400.0
                a_km = (MU_KM3_S2 / max(1e-12, n_rad_s * n_rad_s)) ** (1.0 / 3.0)
                alt_km = max(120.0, a_km - RE_KM)
                r0, v0 = state_from_latlon(
                    0.0, raan % 360.0 - 180.0, alt_km, inc, ascending=True
                )
                return {
                    "name": str(rec.get("OBJECT_NAME") or "LIVE-OMM"),
                    "r0": r0,
                    "v0": v0,
                }
        except (json.JSONDecodeError, TypeError, ValueError):
            return None

    return None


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

    # Lightweight procedural continent relief for fast offline 3D orientation cue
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
            "text": "2D Real-Time Ground Track Plane",
            "font": {"color": "#f8fafc", "size": 14},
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
            "text": "3D Real-Time Orbital Plane (ECEF Globe)",
            "font": {"color": "#f8fafc", "size": 14},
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


def _resolve_initial_state() -> tuple[str, np.ndarray, np.ndarray]:
    mode = st.session_state.get("lt_input_mode", "Lat / Lon / Altitude")
    sat_name = str(
        st.session_state.get("lt_sat_name", "SAT-LIVE") or "SAT-LIVE"
    ).strip()

    if mode == "Latest Fetch (TLE / OEM / OMM)":
        fetched = _extract_fetch_state()
        if fetched is not None:
            return fetched["name"], fetched["r0"], fetched["v0"]
        st.warning(
            "No fetched TLE/OEM/OMM in session yet — using Lat/Lon fallback values below."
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
        return sat_name, r0, v0

    lat = float(st.session_state.get("lt_lat_deg", DEFAULT_SAT_LAT))
    lon = float(st.session_state.get("lt_lon_deg", DEFAULT_SAT_LON))
    alt = float(st.session_state.get("lt_alt_km", DEFAULT_SAT_ALT_KM))
    inc = float(st.session_state.get("lt_inc_deg", DEFAULT_INC_DEG))
    asc = st.session_state.get("lt_pass_dir", "Ascending (NE)") == "Ascending (NE)"
    r0, v0 = state_from_latlon(lat, lon, alt, inc, ascending=asc)
    return sat_name, r0, v0


def _draw_live_view() -> None:
    if "lt_anchor_wall_s" not in st.session_state:
        st.session_state["lt_anchor_wall_s"] = time.time()
    if "lt_anchor_utc" not in st.session_state:
        st.session_state["lt_anchor_utc"] = datetime.now(timezone.utc)

    sat_name, r0, v0 = _resolve_initial_state()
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

    sim_utc = st.session_state["lt_anchor_utc"] + timedelta(seconds=dt_sim_s)
    _r_eci_now, v_eci_now, r_ecef_now = propagate_two_body(r0, v0, dt_sim_s)
    lat_now, lon_now, alt_now = ecef_to_latlonalt(r_ecef_now)
    spd_kms = float(np.linalg.norm(v_eci_now))
    period_s = orbital_period_s(r0, v0)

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

    past_span_s = min(1200.0, 0.35 * period_s)
    fut_span_s = min(period_s, 14400.0)
    t_past = np.linspace(dt_sim_s - past_span_s, dt_sim_s, 45)
    t_fut = np.linspace(dt_sim_s, dt_sim_s + fut_span_s, 100)
    past_pts = [
        ecef_to_latlonalt(propagate_two_body(r0, v0, float(t))[2]) for t in t_past
    ]
    fut_pts = [
        ecef_to_latlonalt(propagate_two_body(r0, v0, float(t))[2]) for t in t_fut
    ]

    # Closed inertial ring rotated to Earth-fixed frame at current epoch dt_sim_s
    ang_now = OMEGA_EARTH_RAD_S * dt_sim_s
    c_n, s_n = math.cos(ang_now), math.sin(ang_now)
    t_ring = np.linspace(0.0, period_s, 110)
    ring_ecef = np.array(
        [
            [c_n * p[0] + s_n * p[1], -s_n * p[0] + c_n * p[1], p[2]]
            for p in (propagate_two_body(r0, v0, float(t))[0] for t in t_ring)
        ],
        dtype=float,
    )
    fp_lat, fp_lon, _cap_deg = footprint_latlon(lat_now, lon_now, alt_now, n_pts=88)

    col_2d, col_3d = st.columns(2)
    with col_2d:
        fig_2d = _build_2d_figure(
            sat_name,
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
            sat_name, r_ecef_now, ring_ecef, fp_lat, fp_lon, obs_lat, obs_lon, in_view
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
        "Live 2D & 3D Real-Time Satellite Tracker (Direct Location Input)",
        expanded=True,
    ):
        c_mode, c_name, c_live, c_rate, c_warp, c_btn = st.columns(
            [2.2, 1.3, 1.0, 1.0, 1.1, 1.1]
        )
        mode = c_mode.selectbox(
            "Satellite Location Source",
            [
                "Lat / Lon / Altitude",
                "Cartesian (X, Y, Z, Vx, Vy, Vz)",
                "Latest Fetch (TLE / OEM / OMM)",
            ],
            key="lt_input_mode",
        )
        c_name.text_input("Satellite Name", value="SAT-LIVE", key="lt_sat_name")
        is_live = c_live.toggle("Live Tracking", value=True, key="lt_is_live")
        rate_s = c_rate.selectbox(
            "Update (s)", ["1.0 s", "2.0 s", "5.0 s"], index=1, key="lt_rate_s"
        )
        c_warp.selectbox(
            "Time Warp", ["1x", "10x", "60x", "300x"], index=2, key="lt_time_warp"
        )
        c_btn.write("")
        c_btn.button(
            "Re-Anchor t=0",
            width="stretch",
            key="lt_reanchor_btn",
            on_click=_reset_anchor,
        )

        if mode == "Lat / Lon / Altitude":
            p1, p2, p3, p4, p5, p6, p7 = st.columns(7)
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
                "Inclination (deg)",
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
            q1, q2, q3, q4, q5, q6 = st.columns(6)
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
        else:
            o1, o2 = st.columns(2)
            o1.number_input(
                "Observer Lat (deg N)",
                -90.0,
                90.0,
                DEFAULT_OBS_LAT,
                0.5,
                key="lt_obs_lat",
            )
            o2.number_input(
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
