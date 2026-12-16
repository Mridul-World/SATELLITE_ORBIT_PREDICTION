"""Impulsive Delta-V maneuvers, ground-station pass windows, and eclipse detection."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from src.input_handlers.models import EphemerisState


def compute_impulsive_delta_v_inertial(
    state: EphemerisState,
    dv_x: float,
    dv_y: float,
    dv_z: float,
    mode: str = "VNC",
) -> tuple[float, float, float]:
    """Transform a Delta-V vector (VNC, LVLH, or INERTIAL) into inertial m/s."""
    m_key = mode.strip().upper()
    if m_key == "INERTIAL":
        return (float(dv_x), float(dv_y), float(dv_z))

    rx, ry, rz = state.position_m.x, state.position_m.y, state.position_m.z
    vx, vy, vz = state.velocity_m_s.x, state.velocity_m_s.y, state.velocity_m_s.z

    r_mag = math.sqrt(rx * rx + ry * ry + rz * rz)
    v_mag = math.sqrt(vx * vx + vy * vy + vz * vz)
    if r_mag == 0.0 or v_mag == 0.0:
        return (float(dv_x), float(dv_y), float(dv_z))

    # Velocity unit vector (V)
    ux, uy, uz = vx / v_mag, vy / v_mag, vz / v_mag
    # Orbit normal unit vector (N = r x v / |r x v|)
    hx = ry * vz - rz * vy
    hy = rz * vx - rx * vz
    hz = rx * vy - ry * vx
    h_mag = math.sqrt(hx * hx + hy * hy + hz * hz)
    nx, ny, nz = hx / h_mag, hy / h_mag, hz / h_mag

    if m_key == "VNC":
        # Co-normal unit vector (C = V x N)
        cx = uy * nz - uz * ny
        cy = uz * nx - ux * nz
        cz = ux * ny - uy * nx
        # dv_x = along-track (V), dv_y = cross-track/normal (N), dv_z = co-normal (C)
        return (
            dv_x * ux + dv_y * nx + dv_z * cx,
            dv_x * uy + dv_y * ny + dv_z * cy,
            dv_x * uz + dv_y * nz + dv_z * cz,
        )

    # LVLH: radial outward (R), along-track/transverse (T), normal (H)
    rx_u, ry_u, rz_u = rx / r_mag, ry / r_mag, rz / r_mag
    tx_u = ny * rz_u - nz * ry_u
    ty_u = nz * rx_u - nx * rz_u
    tz_u = nx * ry_u - ny * rx_u
    return (
        dv_x * rx_u + dv_y * tx_u + dv_z * nx,
        dv_x * ry_u + dv_y * ty_u + dv_z * ny,
        dv_x * rz_u + dv_y * tz_u + dv_z * nz,
    )


def _parse_iso_utc(epoch_str: str) -> datetime:
    cleaned = epoch_str.strip()
    dt = datetime.fromisoformat(
        cleaned[:-1] + "+00:00" if cleaned.endswith("Z") else cleaned
    )
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def compute_ground_station_passes(
    states: list[EphemerisState],
    lat_deg: float,
    lon_deg: float,
    alt_m: float,
    min_elevation_deg: float = 10.0,
) -> pd.DataFrame:
    """Compute topocentric elevation and AOS/LOS pass intervals for a ground station."""
    if len(states) < 2:
        return pd.DataFrame()

    r_eq = 6_378_137.0
    f = 1.0 / 298.257223563
    e2 = f * (2.0 - f)

    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    n_val = r_eq / math.sqrt(1.0 - e2 * math.sin(lat) ** 2)

    sx = (n_val + alt_m) * math.cos(lat) * math.cos(lon)
    sy = (n_val + alt_m) * math.cos(lat) * math.sin(lon)
    sz = (n_val * (1.0 - e2) + alt_m) * math.sin(lat)

    # Topocentric East, North, Up unit vectors in ECEF-like frame
    east = (-math.sin(lon), math.cos(lon), 0.0)
    north = (
        -math.sin(lat) * math.cos(lon),
        -math.sin(lat) * math.sin(lon),
        math.cos(lat),
    )
    up = (
        math.cos(lat) * math.cos(lon),
        math.cos(lat) * math.sin(lon),
        math.sin(lat),
    )

    t0 = _parse_iso_utc(states[0].epoch)
    omega_e = 7.2921150e-5  # rad/s

    elevations: list[tuple[datetime, float, float]] = []
    for st in states:
        dt = _parse_iso_utc(st.epoch)
        sec = (dt - t0).total_seconds()
        theta = omega_e * sec
        ct, st_sin = math.cos(theta), math.sin(theta)
        # Rotate inertial state into Earth-fixed frame using Earth rotation angle
        px = st.position_m.x * ct + st.position_m.y * st_sin
        py = -st.position_m.x * st_sin + st.position_m.y * ct
        pz = st.position_m.z

        dx, dy, dz = px - sx, py - sy, pz - sz
        rng = math.sqrt(dx * dx + dy * dy + dz * dz)
        if rng == 0.0:
            continue

        e_comp = dx * east[0] + dy * east[1] + dz * east[2]
        n_comp = dx * north[0] + dy * north[1] + dz * north[2]
        u_comp = dx * up[0] + dy * up[1] + dz * up[2]

        el_deg = math.degrees(math.asin(max(-1.0, min(1.0, u_comp / rng))))
        az_deg = (math.degrees(math.atan2(e_comp, n_comp)) + 360.0) % 360.0
        elevations.append((dt, el_deg, az_deg))

    passes: list[dict[str, Any]] = []
    in_pass = False
    aos_dt: datetime | None = None
    max_el = -90.0
    max_az = 0.0

    for dt, el, az in elevations:
        if el >= min_elevation_deg:
            if not in_pass:
                in_pass = True
                aos_dt = dt
                max_el = el
                max_az = az
            elif el > max_el:
                max_el = el
                max_az = az
        elif in_pass and aos_dt is not None:
            dur_min = (dt - aos_dt).total_seconds() / 60.0
            passes.append(
                {
                    "aos_utc": aos_dt.isoformat().replace("+00:00", "Z"),
                    "los_utc": dt.isoformat().replace("+00:00", "Z"),
                    "duration_min": round(dur_min, 2),
                    "max_elevation_deg": round(max_el, 2),
                    "azimuth_at_max_deg": round(max_az, 1),
                }
            )
            in_pass = False
            aos_dt = None
            max_el = -90.0

    if in_pass and aos_dt is not None:
        end_dt = elevations[-1][0]
        passes.append(
            {
                "aos_utc": aos_dt.isoformat().replace("+00:00", "Z"),
                "los_utc": end_dt.isoformat().replace("+00:00", "Z"),
                "duration_min": round((end_dt - aos_dt).total_seconds() / 60.0, 2),
                "max_elevation_deg": round(max_el, 2),
                "azimuth_at_max_deg": round(max_az, 1),
            }
        )

    return pd.DataFrame(passes)


def compute_eclipse_windows(states: list[EphemerisState]) -> pd.DataFrame:
    """Compute cylindrical Earth shadow (umbra) intervals along the trajectory."""
    if len(states) < 2:
        return pd.DataFrame()

    r_earth = 6_378_137.0
    t0 = _parse_iso_utc(states[0].epoch)
    mean_motion_sun = 2.0 * math.pi / (365.25 * 86400.0)
    obliquity = math.radians(23.439)

    in_eclipse = False
    start_dt: datetime | None = None
    windows: list[dict[str, Any]] = []

    for st in states:
        dt = _parse_iso_utc(st.epoch)
        sec = (dt - t0).total_seconds()
        lam = mean_motion_sun * sec
        # Unit vector from Earth to Sun in GCRF
        sx = math.cos(lam)
        sy = math.sin(lam) * math.cos(obliquity)
        sz = math.sin(lam) * math.sin(obliquity)

        px, py, pz = st.position_m.x, st.position_m.y, st.position_m.z
        proj = px * sx + py * sy + pz * sz
        perp_sq = max(0.0, (px * px + py * py + pz * pz) - proj * proj)
        eclipsed = (proj < 0.0) and (math.sqrt(perp_sq) < r_earth)

        if eclipsed and not in_eclipse:
            in_eclipse = True
            start_dt = dt
        elif not eclipsed and in_eclipse and start_dt is not None:
            windows.append(
                {
                    "eclipse_entry_utc": start_dt.isoformat().replace("+00:00", "Z"),
                    "eclipse_exit_utc": dt.isoformat().replace("+00:00", "Z"),
                    "duration_min": round((dt - start_dt).total_seconds() / 60.0, 2),
                }
            )
            in_eclipse = False
            start_dt = None

    if in_eclipse and start_dt is not None:
        end_dt = _parse_iso_utc(states[-1].epoch)
        windows.append(
            {
                "eclipse_entry_utc": start_dt.isoformat().replace("+00:00", "Z"),
                "eclipse_exit_utc": end_dt.isoformat().replace("+00:00", "Z"),
                "duration_min": round((end_dt - start_dt).total_seconds() / 60.0, 2),
            }
        )

    return pd.DataFrame(windows)
