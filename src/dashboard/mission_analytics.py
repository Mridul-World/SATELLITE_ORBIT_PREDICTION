from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

import plotly.graph_objects as go

_LOGGER = logging.getLogger(__name__)

WGS84_A_M = 6378137.0
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)

PRESET_GROUND_STATIONS: dict[str, dict[str, float | str]] = {
    "Chennai / Thaiyur (Local)": {
        "name": "Chennai / Thaiyur",
        "lat_deg": 12.7830,
        "lon_deg": 80.2200,
        "alt_m": 20.0,
    },
    "ISRO ISTRAC — Bengaluru": {
        "name": "ISRO ISTRAC Bengaluru",
        "lat_deg": 13.0340,
        "lon_deg": 77.5110,
        "alt_m": 920.0,
    },
    "ISRO SDSC — Sriharikota": {
        "name": "ISRO SDSC Sriharikota",
        "lat_deg": 13.7199,
        "lon_deg": 80.2304,
        "alt_m": 10.0,
    },
    "ISRO ISTRAC — Port Blair": {
        "name": "ISRO ISTRAC Port Blair",
        "lat_deg": 11.6234,
        "lon_deg": 92.7265,
        "alt_m": 40.0,
    },
    "NASA DSN — Goldstone": {
        "name": "NASA DSN Goldstone",
        "lat_deg": 35.4267,
        "lon_deg": -116.8900,
        "alt_m": 1000.0,
    },
    "ESA — Svalbard (SvalSat)": {
        "name": "ESA Svalbard",
        "lat_deg": 78.2298,
        "lon_deg": 15.4078,
        "alt_m": 458.0,
    },
    "Custom Ground Station": {
        "name": "Custom Station",
        "lat_deg": 13.0827,
        "lon_deg": 80.2707,
        "alt_m": 15.0,
    },
}


@dataclass(frozen=True)
class GroundStationPass:
    """Single visibility pass over a ground station."""

    pass_index: int
    station_name: str
    aos_utc: str
    max_el_utc: str
    los_utc: str
    duration_s: float
    max_elevation_deg: float
    aos_azimuth_deg: float
    los_azimuth_deg: float
    detector_engine: str


def parse_iso_utc(epoch_str: str) -> datetime:
    """Parse an ISO-8601 epoch string into a timezone-aware UTC datetime."""
    raw = str(epoch_str).strip()
    iso = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
    dt_val = datetime.fromisoformat(iso)
    if dt_val.tzinfo is None:
        return dt_val.replace(tzinfo=timezone.utc)
    return dt_val.astimezone(timezone.utc)


def gmst_radians(dt_utc: datetime) -> float:
    """Compute Greenwich Mean Sidereal Time (radians) from UTC datetime."""
    jd = dt_utc.timestamp() / 86400.0 + 2440587.5
    d_ut1 = jd - 2451545.0
    t_cent = d_ut1 / 36525.0
    gmst_deg = (
        280.46061837
        + 360.98564736629 * d_ut1
        + 0.000387933 * t_cent * t_cent
        - (t_cent**3) / 38710000.0
    ) % 360.0
    return math.radians(gmst_deg)


def to_ecef_m(
    x_m: float,
    y_m: float,
    z_m: float,
    dt_utc: datetime,
    frame_name: str = "GCRF",
) -> tuple[float, float, float]:
    """Convert ECI or ECEF Cartesian position (meters) to ECEF (meters)."""
    frame_up = (frame_name or "GCRF").upper()
    if any(tok in frame_up for tok in ("ITRF", "ECEF", "FIXED", "WGS")):
        return x_m, y_m, z_m
    theta = gmst_radians(dt_utc)
    c_t = math.cos(theta)
    s_t = math.sin(theta)
    return (x_m * c_t + y_m * s_t, -x_m * s_t + y_m * c_t, z_m)


def xyz_to_geodetic_lat_lon_alt(
    x_m: float,
    y_m: float,
    z_m: float,
    dt_utc: datetime,
    frame_name: str = "GCRF",
) -> tuple[float, float, float]:
    """Convert Cartesian position (meters) to WGS84 (lat_deg, lon_deg, alt_km)."""
    xe, ye, ze = to_ecef_m(x_m, y_m, z_m, dt_utc, frame_name)
    p = math.hypot(xe, ye)
    lon_deg = math.degrees(math.atan2(ye, xe))
    if p < 1e-6:
        lat_deg = 90.0 if ze >= 0.0 else -90.0
        alt_km = (abs(ze) - WGS84_A_M * (1.0 - WGS84_F)) / 1000.0
        return lat_deg, lon_deg, alt_km

    lat = math.atan2(ze, p * (1.0 - WGS84_E2))
    for _ in range(6):
        sin_lat = math.sin(lat)
        n_val = WGS84_A_M / math.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
        lat = math.atan2(ze + WGS84_E2 * n_val * sin_lat, p)

    sin_lat = math.sin(lat)
    cos_lat = math.cos(lat)
    n_val = WGS84_A_M / math.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
    if abs(cos_lat) > 1e-6:
        alt_m = p / cos_lat - n_val
    else:
        alt_m = abs(ze) / abs(sin_lat) - n_val * (1.0 - WGS84_E2)
    return math.degrees(lat), lon_deg, alt_m / 1000.0


def geodetic_to_ecef_m(
    lat_deg: float, lon_deg: float, alt_m: float
) -> tuple[float, float, float]:
    """Convert WGS84 geodetic coordinates to ECEF meters."""
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    sin_lat = math.sin(lat)
    cos_lat = math.cos(lat)
    n_val = WGS84_A_M / math.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
    x = (n_val + alt_m) * cos_lat * math.cos(lon)
    y = (n_val + alt_m) * cos_lat * math.sin(lon)
    z = (n_val * (1.0 - WGS84_E2) + alt_m) * sin_lat
    return x, y, z


def format_lat_lon(lat_deg: float, lon_deg: float) -> tuple[str, str]:
    """Format latitude and longitude with hemisphere labels."""
    lat_h = "N" if lat_deg >= 0.0 else "S"
    lon_h = "E" if lon_deg >= 0.0 else "W"
    return f"{abs(lat_deg):.2f}° {lat_h}", f"{abs(lon_deg):.2f}° {lon_h}"


def state_metrics_dict(
    px: float,
    py: float,
    pz: float,
    vx: float,
    vy: float,
    vz: float,
    elapsed_hr: float,
    dt_utc: datetime,
    frame_name: str = "GCRF",
) -> dict[str, Any]:
    """Build structured telemetry metrics for a Cartesian state."""
    r_km = math.sqrt(px * px + py * py + pz * pz) / 1000.0
    speed_km_s = math.sqrt(vx * vx + vy * vy + vz * vz) / 1000.0
    lat_deg, lon_deg, alt_km = xyz_to_geodetic_lat_lon_alt(
        px, py, pz, dt_utc, frame_name
    )
    lat_str, lon_str = format_lat_lon(lat_deg, lon_deg)
    return {
        "x_km": px / 1000.0,
        "y_km": py / 1000.0,
        "z_km": pz / 1000.0,
        "vx_km_s": vx / 1000.0,
        "vy_km_s": vy / 1000.0,
        "vz_km_s": vz / 1000.0,
        "radius_km": r_km,
        "alt_km": alt_km,
        "speed_km_s": speed_km_s,
        "elapsed_hr": elapsed_hr,
        "lat_deg": lat_deg,
        "lon_deg": lon_deg,
        "lat_str": lat_str,
        "lon_str": lon_str,
    }


def interpolate_state_at(
    states: list[Any],
    epochs_dt: list[datetime],
    target_dt: datetime,
    frame_name: str = "GCRF",
) -> tuple[dict[str, Any] | None, str]:
    """Interpolate position, velocity, altitude, speed, and Lat/Lon at target_dt."""
    if not states or not epochs_dt:
        return None, "No ephemeris states available."
    t_start = epochs_dt[0]
    t_end = epochs_dt[-1]
    if target_dt < t_start:
        delta_hr = (t_start - target_dt).total_seconds() / 3600.0
        msg = (
            f"Target is {delta_hr:.2f} hr BEFORE start "
            f"({t_start:%Y-%m-%d %H:%M:%S} UTC)."
        )
        return None, msg
    if target_dt > t_end:
        delta_hr = (target_dt - t_end).total_seconds() / 3600.0
        msg = f"Target is {delta_hr:.2f} hr AFTER end ({t_end:%Y-%m-%d %H:%M:%S} UTC)."
        return None, msg

    lo = 0
    hi = len(epochs_dt) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if epochs_dt[mid] < target_dt:
            lo = mid + 1
        else:
            hi = mid

    if lo == 0 or epochs_dt[lo] == target_dt:
        s = states[lo]
        px, py, pz = s.position_m.x, s.position_m.y, s.position_m.z
        vx, vy, vz = s.velocity_m_s.x, s.velocity_m_s.y, s.velocity_m_s.z
        mode = "Exact sample"
    else:
        s0 = states[lo - 1]
        s1 = states[lo]
        span = (epochs_dt[lo] - epochs_dt[lo - 1]).total_seconds()
        frac = (
            (target_dt - epochs_dt[lo - 1]).total_seconds() / span
            if span > 0.0
            else 0.0
        )
        px = s0.position_m.x + frac * (s1.position_m.x - s0.position_m.x)
        py = s0.position_m.y + frac * (s1.position_m.y - s0.position_m.y)
        pz = s0.position_m.z + frac * (s1.position_m.z - s0.position_m.z)
        vx = s0.velocity_m_s.x + frac * (s1.velocity_m_s.x - s0.velocity_m_s.x)
        vy = s0.velocity_m_s.y + frac * (s1.velocity_m_s.y - s0.velocity_m_s.y)
        vz = s0.velocity_m_s.z + frac * (s1.velocity_m_s.z - s0.velocity_m_s.z)
        mode = "Interpolated"

    elapsed_hr = (target_dt - t_start).total_seconds() / 3600.0
    return (
        state_metrics_dict(px, py, pz, vx, vy, vz, elapsed_hr, target_dt, frame_name),
        mode,
    )


def split_antimeridian_track(
    lats: list[float], lons: list[float]
) -> tuple[list[float | None], list[float | None]]:
    """Insert None breaks on +/-180 deg longitude crossings for clean 2D lines."""
    out_lats: list[float | None] = []
    out_lons: list[float | None] = []
    for idx, (lat, lon) in enumerate(zip(lats, lons)):
        if idx > 0 and abs(lon - lons[idx - 1]) > 180.0:
            out_lats.append(None)
            out_lons.append(None)
        out_lats.append(lat)
        out_lons.append(lon)
    return out_lats, out_lons


def _compute_az_el_enu(
    sat_ecef_m: tuple[float, float, float],
    station_lat_deg: float,
    station_lon_deg: float,
    station_alt_m: float,
) -> tuple[float, float]:
    """Compute topocentric (azimuth_deg, elevation_deg) via WGS84 ENU."""
    sx, sy, sz = geodetic_to_ecef_m(station_lat_deg, station_lon_deg, station_alt_m)
    dx = sat_ecef_m[0] - sx
    dy = sat_ecef_m[1] - sy
    dz = sat_ecef_m[2] - sz

    lat = math.radians(station_lat_deg)
    lon = math.radians(station_lon_deg)
    sin_lat, cos_lat = math.sin(lat), math.cos(lat)
    sin_lon, cos_lon = math.sin(lon), math.cos(lon)

    east = -sin_lon * dx + cos_lon * dy
    north = -sin_lat * cos_lon * dx - sin_lat * sin_lon * dy + cos_lat * dz
    up = cos_lat * cos_lon * dx + cos_lat * sin_lon * dy + sin_lat * dz

    horiz = math.hypot(east, north)
    el_deg = math.degrees(math.atan2(up, horiz))
    az_deg = math.degrees(math.atan2(east, north)) % 360.0
    return az_deg, el_deg


def _predict_passes_orekit_elevation_detector(
    states: list[Any],
    epochs_dt: list[datetime],
    frame_name: str,
    station_name: str,
    station_lat_deg: float,
    station_lon_deg: float,
    station_alt_m: float,
    min_elevation_deg: float,
) -> list[GroundStationPass] | None:
    """Compute exact AOS/LOS/Max-El passes using Orekit ElevationDetector."""
    if len(states) < 2:
        return []
    try:
        try:
            from src.propagation import orekit_runtime

            for fn_name in (
                "initialize_orekit",
                "ensure_orekit_initialized",
                "init_orekit",
                "start_orekit",
            ):
                init_fn = getattr(orekit_runtime, fn_name, None)
                if callable(init_fn):
                    init_fn()
                    break
        except (ImportError, AttributeError, RuntimeError) as exc:
            _LOGGER.debug("Orekit runtime init skipped: %s", exc)

        from java.util import ArrayList
        from org.hipparchus.geometry.euclidean.threed import Vector3D as JVec3
        from org.orekit.bodies import GeodeticPoint, OneAxisEllipsoid
        from org.orekit.frames import FramesFactory, TopocentricFrame
        from org.orekit.orbits import CartesianOrbit
        from org.orekit.propagation import SpacecraftState
        from org.orekit.propagation.analytical import Ephemeris
        from org.orekit.propagation.events import ElevationDetector, EventsLogger
        from org.orekit.propagation.events.handlers import ContinueOnEvent
        from org.orekit.time import AbsoluteDate, TimeScalesFactory
        from org.orekit.utils import Constants, IERSConventions, PVCoordinates
    except Exception as exc:  # noqa: BLE001
        _LOGGER.debug("Orekit ElevationDetector fallback: %s", exc)
        return None

    try:
        utc = TimeScalesFactory.getUTC()
        frame_up = (frame_name or "GCRF").upper()
        if "ITRF" in frame_up or "ECEF" in frame_up:
            in_frame = FramesFactory.getITRF(IERSConventions.IERS_2010, True)
        elif "EME2000" in frame_up:
            in_frame = FramesFactory.getEME2000()
        elif "TEME" in frame_up:
            in_frame = FramesFactory.getTEME()
        else:
            in_frame = FramesFactory.getGCRF()

        gcrf = FramesFactory.getGCRF()
        itrf = FramesFactory.getITRF(IERSConventions.IERS_2010, True)
        earth = OneAxisEllipsoid(
            Constants.WGS84_EARTH_EQUATORIAL_RADIUS,
            Constants.WGS84_EARTH_FLATTENING,
            itrf,
        )
        geo_pt = GeodeticPoint(
            math.radians(station_lat_deg),
            math.radians(station_lon_deg),
            float(station_alt_m),
        )
        topo = TopocentricFrame(earth, geo_pt, station_name)

        java_states = ArrayList()
        abs_dates: list[Any] = []
        for s, dt_val in zip(states, epochs_dt):
            sec = float(dt_val.second) + float(dt_val.microsecond) / 1e6
            a_date = AbsoluteDate(
                dt_val.year,
                dt_val.month,
                dt_val.day,
                dt_val.hour,
                dt_val.minute,
                sec,
                utc,
            )
            pv_in = PVCoordinates(
                JVec3(
                    float(s.position_m.x),
                    float(s.position_m.y),
                    float(s.position_m.z),
                ),
                JVec3(
                    float(s.velocity_m_s.x),
                    float(s.velocity_m_s.y),
                    float(s.velocity_m_s.z),
                ),
            )
            if not in_frame.equals(gcrf):
                pv_gcrf = in_frame.getTransformTo(gcrf, a_date).transformPVCoordinates(
                    pv_in
                )
            else:
                pv_gcrf = pv_in
            orbit = CartesianOrbit(pv_gcrf, gcrf, a_date, Constants.WGS84_EARTH_MU)
            java_states.add(SpacecraftState(orbit))
            abs_dates.append(a_date)

        interp_pts = min(4, len(states))
        eph = Ephemeris(java_states, interp_pts)

        min_el_rad = math.radians(float(min_elevation_deg))
        detector = (
            ElevationDetector(topo)
            .withMaxCheck(30.0)
            .withThreshold(1e-3)
            .withConstantElevation(min_el_rad)
            .withHandler(ContinueOnEvent())
        )
        events_logger = EventsLogger()
        eph.addEventDetector(events_logger.monitorDetector(detector))

        start_date = abs_dates[0]
        end_date = abs_dates[-1]
        eph.propagate(start_date, end_date)

        logged = events_logger.getLoggedEvents()
        ev_list = [logged.get(i) for i in range(logged.size())]

        def _abs_to_iso(a_dt: Any) -> str:
            delta_s = float(a_dt.durationFrom(start_date))
            dt_py = epochs_dt[0] + timedelta(seconds=delta_s)
            return f"{dt_py:%Y-%m-%d %H:%M:%S} UTC"

        def _state_az_el(st_obj: Any) -> tuple[float, float]:
            pv = st_obj.getPVCoordinates(gcrf)
            a_dt = st_obj.getDate()
            el_deg = math.degrees(topo.getElevation(pv.getPosition(), gcrf, a_dt))
            az_deg = math.degrees(topo.getAzimuth(pv.getPosition(), gcrf, a_dt)) % 360.0
            return az_deg, el_deg

        init_az, init_el = _state_az_el(eph.propagate(start_date))
        open_aos_date: Any | None = start_date if init_el >= min_elevation_deg else None
        open_aos_az: float = init_az

        passes: list[GroundStationPass] = []
        for ev in ev_list:
            ev_state = ev.getState()
            ev_date = ev_state.getDate()
            ev_az, _ = _state_az_el(ev_state)
            if ev.isIncreasing():
                open_aos_date = ev_date
                open_aos_az = ev_az
            elif open_aos_date is not None:
                dur_s = max(0.0, float(ev_date.durationFrom(open_aos_date)))
                best_el = min_elevation_deg
                best_dt = open_aos_date
                n_samples = max(12, min(120, int(dur_s // 5) + 1))
                for k in range(n_samples + 1):
                    probe = open_aos_date.shiftedBy(dur_s * (k / n_samples))
                    _, p_el = _state_az_el(eph.propagate(probe))
                    if p_el > best_el:
                        best_el = p_el
                        best_dt = probe
                passes.append(
                    GroundStationPass(
                        pass_index=len(passes) + 1,
                        station_name=station_name,
                        aos_utc=_abs_to_iso(open_aos_date),
                        max_el_utc=_abs_to_iso(best_dt),
                        los_utc=_abs_to_iso(ev_date),
                        duration_s=dur_s,
                        max_elevation_deg=best_el,
                        aos_azimuth_deg=open_aos_az,
                        los_azimuth_deg=ev_az,
                        detector_engine="Orekit ElevationDetector",
                    )
                )
                open_aos_date = None

        if open_aos_date is not None:
            end_st = eph.propagate(end_date)
            end_az, _ = _state_az_el(end_st)
            dur_s = max(0.0, float(end_date.durationFrom(open_aos_date)))
            best_el = min_elevation_deg
            best_dt = open_aos_date
            n_samples = max(12, min(120, int(dur_s // 5) + 1))
            for k in range(n_samples + 1):
                probe = open_aos_date.shiftedBy(dur_s * (k / n_samples))
                _, p_el = _state_az_el(eph.propagate(probe))
                if p_el > best_el:
                    best_el = p_el
                    best_dt = probe
            passes.append(
                GroundStationPass(
                    pass_index=len(passes) + 1,
                    station_name=station_name,
                    aos_utc=_abs_to_iso(open_aos_date),
                    max_el_utc=_abs_to_iso(best_dt),
                    los_utc=_abs_to_iso(end_date),
                    duration_s=dur_s,
                    max_elevation_deg=best_el,
                    aos_azimuth_deg=open_aos_az,
                    los_azimuth_deg=end_az,
                    detector_engine="Orekit ElevationDetector",
                )
            )
        return passes
    except Exception as exc:  # noqa: BLE001
        _LOGGER.debug("Orekit ElevationDetector fallback: %s", exc)
        return None


def _predict_passes_analytical_fallback(
    states: list[Any],
    epochs_dt: list[datetime],
    frame_name: str,
    station_name: str,
    station_lat_deg: float,
    station_lon_deg: float,
    station_alt_m: float,
    min_elevation_deg: float,
) -> list[GroundStationPass]:
    """Sub-second bisection ENU pass predictor fallback when JVM is unavailable."""
    if len(states) < 2:
        return []

    def _eval_at(dt_val: datetime) -> tuple[float, float]:
        info, _ = interpolate_state_at(states, epochs_dt, dt_val, frame_name)
        if info is None:
            return 0.0, -90.0
        ecef = to_ecef_m(
            info["x_km"] * 1000.0,
            info["y_km"] * 1000.0,
            info["z_km"] * 1000.0,
            dt_val,
            frame_name,
        )
        return _compute_az_el_enu(ecef, station_lat_deg, station_lon_deg, station_alt_m)

    def _bisect_crossing(t_a: datetime, t_b: datetime, rising: bool) -> datetime:
        lo_t, hi_t = t_a, t_b
        for _ in range(18):
            mid_t = lo_t + (hi_t - lo_t) / 2
            _, el_m = _eval_at(mid_t)
            above = el_m >= min_elevation_deg
            if (rising and above) or (not rising and not above):
                hi_t = mid_t
            else:
                lo_t = mid_t
        return lo_t + (hi_t - lo_t) / 2

    t0 = epochs_dt[0]
    t_end = epochs_dt[-1]
    total_s = (t_end - t0).total_seconds()
    step_s = min(30.0, max(5.0, total_s / 3000.0))

    probe_times: list[datetime] = []
    cur = 0.0
    while cur < total_s:
        probe_times.append(t0 + timedelta(seconds=cur))
        cur += step_s
    probe_times.append(t_end)

    az_els = [_eval_at(dt_v) for dt_v in probe_times]
    passes: list[GroundStationPass] = []

    in_pass = az_els[0][1] >= min_elevation_deg
    aos_dt: datetime | None = probe_times[0] if in_pass else None
    aos_az = az_els[0][0]
    best_el = az_els[0][1]
    best_dt = probe_times[0]

    for idx in range(1, len(probe_times)):
        t_prev, t_cur = probe_times[idx - 1], probe_times[idx]
        _, el_cur = az_els[idx]
        above = el_cur >= min_elevation_deg

        if not in_pass and above:
            aos_dt = _bisect_crossing(t_prev, t_cur, rising=True)
            aos_az, _ = _eval_at(aos_dt)
            best_el = el_cur
            best_dt = t_cur
            in_pass = True
        elif in_pass and above:
            if el_cur > best_el:
                best_el = el_cur
                best_dt = t_cur
        elif in_pass and not above and aos_dt is not None:
            los_dt = _bisect_crossing(t_prev, t_cur, rising=False)
            los_az, _ = _eval_at(los_dt)
            dur_s = max(0.0, (los_dt - aos_dt).total_seconds())
            passes.append(
                GroundStationPass(
                    pass_index=len(passes) + 1,
                    station_name=station_name,
                    aos_utc=f"{aos_dt:%Y-%m-%d %H:%M:%S} UTC",
                    max_el_utc=f"{best_dt:%Y-%m-%d %H:%M:%S} UTC",
                    los_utc=f"{los_dt:%Y-%m-%d %H:%M:%S} UTC",
                    duration_s=dur_s,
                    max_elevation_deg=best_el,
                    aos_azimuth_deg=aos_az,
                    los_azimuth_deg=los_az,
                    detector_engine="WGS84 ENU Analytical",
                )
            )
            in_pass = False
            aos_dt = None

    if in_pass and aos_dt is not None:
        los_dt = probe_times[-1]
        los_az = az_els[-1][0]
        dur_s = max(0.0, (los_dt - aos_dt).total_seconds())
        passes.append(
            GroundStationPass(
                pass_index=len(passes) + 1,
                station_name=station_name,
                aos_utc=f"{aos_dt:%Y-%m-%d %H:%M:%S} UTC",
                max_el_utc=f"{best_dt:%Y-%m-%d %H:%M:%S} UTC",
                los_utc=f"{los_dt:%Y-%m-%d %H:%M:%S} UTC",
                duration_s=dur_s,
                max_elevation_deg=best_el,
                aos_azimuth_deg=aos_az,
                los_azimuth_deg=los_az,
                detector_engine="WGS84 ENU Analytical",
            )
        )
    return passes


def predict_ground_station_passes(
    states: list[Any],
    epochs_dt: list[datetime],
    frame_name: str,
    station_name: str,
    station_lat_deg: float,
    station_lon_deg: float,
    station_alt_m: float = 0.0,
    min_elevation_deg: float = 10.0,
    prefer_orekit: bool = True,
) -> list[GroundStationPass]:
    """Predict ground-station AOS/LOS visibility passes (Orekit ElevationDetector)."""
    if prefer_orekit:
        orekit_passes = _predict_passes_orekit_elevation_detector(
            states=states,
            epochs_dt=epochs_dt,
            frame_name=frame_name,
            station_name=station_name,
            station_lat_deg=station_lat_deg,
            station_lon_deg=station_lon_deg,
            station_alt_m=station_alt_m,
            min_elevation_deg=min_elevation_deg,
        )
        if orekit_passes is not None:
            return orekit_passes

    return _predict_passes_analytical_fallback(
        states=states,
        epochs_dt=epochs_dt,
        frame_name=frame_name,
        station_name=station_name,
        station_lat_deg=station_lat_deg,
        station_lon_deg=station_lon_deg,
        station_alt_m=station_alt_m,
        min_elevation_deg=min_elevation_deg,
    )


def build_ground_track_figure(
    states: list[Any],
    epochs_dt: list[datetime],
    frame_name: str = "GCRF",
    track_name: str = "SATELLITE",
    target_info: dict[str, Any] | None = None,
    station: dict[str, Any] | None = None,
    max_points: int = 1200,
    window_mode: str = "Auto",
    target_dt_utc: datetime | None = None,
    projection_type: str = "equirectangular",
) -> go.Figure:
    """Build a clean, Hermite-smoothed 2D Plotly Geo world ground-track map."""
    import math as _math
    from datetime import timedelta as _td

    ist_delta = _td(hours=5, minutes=30)
    mu_earth = 3.986004418e14
    r_earth_m = 6_378_137.0

    t0_dt = epochs_dt[0]
    t_end_dt = epochs_dt[-1]
    total_span_s = max(0.0, (t_end_dt - t0_dt).total_seconds())

    # Estimate orbital period from reference state (vis-viva)
    ref_s = states[len(states) // 2] if states else None
    period_s = 5700.0
    if ref_s is not None and hasattr(ref_s, "position_m") and hasattr(ref_s, "velocity_m_s"):
        rx, ry, rz = ref_s.position_m.x, ref_s.position_m.y, ref_s.position_m.z
        vx, vy, vz = ref_s.velocity_m_s.x, ref_s.velocity_m_s.y, ref_s.velocity_m_s.z
        r_m = _math.sqrt(rx * rx + ry * ry + rz * rz)
        v2 = vx * vx + vy * vy + vz * vz
        inv_a = (2.0 / r_m - v2 / mu_earth) if r_m > 1.0 else 0.0
        if inv_a > 1e-12:
            a_m = 1.0 / inv_a
            if 6_400_000.0 <= a_m <= 500_000_000.0:
                period_s = 2.0 * _math.pi * _math.sqrt((a_m ** 3) / mu_earth)

    if target_dt_utc is not None:
        anchor_dt = target_dt_utc
    elif target_info is not None and "elapsed_hr" in target_info:
        anchor_dt = t0_dt + _td(hours=float(target_info["elapsed_hr"]))
    else:
        anchor_dt = t0_dt
    anchor_dt = min(max(anchor_dt, t0_dt), t_end_dt)

    wm = str(window_mode or "Auto")
    span_orbits = total_span_s / max(1.0, period_s)

    def _window_around(dur_s: float) -> tuple[datetime, datetime]:
        if total_span_s <= dur_s:
            return t0_dt, t_end_dt
        half = 0.5 * dur_s
        ws = anchor_dt - _td(seconds=half)
        we = anchor_dt + _td(seconds=half)
        if ws < t0_dt:
            ws = t0_dt
            we = min(t_end_dt, t0_dt + _td(seconds=dur_s))
        elif we > t_end_dt:
            we = t_end_dt
            ws = max(t0_dt, t_end_dt - _td(seconds=dur_s))
        return ws, we

    if wm.startswith("1 Orbit"):
        w_start, w_end = _window_around(period_s)
        win_label = f"1 Orbit (~{period_s / 60.0:.0f} min)"
    elif wm.startswith("2 Orbit"):
        w_start, w_end = _window_around(2.0 * period_s)
        win_label = f"2 Orbits (~{2.0 * period_s / 60.0:.0f} min)"
    elif wm.startswith("6 Hour"):
        w_start, w_end = _window_around(6.0 * 3600.0)
        win_label = "6 Hours"
    elif wm.startswith("1 Day"):
        w_start, w_end = _window_around(86400.0)
        win_label = "1 Day (24 hr)"
    elif wm.startswith("Full"):
        w_start, w_end = t0_dt, t_end_dt
        win_label = f"Full Track ({span_orbits:.1f} orbits)"
    else:
        if span_orbits <= 3.0:
            w_start, w_end = t0_dt, t_end_dt
            win_label = f"Full Track ({span_orbits:.1f} orbits)"
        else:
            w_start, w_end = _window_around(period_s)
            win_label = f"1 Orbit (~{period_s / 60.0:.0f} min)"

    win_span_s = max(0.0, (w_end - w_start).total_seconds())
    win_orbits = win_span_s / max(1.0, period_s)
    is_dense_full = wm.startswith("Full") and win_orbits > 12.0
    if is_dense_full:
        target_pts = min(4500, max(int(max_points), int(win_orbits * 28)))
    else:
        target_pts = min(max(int(max_points), 1800), max(220, int(win_orbits * 220)))

    t_arr = [(e - t0_dt).total_seconds() for e in epochs_dt]
    t_ws = max(0.0, (w_start - t0_dt).total_seconds())
    t_we = min(t_arr[-1] if t_arr else 0.0, (w_end - t0_dt).total_seconds())

    lats: list[float] = []
    lons: list[float] = []
    alts: list[float] = []
    hover_txt: list[str] = []

    if len(states) == 1 or t_we <= t_ws + 1e-6:
        s0 = states[0]
        la, lo, al = xyz_to_geodetic_lat_lon_alt(
            s0.position_m.x, s0.position_m.y, s0.position_m.z, t0_dt, frame_name
        )
        lats, lons, alts = [la], [lo], [al]
        hover_txt = [f"{t0_dt + ist_delta:%Y-%m-%d %H:%M:%S} IST<br>{t0_dt:%H:%M:%S} UTC<br>Alt: {al:.1f} km"]
    else:
        sample_ts = [t_ws + (t_we - t_ws) * k / (target_pts - 1) for k in range(target_pts)]
        idx = 0
        last_seg = len(t_arr) - 2
        for t_q in sample_ts:
            while idx < last_seg and t_arr[idx + 1] < t_q:
                idx += 1
            dt = t_arr[idx + 1] - t_arr[idx]
            s0, s1 = states[idx], states[idx + 1]
            if dt <= 1e-9 or not (hasattr(s0, "velocity_m_s") and hasattr(s1, "velocity_m_s")):
                px, py, pz = s0.position_m.x, s0.position_m.y, s0.position_m.z
            else:
                u = max(0.0, min(1.0, (t_q - t_arr[idx]) / dt))
                u2 = u * u
                u3 = u2 * u
                h00 = 2.0 * u3 - 3.0 * u2 + 1.0
                h10 = u3 - 2.0 * u2 + u
                h01 = -2.0 * u3 + 3.0 * u2
                h11 = u3 - u2
                px = h00 * s0.position_m.x + h10 * dt * s0.velocity_m_s.x + h01 * s1.position_m.x + h11 * dt * s1.velocity_m_s.x
                py = h00 * s0.position_m.y + h10 * dt * s0.velocity_m_s.y + h01 * s1.position_m.y + h11 * dt * s1.velocity_m_s.y
                pz = h00 * s0.position_m.z + h10 * dt * s0.velocity_m_s.z + h01 * s1.position_m.z + h11 * dt * s1.velocity_m_s.z
            dt_q = t0_dt + _td(seconds=t_q)
            la, lo, al = xyz_to_geodetic_lat_lon_alt(px, py, pz, dt_q, frame_name)
            lats.append(la)
            lons.append(lo)
            alts.append(al)
            la_s, lo_s = format_lat_lon(la, lo)
            hover_txt.append(
                f"{dt_q + ist_delta:%Y-%m-%d %H:%M:%S} IST<br>"
                f"{dt_q:%Y-%m-%d %H:%M:%S} UTC<br>"
                f"{la_s}, {lo_s} | Alt: {al:.1f} km"
            )

    track_lats: list[float | None] = []
    track_lons: list[float | None] = []
    track_txt: list[str] = []
    for k, (la, lo, tx) in enumerate(zip(lats, lons, hover_txt)):
        if k > 0 and abs(lo - lons[k - 1]) > 180.0:
            track_lats.append(None)
            track_lons.append(None)
            track_txt.append("")
        track_lats.append(la)
        track_lons.append(lo)
        track_txt.append(tx)

    fig = go.Figure()
    fig.add_trace(
        go.Scattergeo(
            lat=track_lats,
            lon=track_lons,
            mode="lines",
            name=f"{track_name} ({win_label})",
            text=track_txt,
            line={
                "color": "#38bdf8",
                "width": 1.0 if is_dense_full else 2.6,
            },
            opacity=0.40 if is_dense_full else 0.95,
            hovertemplate="%{text}<extra></extra>" if not is_dense_full else None,
            hoverinfo="skip" if is_dense_full else "text",
        )
    )

    init_lat, init_lon, init_alt = xyz_to_geodetic_lat_lon_alt(
        states[0].position_m.x,
        states[0].position_m.y,
        states[0].position_m.z,
        t0_dt,
        frame_name,
    )
    init_lat_s, init_lon_s = format_lat_lon(init_lat, init_lon)
    fig.add_trace(
        go.Scattergeo(
            lat=[init_lat],
            lon=[init_lon],
            mode="markers+text",
            name="Initial Point (T0)",
            text=["T0"],
            textposition="top center",
            textfont={"color": "#22c55e", "size": 11},
            marker={
                "size": 10,
                "color": "#22c55e",
                "line": {"width": 1.8, "color": "#052e16"},
            },
            hovertemplate=(
                f"<b>INITIAL POINT (T0)</b><br>"
                f"IST: {t0_dt + ist_delta:%Y-%m-%d %H:%M:%S} IST<br>"
                f"UTC: {t0_dt:%Y-%m-%d %H:%M:%S} UTC<br>"
                f"Location: {init_lat_s}, {init_lon_s}<br>"
                f"Alt: {init_alt:.2f} km<extra></extra>"
            ),
        )
    )

    if target_info is not None:
        t_lat = float(target_info["lat_deg"])
        t_lon = float(target_info["lon_deg"])
        t_alt = float(target_info["alt_km"])
        t_hr = float(target_info["elapsed_hr"])
        t_lat_s, t_lon_s = format_lat_lon(t_lat, t_lon)

        if t_alt > 0.0:
            r_eq_km = r_earth_m / 1000.0
            alpha = _math.acos(min(1.0, r_eq_km / (r_eq_km + t_alt)))
            p1 = _math.radians(t_lat)
            l1 = _math.radians(t_lon)
            fp_raw_lat: list[float] = []
            fp_raw_lon: list[float] = []
            for deg_b in range(0, 361, 5):
                brg = _math.radians(deg_b)
                sin_p2 = _math.sin(p1) * _math.cos(alpha) + _math.cos(p1) * _math.sin(alpha) * _math.cos(brg)
                p2 = _math.asin(max(-1.0, min(1.0, sin_p2)))
                l2 = l1 + _math.atan2(
                    _math.sin(brg) * _math.sin(alpha) * _math.cos(p1),
                    _math.cos(alpha) - _math.sin(p1) * _math.sin(p2),
                )
                lo_deg = ((_math.degrees(l2) + 180.0) % 360.0) - 180.0
                fp_raw_lat.append(_math.degrees(p2))
                fp_raw_lon.append(lo_deg)
            fp_lats, fp_lons = split_antimeridian_track(fp_raw_lat, fp_raw_lon)
            fig.add_trace(
                go.Scattergeo(
                    lat=fp_lats,
                    lon=fp_lons,
                    mode="lines",
                    name="Visibility Footprint",
                    line={"color": "rgba(56, 189, 248, 0.72)", "width": 1.3, "dash": "dot"},
                    hoverinfo="skip",
                )
            )

        t_utc_lbl = f"{anchor_dt:%Y-%m-%d %H:%M:%S} UTC"
        t_ist_lbl = f"{anchor_dt + ist_delta:%Y-%m-%d %H:%M:%S} IST"
        fig.add_trace(
            go.Scattergeo(
                lat=[t_lat],
                lon=[t_lon],
                mode="markers+text",
                name=f"Satellite (T+{t_hr:.2f}h)",
                text=[f"{track_name}"],
                textposition="bottom center",
                textfont={"color": "#e0f2fe", "size": 11},
                marker={
                    "size": 13,
                    "symbol": "diamond",
                    "color": "#38bdf8",
                    "line": {"width": 2, "color": "#ffffff"},
                },
                hovertemplate=(
                    f"<b>{track_name} (T+{t_hr:.2f} hr)</b><br>"
                    f"IST: {t_ist_lbl}<br>"
                    f"UTC: {t_utc_lbl}<br>"
                    f"Location: {t_lat_s}, {t_lon_s}<br>"
                    f"Alt: {t_alt:.2f} km<extra></extra>"
                ),
            )
        )

    if station is not None:
        gs_lat = float(station["lat_deg"])
        gs_lon = float(station["lon_deg"])
        gs_name = str(station["name"])
        gs_lat_s, gs_lon_s = format_lat_lon(gs_lat, gs_lon)
        fig.add_trace(
            go.Scattergeo(
                lat=[gs_lat],
                lon=[gs_lon],
                mode="markers+text",
                name=f"Station: {gs_name}",
                text=[gs_name],
                textposition="top right",
                textfont={"color": "#fbbf24", "size": 11},
                marker={
                    "size": 11,
                    "symbol": "triangle-up",
                    "color": "#f59e0b",
                    "line": {"width": 1.5, "color": "#fffbeb"},
                },
                hovertemplate=(
                    f"<b>GROUND STATION: {gs_name}</b><br>"
                    f"Location: {gs_lat_s}, {gs_lon_s}<extra></extra>"
                ),
            )
        )

    proj_key = str(projection_type or "equirectangular").lower()
    if proj_key not in ("equirectangular", "natural earth", "orthographic"):
        proj_key = "equirectangular"

    geo_cfg: dict[str, Any] = {
        "projection_type": proj_key,
        "resolution": 110,
        "showframe": True,
        "framecolor": "#334155",
        "showland": True,
        "landcolor": "#1e2f47",
        "showocean": True,
        "oceancolor": "#071324",
        "showlakes": True,
        "lakecolor": "#071324",
        "showcoastlines": True,
        "coastlinecolor": "#6ea8fe",
        "coastlinewidth": 0.9,
        "showcountries": True,
        "countrycolor": "#334155",
        "countrywidth": 0.6,
        "lataxis": {"showgrid": True, "gridcolor": "rgba(148,163,184,0.18)", "dtick": 30},
        "lonaxis": {"showgrid": True, "gridcolor": "rgba(148,163,184,0.18)", "dtick": 30},
        "bgcolor": "#040a16",
    }
    if proj_key == "orthographic" and target_info is not None:
        geo_cfg["projection_rotation"] = {
            "lat": float(target_info["lat_deg"]),
            "lon": float(target_info["lon_deg"]),
        }
    elif proj_key == "equirectangular":
        geo_cfg["lataxis"]["range"] = [-90, 90]
        geo_cfg["lonaxis"]["range"] = [-180, 180]

    fig.update_geos(**geo_cfg)
    fig.update_layout(
        height=480,
        paper_bgcolor="#040a16",
        plot_bgcolor="#040a16",
        font={"color": "#e2e8f0"},
        margin={"l": 6, "r": 6, "t": 38, "b": 6},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.01,
            "xanchor": "left",
            "x": 0.0,
            "font": {"size": 11, "color": "#cbd5e1"},
            "bgcolor": "rgba(4,10,22,0.0)",
        },
    )
    return fig


# [NASA_V11_ANALYTICS_START]
import urllib.parse
import urllib.request

CELESTRAK_GP_URL = "https://celestrak.org/NORAD/elements/gp.php"
SUN_RADIUS_M = 696340000.0
AU_M = 149597870700.0

CELESTRAK_PRESETS: dict[str, dict[str, str | int]] = {
    "ISS (ZARYA) — NORAD 25544": {
        "name": "ISS (ZARYA)",
        "catnr": 25544,
        "fallback_l1": (
            "1 25544U 98067A   26349.50000000  .00016717  00000-0  10270-3 0  9990"
        ),
        "fallback_l2": (
            "2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.72125391563537"
        ),
    },
    "CARTOSAT-3 (ISRO) — NORAD 44804": {
        "name": "CARTOSAT-3",
        "catnr": 44804,
        "fallback_l1": (
            "1 44804U 19081A   26349.50000000  .00001240  00000-0  58410-4 0  9991"
        ),
        "fallback_l2": (
            "2 44804  97.4812  58.1240 0011205  92.3410 267.9120 15.19241025389120"
        ),
    },
    "CARTOSAT-2F (ISRO) — NORAD 43111": {
        "name": "CARTOSAT-2F",
        "catnr": 43111,
        "fallback_l1": (
            "1 43111U 18004A   26349.50000000  .00000980  00000-0  46210-4 0  9992"
        ),
        "fallback_l2": (
            "2 43111  97.4210  61.4820 0010450  88.1200 272.1150 15.20412018491234"
        ),
    },
    "NOAA-19 — NORAD 33591": {
        "name": "NOAA-19",
        "catnr": 33591,
        "fallback_l1": (
            "1 33591U 09005A   26349.50000000  .00000145  00000-0  10420-3 0  9993"
        ),
        "fallback_l2": (
            "2 33591  99.1820 342.1905 0013890 145.2210 214.9810 14.12501842918231"
        ),
    },
    "NOAA-20 (JPSS-1) — NORAD 43013": {
        "name": "NOAA-20",
        "catnr": 43013,
        "fallback_l1": (
            "1 43013U 17073A   26349.50000000  .00000112  00000-0  79120-4 0  9994"
        ),
        "fallback_l2": (
            "2 43013  98.7410 284.5512 0001240  95.4120 264.7210 14.19561284467129"
        ),
    },
    "STARLINK-1008 — NORAD 44714": {
        "name": "STARLINK-1008",
        "catnr": 44714,
        "fallback_l1": (
            "1 44714U 19074B   26349.50000000  .00002150  00000-0  16120-3 0  9995"
        ),
        "fallback_l2": (
            "2 44714  53.0542 118.4210 0001420  89.1240 271.0120 15.06412894389102"
        ),
    },
    "HUBBLE (HST) — NORAD 20580": {
        "name": "HST",
        "catnr": 20580,
        "fallback_l1": (
            "1 20580U 90037B   26349.50000000  .00001580  00000-0  72140-4 0  9996"
        ),
        "fallback_l2": (
            "2 20580  28.4695 192.3410 0002640 312.4510  47.5890 15.09281421982104"
        ),
    },
}


@dataclass(frozen=True)
class EclipseWindow:
    """Single satellite eclipse interval (Umbra or Penumbra)."""

    window_index: int
    shadow_type: str
    entry_utc: str
    exit_utc: str
    duration_s: float
    detector_engine: str


@dataclass(frozen=True)
class EclipseSummary:
    """Power-budget sunlight vs. eclipse summary over the propagation window."""

    windows: list[EclipseWindow]
    total_window_s: float
    umbra_total_s: float
    penumbra_only_s: float
    sunlight_total_s: float
    sunlight_fraction_pct: float
    detector_engine: str


def fetch_celestrak_tle(
    catnr: int | None = None,
    sat_name: str | None = None,
    timeout_s: float = 6.0,
) -> tuple[str, str, str, str]:
    """Fetch 3LE/TLE from CelesTrak GP API (`FORMAT=TLE`)."""
    if catnr is not None:
        query = urllib.parse.urlencode({"CATNR": int(catnr), "FORMAT": "TLE"})
    elif sat_name:
        query = urllib.parse.urlencode({"NAME": sat_name.strip(), "FORMAT": "TLE"})
    else:
        raise ValueError("Provide either catnr or sat_name for CelesTrak lookup.")

    url = f"{CELESTRAK_GP_URL}?{query}"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "SatelliteOrbitPredictionConsole/1.1"},
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw_text = resp.read().decode("utf-8", errors="replace").strip()

    if not raw_text or "No GP data found" in raw_text:
        raise ValueError(f"CelesTrak returned no GP data for query: {query}")

    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    for idx in range(len(lines) - 1):
        if lines[idx].startswith("1 ") and lines[idx + 1].startswith("2 "):
            name = (
                lines[idx - 1]
                if idx > 0 and not lines[idx - 1].startswith(("1 ", "2 "))
                else f"NORAD-{catnr or sat_name}"
            )
            return name, lines[idx], lines[idx + 1], "Live CelesTrak GP API"

    raise ValueError("Unexpected TLE payload format from CelesTrak.")


def _sun_position_gcrf_m(dt_utc: datetime) -> tuple[float, float, float]:
    """Compute GCRF/J2000 Sun vector (meters) from UTC datetime."""
    jd = dt_utc.timestamp() / 86400.0 + 2440587.5
    d_days = jd - 2451545.0
    mean_lon_rad = math.radians((280.460 + 0.9856474 * d_days) % 360.0)
    mean_anom_rad = math.radians((357.528 + 0.9856003 * d_days) % 360.0)
    ecl_lon_rad = mean_lon_rad + math.radians(
        1.915 * math.sin(mean_anom_rad) + 0.020 * math.sin(2.0 * mean_anom_rad)
    )
    obliq_rad = math.radians(23.439 - 0.0000004 * d_days)
    r_au = (
        1.00014
        - 0.01671 * math.cos(mean_anom_rad)
        - 0.00014 * math.cos(2.0 * mean_anom_rad)
    )
    r_m = r_au * AU_M
    cos_l = math.cos(ecl_lon_rad)
    sin_l = math.sin(ecl_lon_rad)
    return (
        r_m * cos_l,
        r_m * math.cos(obliq_rad) * sin_l,
        r_m * math.sin(obliq_rad) * sin_l,
    )


def _to_inertial_m(
    x_m: float,
    y_m: float,
    z_m: float,
    dt_utc: datetime,
    frame_name: str = "GCRF",
) -> tuple[float, float, float]:
    """Convert ECEF/ITRF back to pseudo-inertial GCRF if needed."""
    frame_up = (frame_name or "GCRF").upper()
    if not any(tok in frame_up for tok in ("ITRF", "ECEF", "FIXED", "WGS")):
        return x_m, y_m, z_m
    theta = gmst_radians(dt_utc)
    c_t = math.cos(theta)
    s_t = math.sin(theta)
    return (x_m * c_t - y_m * s_t, x_m * s_t + y_m * c_t, z_m)


def _conical_shadow_state(
    sat_gcrf_m: tuple[float, float, float],
    sun_gcrf_m: tuple[float, float, float],
) -> tuple[bool, bool]:
    """Return (in_umbra, in_penumbra) using conical Earth-Sun geometry."""
    sx, sy, sz = sun_gcrf_m
    sun_dist = math.sqrt(sx * sx + sy * sy + sz * sz)
    if sun_dist <= 0.0:
        return False, False
    ux, uy, uz = sx / sun_dist, sy / sun_dist, sz / sun_dist
    rx, ry, rz = sat_gcrf_m
    proj = rx * ux + ry * uy + rz * uz
    if proj >= 0.0:
        return False, False

    behind_m = -proj
    px = rx - proj * ux
    py = ry - proj * uy
    pz = rz - proj * uz
    perp_m = math.sqrt(px * px + py * py + pz * pz)

    sin_pen = min(0.999, (SUN_RADIUS_M + WGS84_A_M) / sun_dist)
    tan_pen = math.tan(math.asin(sin_pen))
    r_pen = WGS84_A_M + behind_m * tan_pen
    in_penumbra = perp_m < r_pen

    sin_umb = max(0.0, (SUN_RADIUS_M - WGS84_A_M) / sun_dist)
    tan_umb = math.tan(math.asin(sin_umb))
    r_umb = WGS84_A_M - behind_m * tan_umb
    in_umbra = r_umb > 0.0 and perp_m < r_umb
    return in_umbra, in_penumbra


def _predict_eclipses_orekit(
    states: list[Any],
    epochs_dt: list[datetime],
    frame_name: str,
) -> tuple[list[EclipseWindow], str] | None:
    """Detect Umbra & Penumbra intervals via Orekit EclipseDetector."""
    if len(states) < 2:
        return [], "Orekit EclipseDetector"
    try:
        try:
            from src.propagation import orekit_runtime

            for fn_name in (
                "initialize_orekit",
                "ensure_orekit_initialized",
                "init_orekit",
                "start_orekit",
            ):
                init_fn = getattr(orekit_runtime, fn_name, None)
                if callable(init_fn):
                    init_fn()
                    break
        except (ImportError, AttributeError, RuntimeError) as exc:
            _LOGGER.debug("Orekit runtime init skipped: %s", exc)

        from java.util import ArrayList
        from org.hipparchus.geometry.euclidean.threed import Vector3D as JVec3
        from org.orekit.bodies import CelestialBodyFactory, OneAxisEllipsoid
        from org.orekit.frames import FramesFactory
        from org.orekit.orbits import CartesianOrbit
        from org.orekit.propagation import SpacecraftState
        from org.orekit.propagation.analytical import Ephemeris
        from org.orekit.propagation.events import EclipseDetector, EventsLogger
        from org.orekit.propagation.events.handlers import ContinueOnEvent
        from org.orekit.time import AbsoluteDate, TimeScalesFactory
        from org.orekit.utils import Constants, IERSConventions, PVCoordinates

        utc = TimeScalesFactory.getUTC()
        frame_up = (frame_name or "GCRF").upper()
        if "ITRF" in frame_up or "ECEF" in frame_up:
            in_frame = FramesFactory.getITRF(IERSConventions.IERS_2010, True)
        elif "EME2000" in frame_up:
            in_frame = FramesFactory.getEME2000()
        elif "TEME" in frame_up:
            in_frame = FramesFactory.getTEME()
        else:
            in_frame = FramesFactory.getGCRF()

        gcrf = FramesFactory.getGCRF()
        itrf = FramesFactory.getITRF(IERSConventions.IERS_2010, True)
        earth = OneAxisEllipsoid(
            Constants.WGS84_EARTH_EQUATORIAL_RADIUS,
            Constants.WGS84_EARTH_FLATTENING,
            itrf,
        )
        sun = CelestialBodyFactory.getSun()

        java_states = ArrayList()
        abs_dates: list[Any] = []
        for s, dt_val in zip(states, epochs_dt):
            sec = float(dt_val.second) + float(dt_val.microsecond) / 1e6
            a_date = AbsoluteDate(
                dt_val.year,
                dt_val.month,
                dt_val.day,
                dt_val.hour,
                dt_val.minute,
                sec,
                utc,
            )
            pv_in = PVCoordinates(
                JVec3(
                    float(s.position_m.x),
                    float(s.position_m.y),
                    float(s.position_m.z),
                ),
                JVec3(
                    float(s.velocity_m_s.x),
                    float(s.velocity_m_s.y),
                    float(s.velocity_m_s.z),
                ),
            )
            if not in_frame.equals(gcrf):
                pv_gcrf = in_frame.getTransformTo(gcrf, a_date).transformPVCoordinates(
                    pv_in
                )
            else:
                pv_gcrf = pv_in
            orbit = CartesianOrbit(pv_gcrf, gcrf, a_date, Constants.WGS84_EARTH_MU)
            java_states.add(SpacecraftState(orbit))
            abs_dates.append(a_date)

        eph = Ephemeris(java_states, min(4, len(states)))

        umbra_det = (
            EclipseDetector(sun, Constants.SUN_RADIUS, earth)
            .withUmbra()
            .withMaxCheck(30.0)
            .withThreshold(1e-3)
            .withHandler(ContinueOnEvent())
        )
        penumbra_det = (
            EclipseDetector(sun, Constants.SUN_RADIUS, earth)
            .withPenumbra()
            .withMaxCheck(30.0)
            .withThreshold(1e-3)
            .withHandler(ContinueOnEvent())
        )

        umbra_logger = EventsLogger()
        penumbra_logger = EventsLogger()
        eph.addEventDetector(umbra_logger.monitorDetector(umbra_det))
        eph.addEventDetector(penumbra_logger.monitorDetector(penumbra_det))

        start_date = abs_dates[0]
        end_date = abs_dates[-1]
        init_st = eph.propagate(start_date)

        # g(s) < 0 inside shadow; decreasing = entry, increasing = exit
        umbra_open: Any | None = (
            start_date if float(umbra_det.g(init_st)) < 0.0 else None
        )
        penumbra_open: Any | None = (
            start_date if float(penumbra_det.g(init_st)) < 0.0 else None
        )

        eph.propagate(start_date, end_date)

        def _abs_to_str(a_dt: Any) -> str:
            delta_s = float(a_dt.durationFrom(start_date))
            dt_py = epochs_dt[0] + timedelta(seconds=delta_s)
            return f"{dt_py:%Y-%m-%d %H:%M:%S} UTC"

        raw_intervals: list[tuple[float, str, str, str, float]] = []

        def _collect_intervals(ev_logger: Any, open_dt: Any | None, label: str) -> None:
            logged = ev_logger.getLoggedEvents()
            for i in range(logged.size()):
                ev = logged.get(i)
                ev_dt = ev.getState().getDate()
                if not ev.isIncreasing():
                    open_dt = ev_dt
                elif open_dt is not None:
                    dur_s = max(0.0, float(ev_dt.durationFrom(open_dt)))
                    raw_intervals.append(
                        (
                            float(open_dt.durationFrom(start_date)),
                            label,
                            _abs_to_str(open_dt),
                            _abs_to_str(ev_dt),
                            dur_s,
                        )
                    )
                    open_dt = None
            if open_dt is not None:
                dur_s = max(0.0, float(end_date.durationFrom(open_dt)))
                raw_intervals.append(
                    (
                        float(open_dt.durationFrom(start_date)),
                        label,
                        _abs_to_str(open_dt),
                        _abs_to_str(end_date),
                        dur_s,
                    )
                )

        _collect_intervals(umbra_logger, umbra_open, "Umbra (Total)")
        _collect_intervals(penumbra_logger, penumbra_open, "Penumbra (Partial)")
        raw_intervals.sort(key=lambda item: item[0])

        windows = [
            EclipseWindow(
                window_index=idx + 1,
                shadow_type=item[1],
                entry_utc=item[2],
                exit_utc=item[3],
                duration_s=item[4],
                detector_engine="Orekit EclipseDetector",
            )
            for idx, item in enumerate(raw_intervals)
        ]
        return windows, "Orekit EclipseDetector"
    except Exception as exc:  # noqa: BLE001
        _LOGGER.debug("Orekit EclipseDetector fallback: %s", exc)
        return None


def _predict_eclipses_analytical(
    states: list[Any],
    epochs_dt: list[datetime],
    frame_name: str,
) -> tuple[list[EclipseWindow], str]:
    """Analytical conical Earth-shadow umbra/penumbra detector fallback."""
    if len(states) < 2:
        return [], "Conical Earth-Shadow Analytical"

    def _eval_shadow(dt_val: datetime) -> tuple[bool, bool]:
        info, _ = interpolate_state_at(states, epochs_dt, dt_val, frame_name)
        if info is None:
            return False, False
        sat_gcrf = _to_inertial_m(
            info["x_km"] * 1000.0,
            info["y_km"] * 1000.0,
            info["z_km"] * 1000.0,
            dt_val,
            frame_name,
        )
        sun_gcrf = _sun_position_gcrf_m(dt_val)
        return _conical_shadow_state(sat_gcrf, sun_gcrf)

    t0 = epochs_dt[0]
    t_end = epochs_dt[-1]
    total_s = (t_end - t0).total_seconds()
    step_s = min(30.0, max(5.0, total_s / 3000.0))

    probe_times: list[datetime] = []
    cur = 0.0
    while cur < total_s:
        probe_times.append(t0 + timedelta(seconds=cur))
        cur += step_s
    probe_times.append(t_end)

    flags = [_eval_shadow(dt_v) for dt_v in probe_times]
    raw_intervals: list[tuple[float, str, str, str, float]] = []

    for shadow_idx, label in ((0, "Umbra (Total)"), (1, "Penumbra (Partial)")):
        in_shadow = flags[0][shadow_idx]
        entry_dt: datetime | None = probe_times[0] if in_shadow else None
        for idx in range(1, len(probe_times)):
            cur_flag = flags[idx][shadow_idx]
            if not in_shadow and cur_flag:
                lo_t, hi_t = probe_times[idx - 1], probe_times[idx]
                for _ in range(14):
                    mid_t = lo_t + (hi_t - lo_t) / 2
                    if _eval_shadow(mid_t)[shadow_idx]:
                        hi_t = mid_t
                    else:
                        lo_t = mid_t
                entry_dt = lo_t + (hi_t - lo_t) / 2
                in_shadow = True
            elif in_shadow and not cur_flag and entry_dt is not None:
                lo_t, hi_t = probe_times[idx - 1], probe_times[idx]
                for _ in range(14):
                    mid_t = lo_t + (hi_t - lo_t) / 2
                    if _eval_shadow(mid_t)[shadow_idx]:
                        lo_t = mid_t
                    else:
                        hi_t = mid_t
                exit_dt = lo_t + (hi_t - lo_t) / 2
                dur_s = max(0.0, (exit_dt - entry_dt).total_seconds())
                raw_intervals.append(
                    (
                        (entry_dt - t0).total_seconds(),
                        label,
                        f"{entry_dt:%Y-%m-%d %H:%M:%S} UTC",
                        f"{exit_dt:%Y-%m-%d %H:%M:%S} UTC",
                        dur_s,
                    )
                )
                in_shadow = False
                entry_dt = None
        if in_shadow and entry_dt is not None:
            dur_s = max(0.0, (t_end - entry_dt).total_seconds())
            raw_intervals.append(
                (
                    (entry_dt - t0).total_seconds(),
                    label,
                    f"{entry_dt:%Y-%m-%d %H:%M:%S} UTC",
                    f"{t_end:%Y-%m-%d %H:%M:%S} UTC",
                    dur_s,
                )
            )

    raw_intervals.sort(key=lambda item: item[0])
    windows = [
        EclipseWindow(
            window_index=idx + 1,
            shadow_type=item[1],
            entry_utc=item[2],
            exit_utc=item[3],
            duration_s=item[4],
            detector_engine="Conical Earth-Shadow Analytical",
        )
        for idx, item in enumerate(raw_intervals)
    ]
    return windows, "Conical Earth-Shadow Analytical"


def predict_eclipse_windows(
    states: list[Any],
    epochs_dt: list[datetime],
    frame_name: str = "GCRF",
    prefer_orekit: bool = True,
) -> EclipseSummary:
    """Compute Umbra & Penumbra windows and solar power-budget summary."""
    total_window_s = (
        max(0.0, (epochs_dt[-1] - epochs_dt[0]).total_seconds())
        if len(epochs_dt) >= 2
        else 0.0
    )
    res = None
    if prefer_orekit:
        res = _predict_eclipses_orekit(states, epochs_dt, frame_name)
    if res is None:
        res = _predict_eclipses_analytical(states, epochs_dt, frame_name)

    windows, engine = res
    umbra_total_s = sum(
        w.duration_s for w in windows if w.shadow_type.startswith("Umbra")
    )
    penumbra_total_s = sum(
        w.duration_s for w in windows if w.shadow_type.startswith("Penumbra")
    )
    penumbra_only_s = max(0.0, penumbra_total_s - umbra_total_s)
    total_shadow_s = min(total_window_s, umbra_total_s + penumbra_only_s)
    sunlight_total_s = max(0.0, total_window_s - total_shadow_s)
    sunlight_pct = (
        (sunlight_total_s / total_window_s) * 100.0 if total_window_s > 0.0 else 100.0
    )
    return EclipseSummary(
        windows=windows,
        total_window_s=total_window_s,
        umbra_total_s=umbra_total_s,
        penumbra_only_s=penumbra_only_s,
        sunlight_total_s=sunlight_total_s,
        sunlight_fraction_pct=sunlight_pct,
        detector_engine=engine,
    )


# [NASA_V11_ANALYTICS_END]
