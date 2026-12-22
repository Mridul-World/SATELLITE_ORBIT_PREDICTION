"""Mridul Gupta — NASA-Grade Astrodynamics & Orbit Prediction Mission Console."""

from __future__ import annotations

from src.ui.auto_input_insert import render_auto_insert_button
from src.ui.live_tracker_panel import render_live_tracker_panel
from src.ui.od_and_fidelity_panel import (
    apply_high_accuracy_hook,
    render_one_year_decay_section,
    render_orbit_determination_section,
)

apply_high_accuracy_hook()
import math
import tempfile
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from src.dashboard.globe_viewer import build_mission_globe_html
from src.input_handlers.models import OrbitalElements, SatelliteInput, Vector3D
from src.input_handlers.universal_loader import load_satellite_input_from_file
from src.orbit.elements import cartesian_to_orbital_metrics
from src.orbit.events import compute_eclipse_windows, compute_ground_station_passes
from src.propagation.config import OrekitPropagatorConfig, TLEPropagatorConfig
from src.propagation.numerical_propagator import (
    propagate_orekit_analytical,
    propagate_orekit_dsst,
    propagate_orekit_numerical,
)
from src.propagation.tle_propagator import propagate_tle, propagate_vallado_sgp4
from src.ui.satellite_operator_window import (
    SIDEBAR_OPERATOR_MODES,
    render_sidebar_operator_inputs,
    render_sidebar_operator_solver_selector,
)
from src.utils.exporters import ephemeris_to_dataframe, export_ephemeris_oem
from src.validation.ephemeris_validator import validate_ephemeris

st.set_page_config(
    page_title="Mridul Gupta · NASA-Grade Orbit Prediction Console",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# [NASA_EPOCH_HEADER_START]
_IST_DELTA = timedelta(hours=5, minutes=30)
_IST_TZ = timezone(_IST_DELTA)


def _extract_ephemeris_tracks_from_state() -> list[tuple[str, list[Any], str]]:
    """Discover propagated ephemeris tracks and frame names in session_state."""
    found: list[tuple[str, list[Any], str]] = []
    seen_ids: set[int] = set()

    def _collect(
        obj: Any, fallback_name: str = "SATELLITE", fallback_frame: str = "GCRF"
    ) -> None:
        if obj is None or id(obj) in seen_ids:
            return
        if hasattr(obj, "segments") and isinstance(obj.segments, list):
            seen_ids.add(id(obj))
            for seg in obj.segments:
                states = getattr(seg, "states", None)
                if isinstance(states, list) and states:
                    name = getattr(seg, "satellite_name", None) or fallback_name
                    frame = getattr(seg, "coordinate_frame", None) or fallback_frame
                    found.append((str(name), states, str(frame)))
            return
        if hasattr(obj, "states") and isinstance(obj.states, list) and obj.states:
            first = obj.states[0]
            if hasattr(first, "epoch") and hasattr(first, "position_m"):
                seen_ids.add(id(obj))
                name = getattr(obj, "satellite_name", None) or fallback_name
                frame = getattr(obj, "coordinate_frame", None) or fallback_frame
                found.append((str(name), obj.states, str(frame)))
                return
        if isinstance(obj, dict):
            seen_ids.add(id(obj))
            label = str(
                obj.get("name")
                or obj.get("label")
                or obj.get("satellite_name")
                or fallback_name
            )
            frame = str(
                obj.get("coordinate_frame") or obj.get("frame") or fallback_frame
            )
            for key in ("ephemeris", "series", "result", "segment", "data"):
                if key in obj:
                    _collect(obj[key], label, frame)
            if isinstance(obj.get("states"), list) and obj["states"]:
                first = obj["states"][0]
                if hasattr(first, "epoch") and hasattr(first, "position_m"):
                    found.append((label, obj["states"], frame))
            return
        if isinstance(obj, (list, tuple)):
            seen_ids.add(id(obj))
            for idx, item in enumerate(obj):
                _collect(item, f"{fallback_name}-{idx + 1}", fallback_frame)

    for key, val in st.session_state.items():
        if str(key).startswith("_epoch_hdr"):
            continue
        _collect(val, str(key))

    unique: list[tuple[str, list[Any], str]] = []
    seen_lists: set[int] = set()
    for name, states, frame in found:
        if id(states) not in seen_lists:
            seen_lists.add(id(states))
            unique.append((name, states, frame))
    return unique


def _parse_iso_utc(epoch_str: str) -> datetime:
    raw = str(epoch_str).strip()
    iso = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
    dt_val = datetime.fromisoformat(iso)
    if dt_val.tzinfo is None:
        return dt_val.replace(tzinfo=timezone.utc)
    return dt_val.astimezone(timezone.utc)


def _parse_hms_tuple(time_str: str) -> tuple[int, int, int]:
    parts = [p.strip() for p in str(time_str).strip().split(":")]
    if len(parts) == 2:
        parts.append("0")
    if len(parts) != 3:
        raise ValueError("Use HH:MM:SS")
    hh = int(parts[0])
    mm = int(parts[1])
    ss = int(float(parts[2]))
    if not (0 <= hh <= 23 and 0 <= mm <= 59 and 0 <= ss <= 59):
        raise ValueError("Time out of range")
    return hh, mm, ss


def _xyz_to_geodetic_lat_lon_alt(
    x_m: float,
    y_m: float,
    z_m: float,
    dt_utc: datetime,
    frame_name: str,
) -> tuple[float, float, float]:
    """Convert Cartesian state (GCRF/EME2000/TEME/TOD/MOD/ITRF) to WGS84 geodetic Lat, Lon, Alt."""
    frame_up = (frame_name or "GCRF").upper()
    is_fixed = any(k in frame_up for k in ("ITRF", "ECEF", "FIXED", "WGS"))
    if is_fixed:
        xe, ye, ze = x_m, y_m, z_m
    else:
        jd = dt_utc.timestamp() / 86400.0 + 2440587.5
        d_ut1 = jd - 2451545.0
        t_cent = d_ut1 / 36525.0
        px, py, pz = x_m, y_m, z_m
        # Apply IAU-1976 precession J2000 -> MOD for GCRF/EME2000/ICRF inputs
        if any(k in frame_up for k in ("GCRF", "EME2000", "J2000", "ICRF")):
            arcsec = math.pi / (180.0 * 3600.0)
            zeta = (2306.2181 * t_cent + 0.30188 * t_cent * t_cent + 0.017998 * t_cent**3) * arcsec
            z_ang = (2306.2181 * t_cent + 1.09468 * t_cent * t_cent + 0.018203 * t_cent**3) * arcsec
            theta_p = (2004.3109 * t_cent - 0.42665 * t_cent * t_cent - 0.041833 * t_cent**3) * arcsec
            cz, sz = math.cos(-zeta), math.sin(-zeta)
            x1, y1, z1 = cz * px + sz * py, -sz * px + cz * py, pz
            cth, sth = math.cos(theta_p), math.sin(theta_p)
            x2, y2, z2 = cth * x1 - sth * z1, y1, sth * x1 + cth * z1
            cz2, sz2 = math.cos(-z_ang), math.sin(-z_ang)
            px, py, pz = cz2 * x2 + sz2 * y2, -sz2 * x2 + cz2 * y2, z2

        gmst_deg = (
            280.46061837
            + 360.98564736629 * d_ut1
            + 0.000387933 * t_cent * t_cent
            - (t_cent**3) / 38710000.0
        ) % 360.0
        theta = math.radians(gmst_deg)
        c_t = math.cos(theta)
        s_t = math.sin(theta)
        xe = px * c_t + py * s_t
        ye = -px * s_t + py * c_t
        ze = pz

    a = 6378137.0
    f = 1.0 / 298.257223563
    e2 = f * (2.0 - f)
    p = math.hypot(xe, ye)
    lon_deg = math.degrees(math.atan2(ye, xe))
    if p < 1e-6:
        lat_deg = 90.0 if ze >= 0.0 else -90.0
        alt_km = (abs(ze) - a * (1.0 - f)) / 1000.0
        return lat_deg, lon_deg, alt_km

    lat = math.atan2(ze, p * (1.0 - e2))
    for _ in range(6):
        sin_lat = math.sin(lat)
        n_val = a / math.sqrt(1.0 - e2 * sin_lat * sin_lat)
        lat = math.atan2(ze + e2 * n_val * sin_lat, p)

    sin_lat = math.sin(lat)
    cos_lat = math.cos(lat)
    n_val = a / math.sqrt(1.0 - e2 * sin_lat * sin_lat)
    if abs(cos_lat) > 1e-6:
        alt_m = p / cos_lat - n_val
    else:
        alt_m = abs(ze) / abs(sin_lat) - n_val * (1.0 - e2)
    return math.degrees(lat), lon_deg, alt_m / 1000.0


def _format_lat_lon(lat_deg: float, lon_deg: float) -> tuple[str, str]:
    lat_hemi = "N" if lat_deg >= 0.0 else "S"
    lon_hemi = "E" if lon_deg >= 0.0 else "W"
    return f"{abs(lat_deg):.2f}° {lat_hemi}", f"{abs(lon_deg):.2f}° {lon_hemi}"


def _state_metrics_dict(
    px: float,
    py: float,
    pz: float,
    vx: float,
    vy: float,
    vz: float,
    elapsed_hr: float,
    dt_utc: datetime,
    frame_name: str,
) -> dict[str, Any]:
    r_km = math.sqrt(px * px + py * py + pz * pz) / 1000.0
    speed_km_s = math.sqrt(vx * vx + vy * vy + vz * vz) / 1000.0
    lat_deg, lon_deg, alt_km = _xyz_to_geodetic_lat_lon_alt(
        px, py, pz, dt_utc, frame_name
    )
    lat_str, lon_str = _format_lat_lon(lat_deg, lon_deg)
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


def _interpolate_state_at(
    states: list[Any],
    epochs_dt: list[datetime],
    target_dt: datetime,
    frame_name: str = "GCRF",
) -> tuple[dict[str, Any] | None, str]:
    """Interpolate Cartesian position, velocity, altitude, speed, and Lat/Lon."""
    t_start = epochs_dt[0]
    t_end = epochs_dt[-1]
    if target_dt < t_start:
        delta_hr = (t_start - target_dt).total_seconds() / 3600.0
        msg = (
            f"Target is {delta_hr:.2f} hr BEFORE start "
            f"({t_start + _IST_DELTA:%Y-%m-%d %H:%M:%S} IST / "
            f"{t_start:%Y-%m-%d %H:%M:%S} UTC)."
        )
        return None, msg
    if target_dt > t_end:
        delta_hr = (target_dt - t_end).total_seconds() / 3600.0
        msg = (
            f"Target is {delta_hr:.2f} hr AFTER end "
            f"({t_end + _IST_DELTA:%Y-%m-%d %H:%M:%S} IST / "
            f"{t_end:%Y-%m-%d %H:%M:%S} UTC)."
        )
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
        _state_metrics_dict(px, py, pz, vx, vy, vz, elapsed_hr, target_dt, frame_name),
        mode,
    )


def _inject_epoch_markers_into_globe_html(globe_html: str) -> str:
    """Inject T0 initial & After-Epoch beacons + Lat/Lon payload into globe HTML."""
    import json as _json

    payload = st.session_state.get("_epoch_hdr_globe_payload")
    if not payload or "/*__NASA_EPOCH_MARKERS_JSON__*/null" not in globe_html:
        return globe_html
    return globe_html.replace(
        "/*__NASA_EPOCH_MARKERS_JSON__*/null",
        _json.dumps(payload),
        1,
    )


def _render_interactive_epoch_header() -> None:
    """Render Initial Point (T0) -> After-Epoch Position & Lat/Lon bar (IST <-> UTC auto)."""
    tracks = _extract_ephemeris_tracks_from_state()
    default_utc = datetime.now(timezone.utc).replace(microsecond=0)
    epochs_dt: list[datetime] = []
    active_states: list[Any] = []
    selected_label = "Standby"
    selected_frame = "GCRF"

    st.session_state.setdefault("_epoch_hdr_tz", "IST (UTC+05:30)")
    st.session_state.setdefault("_epoch_hdr_tz_prev", st.session_state["_epoch_hdr_tz"])

    def _is_ist_mode(tz_label: str | None = None) -> bool:
        val = (
            tz_label
            if tz_label is not None
            else str(st.session_state.get("_epoch_hdr_tz", "IST (UTC+05:30)"))
        )
        return "IST" in val

    def _utc_to_ui_dt(dt_utc_val: datetime, tz_label: str | None = None) -> datetime:
        return (
            dt_utc_val.astimezone(_IST_TZ)
            if _is_ist_mode(tz_label)
            else dt_utc_val.astimezone(timezone.utc)
        )

    def _ui_date_time_to_utc(
        d_val: Any, t_str: str, tz_label: str | None = None
    ) -> datetime:
        hh, mm, ss = _parse_hms_tuple(t_str)
        tz_obj = _IST_TZ if _is_ist_mode(tz_label) else timezone.utc
        return datetime(
            d_val.year, d_val.month, d_val.day, hh, mm, ss, tzinfo=tz_obj
        ).astimezone(timezone.utc)

    def _sync_ui_and_utc_from_utc_dt(dt_utc_val: datetime) -> None:
        dt_u = dt_utc_val.astimezone(timezone.utc)
        ui_dt = _utc_to_ui_dt(dt_u)
        # Keep _epoch_hdr_date / _epoch_hdr_time strictly UTC for Ground-Track & Mission V2
        st.session_state["_epoch_hdr_date"] = dt_u.date()
        st.session_state["_epoch_hdr_time"] = dt_u.strftime("%H:%M:%S")
        # Displayed widget keys reflect selected zone (IST or UTC)
        st.session_state["_epoch_hdr_ui_date"] = ui_dt.date()
        st.session_state["_epoch_hdr_ui_time"] = ui_dt.strftime("%H:%M:%S")

    def _on_epoch_tz_change() -> None:
        old_tz = str(st.session_state.get("_epoch_hdr_tz_prev", "IST (UTC+05:30)"))
        new_tz = str(st.session_state.get("_epoch_hdr_tz", "IST (UTC+05:30)"))
        if new_tz == old_tz:
            return
        try:
            d_cur = st.session_state.get("_epoch_hdr_ui_date")
            t_cur = st.session_state.get("_epoch_hdr_ui_time", "00:00:00")
            utc_dt = _ui_date_time_to_utc(d_cur, t_cur, tz_label=old_tz)
            st.session_state["_epoch_hdr_date"] = utc_dt.date()
            st.session_state["_epoch_hdr_time"] = utc_dt.strftime("%H:%M:%S")
            ui_new = _utc_to_ui_dt(utc_dt, tz_label=new_tz)
            st.session_state["_epoch_hdr_ui_date"] = ui_new.date()
            st.session_state["_epoch_hdr_ui_time"] = ui_new.strftime("%H:%M:%S")
        except Exception:  # noqa: BLE001
            pass
        st.session_state["_epoch_hdr_tz_prev"] = new_tz

    with st.container(border=True):
        c_title, c_tz, c_date, c_time, c_track = st.columns([1.25, 0.9, 1.0, 1.0, 1.25])
        with c_title:
            st.markdown(
                "**INITIAL POINT -> AFTER-EPOCH CHECK**<br>"
                "<span style='font-size:0.78rem;color:#94a3b8;'>"
                "Enter IST or UTC — auto-converts to UTC for Orekit</span>",
                unsafe_allow_html=True,
            )

        with c_tz:
            active_tz = st.selectbox(
                "Input Clock",
                ["IST (UTC+05:30)", "UTC"],
                key="_epoch_hdr_tz",
                on_change=_on_epoch_tz_change,
                help="Enter your local IST time — automatically converted to UTC for lookup, 2D ground track, and 3D beacons.",
            )
        is_ist = _is_ist_mode(active_tz)

        if tracks:
            track_names = [f"{i + 1}. {name}" for i, (name, _, _) in enumerate(tracks)]
            with c_track:
                chosen = st.selectbox(
                    "Active Satellite Track",
                    track_names,
                    index=len(track_names) - 1,
                    key="_epoch_hdr_track",
                )
            t_idx = track_names.index(chosen)
            selected_label, active_states, selected_frame = tracks[t_idx]
            epochs_dt = [_parse_iso_utc(s.epoch) for s in active_states]
            default_utc = epochs_dt[0]
            span_key = (
                f"{selected_label}|{epochs_dt[0].isoformat()}"
                f"|{epochs_dt[-1].isoformat()}"
            )
            if st.session_state.get("_epoch_hdr_span_sig") != span_key:
                st.session_state["_epoch_hdr_span_sig"] = span_key
                _sync_ui_and_utc_from_utc_dt(epochs_dt[0])
                st.session_state["_epoch_hdr_pct"] = 0.0
        else:
            st.session_state["_epoch_hdr_globe_payload"] = None
            with c_track:
                st.caption("Launch a trajectory to inspect T0 & After-Epoch.")

        if (
            "_epoch_hdr_ui_date" not in st.session_state
            or "_epoch_hdr_ui_time" not in st.session_state
        ):
            _sync_ui_and_utc_from_utc_dt(default_utc)
        st.session_state.setdefault("_epoch_hdr_pct", 0.0)

        def _on_ui_datetime_change() -> None:
            if not active_states:
                return
            try:
                t_u = _ui_date_time_to_utc(
                    st.session_state["_epoch_hdr_ui_date"],
                    st.session_state["_epoch_hdr_ui_time"],
                )
                st.session_state["_epoch_hdr_date"] = t_u.date()
                st.session_state["_epoch_hdr_time"] = t_u.strftime("%H:%M:%S")
                t0_cb, t_end_cb = epochs_dt[0], epochs_dt[-1]
                span_cb = max(1.0, (t_end_cb - t0_cb).total_seconds())
                pct_cb = ((t_u - t0_cb).total_seconds() / span_cb) * 100.0
                st.session_state["_epoch_hdr_pct"] = round(
                    min(max(pct_cb, 0.0), 100.0), 2
                )
            except Exception:  # noqa: BLE001
                pass

        with c_date:
            check_date = st.date_input(
                "After-Epoch Date (IST)" if is_ist else "After-Epoch Date (UTC)",
                key="_epoch_hdr_ui_date",
                on_change=_on_ui_datetime_change,
            )
        with c_time:
            check_time_str = st.text_input(
                "After-Epoch Time (HH:MM:SS IST)"
                if is_ist
                else "After-Epoch Time (HH:MM:SS UTC)",
                key="_epoch_hdr_ui_time",
                on_change=_on_ui_datetime_change,
            )

        try:
            target_dt = _ui_date_time_to_utc(check_date, check_time_str)
            st.session_state["_epoch_hdr_date"] = target_dt.date()
            st.session_state["_epoch_hdr_time"] = target_dt.strftime("%H:%M:%S")
            target_ist = target_dt.astimezone(_IST_TZ)
        except ValueError:
            tz_name = "IST" if is_ist else "UTC"
            st.warning(f"Enter 24-hour {tz_name} time as `HH:MM:SS` (e.g., `13:10:00`).")
            return

        if not active_states:
            if is_ist:
                st.caption(
                    f"Auto-converted: **`{target_ist:%Y-%m-%d %H:%M:%S} IST`** "
                    f"→ **`{target_dt:%Y-%m-%d %H:%M:%S} UTC`**"
                )
            else:
                st.caption(
                    f"In IST: **`{target_ist:%Y-%m-%d %H:%M:%S} IST`** "
                    f"(from **`{target_dt:%Y-%m-%d %H:%M:%S} UTC`**)"
                )
            return

        t0_dt = epochs_dt[0]
        t_end_dt = epochs_dt[-1]
        t0_ist = t0_dt.astimezone(_IST_TZ)
        t_end_ist = t_end_dt.astimezone(_IST_TZ)
        total_span_s = max(1.0, (t_end_dt - t0_dt).total_seconds())
        s_init = active_states[0]
        init_info = _state_metrics_dict(
            s_init.position_m.x,
            s_init.position_m.y,
            s_init.position_m.z,
            s_init.velocity_m_s.x,
            s_init.velocity_m_s.y,
            s_init.velocity_m_s.z,
            0.0,
            t0_dt,
            selected_frame,
        )

        def _set_target_dt(dt_pick: datetime) -> None:
            clamped = min(max(dt_pick, t0_dt), t_end_dt)
            pct_val = ((clamped - t0_dt).total_seconds() / total_span_s) * 100.0
            _sync_ui_and_utc_from_utc_dt(clamped)
            st.session_state["_epoch_hdr_pct"] = round(pct_val, 2)

        def _on_slider_change() -> None:
            pct = float(st.session_state.get("_epoch_hdr_pct", 0.0))
            picked = t0_dt + timedelta(seconds=(pct / 100.0) * total_span_s)
            _sync_ui_and_utc_from_utc_dt(picked)

        q1, q2, q3, q4, q5, q6, q_slider = st.columns(
            [0.48, 0.50, 0.50, 0.58, 0.50, 0.50, 2.34]
        )
        q1.button("T0", width="stretch", key="_epoch_btn_t0", on_click=_set_target_dt, args=(t0_dt,))
        q2.button("+1h", width="stretch", key="_epoch_btn_1h", on_click=_set_target_dt, args=(t0_dt + timedelta(hours=1),))
        q3.button("+6h", width="stretch", key="_epoch_btn_6h", on_click=_set_target_dt, args=(t0_dt + timedelta(hours=6),))
        q4.button("+24h", width="stretch", key="_epoch_btn_24h", on_click=_set_target_dt, args=(t0_dt + timedelta(hours=24),))
        q5.button("Now", width="stretch", key="_epoch_btn_now", on_click=_set_target_dt, args=(datetime.now(timezone.utc).replace(microsecond=0),))
        q6.button("End", width="stretch", key="_epoch_btn_end", on_click=_set_target_dt, args=(t_end_dt,))
        with q_slider:
            st.slider(
                "Timeline Scrub (%)",
                min_value=0.0,
                max_value=100.0,
                step=0.1,
                key="_epoch_hdr_pct",
                on_change=_on_slider_change,
                label_visibility="collapsed",
            )

        state_info, status_msg = _interpolate_state_at(
            active_states, epochs_dt, target_dt, selected_frame
        )
        if state_info is None:
            st.warning(status_msg)
            return

        dx_km = state_info["x_km"] - init_info["x_km"]
        dy_km = state_info["y_km"] - init_info["y_km"]
        dz_km = state_info["z_km"] - init_info["z_km"]
        disp_km = math.sqrt(dx_km * dx_km + dy_km * dy_km + dz_km * dz_km)
        d_alt_km = state_info["alt_km"] - init_info["alt_km"]
        d_spd_km_s = state_info["speed_km_s"] - init_info["speed_km_s"]

        st.session_state["_epoch_hdr_globe_payload"] = {
            "init": {
                "xyz_km": [init_info["x_km"], init_info["y_km"], init_info["z_km"]],
                "lat": round(init_info["lat_deg"], 4),
                "lon": round(init_info["lon_deg"], 4),
                "lat_str": init_info["lat_str"],
                "lon_str": init_info["lon_str"],
                "alt_km": f"{init_info['alt_km']:.1f}",
                "epoch": f"{t0_ist:%Y-%m-%d %H:%M:%S} IST ({t0_dt:%H:%M:%S} UTC)",
            },
            "target": {
                "xyz_km": [
                    state_info["x_km"],
                    state_info["y_km"],
                    state_info["z_km"],
                ],
                "lat": round(state_info["lat_deg"], 4),
                "lon": round(state_info["lon_deg"], 4),
                "lat_str": state_info["lat_str"],
                "lon_str": state_info["lon_str"],
                "alt_km": f"{state_info['alt_km']:.1f}",
                "elapsed_hr": f"{state_info['elapsed_hr']:.2f}",
                "epoch": f"{target_ist:%Y-%m-%d %H:%M:%S} IST ({target_dt:%H:%M:%S} UTC)",
            },
        }

        col_init, col_after = st.columns(2)
        with col_init:
            st.markdown(
                f"<div style='font-size:0.8rem;font-weight:700;color:#22c55e;"
                f"margin-bottom:4px;'>● INITIAL POINT (T0) — "
                f"{t0_ist:%Y-%m-%d %H:%M:%S} IST &nbsp;|&nbsp; "
                f"{t0_dt:%Y-%m-%d %H:%M:%S} UTC</div>",
                unsafe_allow_html=True,
            )
            i1, i2, i3 = st.columns([1.2, 0.85, 0.95])
            i1.metric(
                "Init Lat / Lon",
                f"{init_info['lat_str']}, {init_info['lon_str']}",
            )
            i2.metric("Init Alt", f"{init_info['alt_km']:,.2f} km")
            i3.metric("Init Speed", f"{init_info['speed_km_s']:.4f} km/s")

        with col_after:
            st.markdown(
                f"<div style='font-size:0.8rem;font-weight:700;color:#38bdf8;"
                f"margin-bottom:4px;'>● AFTER-EPOCH POSITION "
                f"(T+{state_info['elapsed_hr']:.2f} hr) — "
                f"{target_ist:%Y-%m-%d %H:%M:%S} IST &nbsp;|&nbsp; "
                f"{target_dt:%Y-%m-%d %H:%M:%S} UTC</div>",
                unsafe_allow_html=True,
            )
            a1, a2, a3 = st.columns([1.25, 0.9, 0.95])
            a1.metric(
                "Target Lat / Lon",
                f"{state_info['lat_str']}, {state_info['lon_str']}",
                delta=f"|dr| {disp_km:,.1f} km",
                delta_color="off",
            )
            a2.metric(
                "Target Alt",
                f"{state_info['alt_km']:,.2f} km",
                delta=f"{d_alt_km:+.2f} km",
            )
            a3.metric(
                "Target Speed",
                f"{state_info['speed_km_s']:.4f} km/s",
                delta=f"{d_spd_km_s:+.4f}",
            )

        st.caption(
            f"{selected_label} [{selected_frame}] ({status_msg}) | "
            f"Converted: `{target_ist:%Y-%m-%d %H:%M:%S} IST` ↔ `{target_dt:%Y-%m-%d %H:%M:%S} UTC` | "
            f"Window: {t0_ist:%Y-%m-%d %H:%M} -> {t_end_ist:%Y-%m-%d %H:%M} IST "
            f"({t0_dt:%Y-%m-%d %H:%M} -> {t_end_dt:%Y-%m-%d %H:%M} UTC)"
        )


# [NASA_EPOCH_HEADER_END]


# [NASA_CELESTRAK_UI_START]
def _render_celestrak_tle_sidebar_widget() -> None:
    """Render Live CelesTrak TLE Catalog Fetcher in the sidebar."""
    from pathlib import Path as _Path

    from src.dashboard.mission_analytics import (
        CELESTRAK_PRESETS,
        fetch_celestrak_tle,
    )

    with st.expander("Live CelesTrak TLE Fetch", expanded=False):
        preset_keys = list(CELESTRAK_PRESETS.keys())
        chosen_preset = st.selectbox(
            "Satellite Catalog Preset",
            preset_keys,
            index=0,
            key="_ct_preset_select",
        )
        custom_catnr = st.text_input(
            "Or NORAD Catalog # (optional)",
            value="",
            placeholder="e.g. 25544 or 44804",
            key="_ct_custom_catnr",
        )
        if st.button(
            "Fetch Live TLE from CelesTrak",
            width="stretch",
            key="_ct_fetch_btn",
        ):
            meta = CELESTRAK_PRESETS[chosen_preset]
            catnr_val = int(meta["catnr"])
            if custom_catnr.strip().isdigit():
                catnr_val = int(custom_catnr.strip())
            try:
                sat_n, l1, l2, src_msg = fetch_celestrak_tle(catnr=catnr_val)
            except Exception as exc:  # noqa: BLE001
                sat_n = str(meta["name"])
                l1 = str(meta["fallback_l1"])
                l2 = str(meta["fallback_l2"])
                src_msg = f"Bundled TLE fallback ({type(exc).__name__})"

            tle_3le = f"{sat_n}\n{l1}\n{l2}"
            st.session_state["_ct_last_tle"] = {
                "name": sat_n,
                "line1": l1,
                "line2": l2,
                "tle_3le": tle_3le,
                "status": src_msg,
            }
            try:
                tle_out = _Path("data/tle/live_celestrak.tle")
                tle_out.parent.mkdir(parents=True, exist_ok=True)
                tle_out.write_text(tle_3le + "\n", encoding="utf-8")
            except OSError:
                pass

        fetched = st.session_state.get("_ct_last_tle")
        if isinstance(fetched, dict):
            st.caption(f"Loaded **{fetched['name']}** ({fetched['status']})")
            st.code(fetched["tle_3le"], language="text")

    with st.expander(
        "Live Orekit Input Fetch (NASA OEM / CelesTrak OMM / Weather)",
        expanded=False,
    ):
        fetch_mode = st.selectbox(
            "Non-TLE Live Source",
            [
                "NASA ISS OEM (EME2000 State Vector)",
                "CelesTrak OMM (JSON by NORAD ID)",
                "CelesTrak OMM (XML by NORAD ID)",
                "Space Weather (SW-Last5Years.txt) & EOP",
            ],
            key="orekit_live_fetch_mode",
        )

        if fetch_mode == "NASA ISS OEM (EME2000 State Vector)":
            if st.button("Fetch Live NASA ISS OEM", key="btn_fetch_nasa_oem"):
                import urllib.request

                oem_url = (
                    "https://nasa-public-data.s3.amazonaws.com/"
                    "iss-coords/current/ISS_OEM/ISS.OEM_J2K_EPH.txt"
                )
                try:
                    req = urllib.request.Request(
                        oem_url, headers={"User-Agent": "OrbitConsole/1.0"}
                    )
                    with urllib.request.urlopen(req, timeout=15) as resp:
                        raw_oem = resp.read().decode("utf-8")
                    first_vec = None
                    meta = {}
                    for line in raw_oem.splitlines():
                        s = line.strip()
                        if s.startswith("COMMENT ") and "=" in s:
                            for tok in s.replace("COMMENT ", "").split():
                                if "=" in tok:
                                    k, v = tok.split("=", 1)
                                    meta[k] = v
                        elif (
                            first_vec is None
                            and len(s) > 20
                            and s[:4].isdigit()
                            and "T" in s[:15]
                        ):
                            first_vec = s.split()
                    if not first_vec or len(first_vec) < 7:
                        st.error("Fetched file had no valid OEM state vector row.")
                    else:
                        ep = first_vec[0]
                        epoch_utc = ep if ep.endswith("Z") else ep + "Z"
                        st.session_state["live_orekit_oem_raw"] = raw_oem
                        st.session_state["live_orekit_state"] = {
                            "name": "ISS",
                            "epoch": epoch_utc,
                            "frame": "GCRF",
                            "x_m": float(first_vec[1]) * 1000.0,
                            "y_m": float(first_vec[2]) * 1000.0,
                            "z_m": float(first_vec[3]) * 1000.0,
                            "vx_ms": float(first_vec[4]) * 1000.0,
                            "vy_ms": float(first_vec[5]) * 1000.0,
                            "vz_ms": float(first_vec[6]) * 1000.0,
                            "mass_kg": float(meta.get("MASS", 477610.0)),
                            "drag_area_m2": float(meta.get("DRAG_AREA", 1209.70)),
                            "drag_cd": float(meta.get("DRAG_COEFF", 1.65)),
                        }
                        st.success(f"Loaded ISS OEM epoch {epoch_utc}")
                        st.json(st.session_state["live_orekit_state"])
                except (OSError, ValueError, UnicodeDecodeError) as exc:
                    st.error(f"NASA OEM fetch failed: {exc}")

        elif fetch_mode.startswith("CelesTrak OMM"):
            catnr = st.text_input(
                "NORAD Catalog Number (1-9 digits)",
                value="25544",
                key="omm_live_catnr",
            )
            fmt = "JSON" if "JSON" in fetch_mode else "XML"
            if st.button(f"Fetch Live OMM ({fmt})", key="btn_fetch_live_omm"):
                import urllib.request

                cid = catnr.strip()
                omm_url = (
                    "https://celestrak.org/NORAD/elements/gp.php"
                    f"?CATNR={cid}&FORMAT={fmt}"
                )
                try:
                    req = urllib.request.Request(
                        omm_url, headers={"User-Agent": "OrbitConsole/1.0"}
                    )
                    with urllib.request.urlopen(req, timeout=15) as resp:
                        payload = resp.read().decode("utf-8").strip()
                    if not payload or payload == "No GP data found":
                        st.warning(f"No GP/OMM data found for CATNR={cid}.")
                    else:
                        st.session_state["live_orekit_omm_raw"] = payload
                        st.success(f"Fetched OMM ({fmt}) for CATNR {cid}")
                        lang = "json" if fmt == "JSON" else "xml"
                        st.code(payload[:1200], language=lang)
                except (OSError, UnicodeDecodeError) as exc:
                    st.error(f"CelesTrak OMM fetch failed: {exc}")

        else:
            if st.button(
                "Download SW-Last5Years.txt & EOP-All.txt",
                key="btn_fetch_sw_eop",
            ):
                import pathlib
                import urllib.request

                data_dir = pathlib.Path("data/space_weather")
                data_dir.mkdir(parents=True, exist_ok=True)
                targets = {
                    "SW-Last5Years.txt": (
                        "https://celestrak.org/SpaceData/SW-Last5Years.txt"
                    ),
                    "EOP-All.txt": "https://celestrak.org/SpaceData/EOP-All.txt",
                }
                try:
                    for fname, url in targets.items():
                        req = urllib.request.Request(
                            url, headers={"User-Agent": "OrbitConsole/1.0"}
                        )
                        with urllib.request.urlopen(req, timeout=20) as resp:
                            (data_dir / fname).write_bytes(resp.read())
                    st.success(f"Updated SW-Last5Years.txt & EOP-All.txt in {data_dir}")
                except OSError as exc:
                    st.error(f"Space weather / EOP download failed: {exc}")
    render_auto_insert_button(
        {
            "drag_area_m2": {"key": "auto_drag_area_m2_widget", "options": []},
            "drag_cd": {"key": "auto_drag_cd_widget", "options": []},
            "enable_drag": {"key": "auto_enable_drag_widget", "options": []},
            "enable_moon_gravity": {
                "key": "auto_enable_moon_gravity_widget",
                "options": [],
            },
            "enable_relativity": {
                "key": "auto_enable_relativity_widget",
                "options": [],
            },
            "enable_solid_tides": {
                "key": "auto_enable_solid_tides_widget",
                "options": [],
            },
            "enable_srp": {"key": "auto_enable_srp_widget", "options": []},
            "enable_sun_gravity": {
                "key": "auto_enable_sun_gravity_widget",
                "options": [],
            },
            "engine": {
                "key": "auto_engine_widget",
                "labels": {},
                "options": [
                    "Orekit Numerical (Full Force Models)",
                    "Orekit DSST (Semi-Analytical Mean/Osculating)",
                    "Orekit Eckstein-Hechler (Analytical J2-J6)",
                    "Orekit Brouwer-Lyddane (Analytical J2-J5 + M2 Drag)",
                    "Orekit Keplerian (Analytical Two-Body)",
                    "Orekit SGP4/SDP4 (Analytical TLE)",
                    "Vallado C++ SGP4 (Reference TLE Benchmark)",
                    "Satellite Operator (Multi-Format Window)",
                ],
            },
            "mass_kg": {"key": "auto_mass_kg_widget", "options": []},
            "oem_text": {"key": "sb_op_oem_raw", "options": []},
            "omm_text": {"key": "sb_op_omm_raw", "options": []},
            "output_frame": {
                "key": "auto_output_frame_widget",
                "options": ["GCRF", "EME2000", "ITRF", "TEME", "TOD", "MOD"],
            },
            "preset": {
                "key": "_ct_preset_select",
                "options": [
                    "ISS (ZARYA) \u2014 NORAD 25544",
                    "CARTOSAT-3 (ISRO) \u2014 NORAD 44804",
                    "CARTOSAT-2F (ISRO) \u2014 NORAD 43111",
                    "NOAA-19 \u2014 NORAD 33591",
                    "NOAA-20 (JPSS-1) \u2014 NORAD 43013",
                    "STARLINK-1008 \u2014 NORAD 44714",
                    "HUBBLE (HST) \u2014 NORAD 20580",
                ],
            },
            "space_weather_source": {
                "key": "auto_space_weather_source_widget",
                "options": [
                    "CUSTOM_FLUX",
                    "CSSI_DATA",
                    "MSAFE_AVERAGE",
                    "MSAFE_STRONG",
                    "MSAFE_WEAK",
                    "SW_LAST5YEARS",
                ],
            },
            "srp_area_m2": {"key": "auto_srp_area_m2_widget", "options": []},
            "tle_text": {"key": "auto_tle_text_widget", "options": []},
        },
        {
            "non_tle": [
                "live_orekit_oem_raw",
                "live_orekit_state",
                "live_orekit_omm_raw",
            ],
            "tle": ["_ct_last_tle"],
        },
        via_sidebar_attr=False,
    )


# [NASA_CELESTRAK_UI_END]


# [NASA_TS_SELECTOR_START]
_TS_MODE_OPTIONS = ["IST (UTC+05:30)", "UTC", "Both (IST + UTC)"]


def _utc_cell_to_ist(val: Any) -> str:
    import re as _re

    raw = str(val).strip()
    if not raw or raw.upper() in ("NAN", "NONE", "NAT"):
        return raw
    if raw.upper().endswith(" IST"):
        return raw
    if raw.upper().endswith(" UTC"):
        s = raw[:-4].strip()
    elif raw.upper().endswith("Z"):
        s = raw[:-1].strip() + "+00:00"
    else:
        s = raw
    if " " in s and "T" not in s:
        s = s.replace(" ", "T", 1)
    m_frac = _re.fullmatch(r"(.+?)\.(\d+)([+-]\d{2}:?\d{2})?", s)
    if m_frac:
        base_p, frac_p, tz_p = m_frac.group(1), m_frac.group(2), m_frac.group(3) or ""
        s = f"{base_p}.{frac_p[:6].ljust(6, '0')}{tz_p}"
    try:
        dt_u = datetime.fromisoformat(s)
        dt_u = dt_u.replace(tzinfo=timezone.utc) if dt_u.tzinfo is None else dt_u.astimezone(timezone.utc)
        dt_i = dt_u + timedelta(hours=5, minutes=30)
        if dt_i.microsecond:
            frac_s = f"{dt_i.microsecond:06d}".rstrip("0")
            if len(frac_s) > 3:
                ms_val = round(dt_i.microsecond / 1000.0)
                if ms_val >= 1000:
                    dt_i = dt_i.replace(microsecond=0) + timedelta(seconds=1)
                    return dt_i.strftime("%Y-%m-%d %H:%M:%S IST")
                frac_s = f"{ms_val:03d}".rstrip("0")
            if frac_s:
                return f"{dt_i:%Y-%m-%d %H:%M:%S}.{frac_s} IST"
        return dt_i.strftime("%Y-%m-%d %H:%M:%S IST")
    except Exception:  # noqa: BLE001
        return raw


def _ist_col_name(col: str) -> str:
    if "(UTC)" in col:
        return col.replace("(UTC)", "(IST)")
    if col.lower() == "epoch":
        return "epoch_ist"
    if col.lower().endswith("_utc"):
        return col[:-4] + "_ist"
    return f"{col} (IST)"


def _ts_file_suffix(ts_mode: str) -> str:
    if ts_mode == "UTC":
        return "utc"
    if ts_mode.startswith("Both"):
        return "ist_utc"
    return "ist"


def _apply_table_ts_mode(df_in: pd.DataFrame, ts_mode: str) -> pd.DataFrame:
    """Return a copy of df_in showing IST-only, UTC-only, or Both timestamp columns."""
    if df_in is None or df_in.empty:
        return df_in
    out = df_in.copy()
    want_ist = ts_mode.startswith("IST") or ts_mode.startswith("Both")
    want_utc = ts_mode == "UTC" or ts_mode.startswith("Both")

    cols = list(out.columns)
    utc_cols = [
        c for c in cols
        if "(UTC)" in c or c.lower() == "epoch" or c.lower().endswith("_utc")
    ]
    if not utc_cols:
        return out

    for c in reversed(utc_cols):
        ist_c = _ist_col_name(c)
        has_ist = ist_c in out.columns
        if want_ist and not want_utc:
            ist_series = out[ist_c] if has_ist else out[c].map(_utc_cell_to_ist)
            idx_c = list(out.columns).index(c)
            out = out.drop(columns=[c])
            if not has_ist:
                out.insert(idx_c, ist_c, ist_series)
        elif want_utc and not want_ist:
            if has_ist:
                out = out.drop(columns=[ist_c])
        else:
            if not has_ist:
                idx_c = list(out.columns).index(c) + 1
                out.insert(idx_c, ist_c, out[c].map(_utc_cell_to_ist))
    return out


def _sync_global_ts_to_tab3() -> None:
    if "_global_ts_mode" in st.session_state:
        st.session_state["gt_ts_format"] = st.session_state["_global_ts_mode"]
# [NASA_TS_SELECTOR_END]

# [NASA_MISSION_ANALYTICS_START]
def _render_ground_track_and_pass_predictor() -> None:
    """Render 2D Ground-Track Map, Station Pass Table + CSV, & Eclipse Windows."""
    import re

    import pandas as pd

    from src.dashboard.mission_analytics import (
        PRESET_GROUND_STATIONS,
        build_ground_track_figure,
        interpolate_state_at,
        parse_iso_utc,
        predict_eclipse_windows,
        predict_ground_station_passes,
    )

    tracks = _extract_ephemeris_tracks_from_state()
    if not tracks:
        return

    chosen = st.session_state.get("_epoch_hdr_track")
    track_names = [f"{i + 1}. {name}" for i, (name, _, _) in enumerate(tracks)]
    t_idx = track_names.index(chosen) if chosen in track_names else len(tracks) - 1
    selected_label, active_states, selected_frame = tracks[t_idx]
    epochs_dt = [parse_iso_utc(s.epoch) for s in active_states]

    target_info = None
    chk_date = st.session_state.get("_epoch_hdr_date")
    chk_time = st.session_state.get("_epoch_hdr_time")
    if chk_date is not None and isinstance(chk_time, str):
        try:
            parts = [int(p) for p in chk_time.strip().split(":")]
            if len(parts) == 2:
                parts.append(0)
            if len(parts) == 3:
                tgt_dt = datetime(
                    chk_date.year,
                    chk_date.month,
                    chk_date.day,
                    parts[0],
                    parts[1],
                    parts[2],
                    tzinfo=timezone.utc,
                )
                target_info, _ = interpolate_state_at(
                    active_states, epochs_dt, tgt_dt, selected_frame
                )
        except ValueError:
            target_info = None

    st.markdown("---")
    st.markdown("### 2D World Ground-Track & Ground-Station Visibility")

    with st.container(border=True):
        s_col1, s_col2, s_col3, s_col4, s_col5 = st.columns([1.6, 0.9, 0.9, 0.85, 0.95])
        preset_key = s_col1.selectbox(
            "Ground Station Preset",
            list(PRESET_GROUND_STATIONS.keys()),
            index=0,
            key="_gs_preset_select",
        )
        preset = PRESET_GROUND_STATIONS[preset_key]
        if st.session_state.get("_gs_last_preset") != preset_key:
            st.session_state["_gs_last_preset"] = preset_key
            st.session_state["_gs_lat"] = float(preset["lat_deg"])
            st.session_state["_gs_lon"] = float(preset["lon_deg"])
            st.session_state["_gs_alt"] = float(preset["alt_m"])

        gs_lat = s_col2.number_input(
            "Lat (deg)",
            min_value=-90.0,
            max_value=90.0,
            step=0.05,
            format="%.4f",
            key="_gs_lat",
        )
        gs_lon = s_col3.number_input(
            "Lon (deg)",
            min_value=-180.0,
            max_value=180.0,
            step=0.05,
            format="%.4f",
            key="_gs_lon",
        )
        gs_alt = s_col4.number_input(
            "Alt (m)",
            min_value=-500.0,
            max_value=10000.0,
            step=10.0,
            key="_gs_alt",
        )
        min_el = s_col5.number_input(
            "Min El (deg)",
            min_value=0.0,
            max_value=85.0,
            value=10.0,
            step=1.0,
            key="_gs_min_el",
        )

    station_meta = {
        "name": str(preset["name"]),
        "lat_deg": float(gs_lat),
        "lon_deg": float(gs_lon),
        "alt_m": float(gs_alt),
    }

    mc1, mc2 = st.columns([1.4, 1.2])
    gt_window_mode = mc1.selectbox(
        "2D Ground-Track Window",
        ["1 Orbit (Clean)", "2 Orbits", "6 Hours", "1 Day (24h)", "Full Track"],
        index=0,
        key="_gt_window_mode",
        help="Shows a clean sliding orbit window centered on your selected After-Epoch time (avoids 450 overlapping tracks on 30-day runs).",
    )
    gt_proj_label = mc2.selectbox(
        "2D Map Projection",
        ["Equirectangular (Flat World)", "Natural Earth (Oval)", "Orthographic (Globe)"],
        index=0,
        key="_gt_projection_label",
    )
    gt_proj_type = (
        "orthographic"
        if "Orthographic" in gt_proj_label
        else ("natural earth" if "Natural" in gt_proj_label else "equirectangular")
    )
    _tgt_dt_map = None
    if chk_date is not None and isinstance(chk_time, str):
        try:
            _pm = [int(p) for p in chk_time.strip().split(":")]
            if len(_pm) == 2:
                _pm.append(0)
            if len(_pm) == 3:
                _tgt_dt_map = datetime(
                    chk_date.year, chk_date.month, chk_date.day,
                    _pm[0], _pm[1], _pm[2], tzinfo=timezone.utc,
                )
        except ValueError:
            _tgt_dt_map = None

    fig_geo = build_ground_track_figure(
        states=active_states,
        epochs_dt=epochs_dt,
        frame_name=selected_frame,
        track_name=selected_label,
        target_info=target_info,
        station=station_meta,
        window_mode=gt_window_mode,
        target_dt_utc=_tgt_dt_map,
        projection_type=gt_proj_type,
    )
    st.plotly_chart(
        fig_geo,
        width="stretch",
        config={"scrollZoom": True, "displayModeBar": False, "responsive": True},
    )

    if "_global_ts_mode" not in st.session_state:
        st.session_state["_global_ts_mode"] = st.session_state.get("gt_ts_format", "IST (UTC+05:30)")
    _ts_mode = st.radio(
        "Timestamp Display (Passes, Eclipses, Ephemeris Table & CSV)",
        _TS_MODE_OPTIONS,
        horizontal=True,
        key="_global_ts_mode",
        on_change=_sync_global_ts_to_tab3,
    )

    passes = predict_ground_station_passes(
        states=active_states,
        epochs_dt=epochs_dt,
        frame_name=selected_frame,
        station_name=station_meta["name"],
        station_lat_deg=station_meta["lat_deg"],
        station_lon_deg=station_meta["lon_deg"],
        station_alt_m=station_meta["alt_m"],
        min_elevation_deg=float(min_el),
        prefer_orekit=True,
    )

    if passes:
        engine_used = passes[0].detector_engine
        st.caption(
            f"Found **{len(passes)} visibility pass(es)** over "
            f"**{station_meta['name']}** (El >= {min_el:.1f} deg) "
            f"via `{engine_used}`."
        )
        rows = [
            {
                "Pass #": p.pass_index,
                "Station": p.station_name,
                "AOS (UTC)": p.aos_utc,
                "Max El Time (UTC)": p.max_el_utc,
                "LOS (UTC)": p.los_utc,
                "Duration (min)": round(p.duration_s / 60.0, 2),
                "Max El (deg)": round(p.max_elevation_deg, 2),
                "AOS Az (deg)": round(p.aos_azimuth_deg, 1),
                "LOS Az (deg)": round(p.los_azimuth_deg, 1),
            }
            for p in passes
        ]
        df_passes = _apply_table_ts_mode(pd.DataFrame(rows), _ts_mode)
        st.dataframe(df_passes, width="stretch", hide_index=True)

        safe_station = re.sub(r"[^A-Za-z0-9_-]+", "_", station_meta["name"]).strip("_")
        _p_sfx = _ts_file_suffix(_ts_mode)
        st.download_button(
            label=f"Download Passes ({_p_sfx.upper()} CSV)",
            data=df_passes.to_csv(index=False).encode("utf-8"),
            file_name=f"{selected_label}_{safe_station}_passes_{_p_sfx}.csv",
            mime="text/csv",
            key="_dl_passes_csv",
        )
    else:
        st.info(
            f"No visibility passes above {min_el:.1f} deg over "
            f"{station_meta['name']} within this propagation window."
        )

    # Eclipse / Sunlight Power-Budget Section
    st.markdown("### Eclipse & Sunlight Power-Budget Analysis")
    eclipse_summary = predict_eclipse_windows(
        states=active_states,
        epochs_dt=epochs_dt,
        frame_name=selected_frame,
        prefer_orekit=True,
    )

    e1, e2, e3, e4 = st.columns(4)
    e1.metric(
        "Sunlight Fraction",
        f"{eclipse_summary.sunlight_fraction_pct:.1f}%",
        delta=f"{eclipse_summary.sunlight_total_s / 60.0:,.1f} min sunlit",
        delta_color="off",
    )
    e2.metric(
        "Total Umbra Time",
        f"{eclipse_summary.umbra_total_s / 60.0:,.2f} min",
    )
    e3.metric(
        "Penumbra-Only Time",
        f"{eclipse_summary.penumbra_only_s / 60.0:,.2f} min",
    )
    e4.metric(
        "Shadow Events",
        str(len(eclipse_summary.windows)),
    )

    if eclipse_summary.windows:
        st.caption(
            f"Detected **{len(eclipse_summary.windows)} umbra/penumbra interval(s)** "
            f"via `{eclipse_summary.detector_engine}`."
        )
        ecl_rows = [
            {
                "Event #": w.window_index,
                "Shadow Zone": w.shadow_type,
                "Entry (UTC)": w.entry_utc,
                "Exit (UTC)": w.exit_utc,
                "Duration (min)": round(w.duration_s / 60.0, 2),
                "Detector": w.detector_engine,
            }
            for w in eclipse_summary.windows
        ]
        df_ecl = _apply_table_ts_mode(pd.DataFrame(ecl_rows), _ts_mode)
        st.dataframe(df_ecl, width="stretch", hide_index=True)
    else:
        st.success(
            "100% Continuous Sunlight — spacecraft does not enter Earth's umbra "
            "or penumbra during this propagation window."
        )


# [NASA_MISSION_ANALYTICS_END]

st.markdown(
    """
    <style>
      .stApp { background-color: #020611; color: #e2e8f0; }
      header[data-testid="stHeader"] {
        background: rgba(2, 6, 17, 0.55);
        backdrop-filter: blur(8px);
      }
      section[data-testid="stSidebar"] {
        background-color: #060c1a !important;
        border-right: 1px solid #1e293b;
        width: 395px !important;
      }
      section[data-testid="stSidebar"] .block-container {
        padding-top: 0.9rem;
        padding-bottom: 2rem;
      }
      .block-container {
        padding-top: 0.85rem;
        padding-left: 1.3rem;
        padding-right: 1.3rem;
        max-width: 100%;
      }
      .brand-banner {
        display: flex;
        justify-content: space-between;
        align-items: center;
        background: linear-gradient(90deg, #071022 0%, #0a192f 100%);
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 10px;
        padding: 10px 18px;
        margin-bottom: 10px;
      }
      .brand-left { display: flex; flex-direction: column; }
      .brand-title {
        font-size: 17px;
        font-weight: 800;
        color: #f8fafc;
        letter-spacing: 0.4px;
      }
      .brand-sub {
        font-size: 11.5px;
        color: #94a3b8;
      }
      .brand-author {
        background: rgba(6, 182, 212, 0.14);
        border: 1px solid rgba(6, 182, 212, 0.45);
        color: #38bdf8;
        padding: 6px 13px;
        border-radius: 7px;
        font-size: 11.5px;
        font-weight: 700;
        letter-spacing: 0.7px;
      }
      .console-header {
        padding-bottom: 10px;
        margin-bottom: 10px;
        border-bottom: 1px solid #1e293b;
      }
      .console-title {
        font-size: 15px;
        font-weight: 800;
        color: #f8fafc;
      }
      .console-author {
        font-size: 11px;
        color: #38bdf8;
        font-weight: 600;
        margin-top: 2px;
      }
      .section-tag {
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        color: #38bdf8;
        margin-top: 9px;
        margin-bottom: 5px;
      }
      div.stButton > button[kind="primary"],
      div[data-testid="stFormSubmitButton"] > button {
        background: linear-gradient(90deg, #06b6d4 0%, #0284c7 100%) !important;
        color: #020617 !important;
        font-weight: 700 !important;
        border: none !important;
        border-radius: 7px !important;
        box-shadow: 0 4px 16px rgba(6, 182, 212, 0.32);
      }
      div.stButton > button[kind="secondary"] {
        background: #0b1324 !important;
        color: #cbd5e1 !important;
        border: 1px solid #1e293b !important;
        border-radius: 7px !important;
      }
      div[data-testid="stMetric"] {
        background: #070e1d;
        border: 1px solid #1e293b;
        border-radius: 9px;
        padding: 10px 14px;
      }
    
      /* Clean UI refinement */
      section[data-testid="stSidebar"] {
        background-color: #060d1b !important;
        border-right: 1px solid #1e293b;
      }
      div[data-testid="stExpander"] {
        background: #071022;
        border: 1px solid #1e293b;
        border-radius: 8px;
        margin-bottom: 6px;
      }
      div[data-testid="stMetric"] {
        background: #071022;
        border: 1px solid #1e293b;
        border-radius: 8px;
        padding: 10px 12px;
      }
    
      /* Smooth touch/drag on 3D globe & clean dashboard */
      .stPlotlyChart, .js-plotly-plot, .plot-container, .svg-container, canvas {
        touch-action: none !important;
        -webkit-user-select: none;
        user-select: none;
      }
      .block-container {
        padding-top: 1.15rem !important;
        padding-bottom: 1.5rem !important;
        max-width: 1440px;
      }
      section[data-testid="stSidebar"] {
        background-color: #060d1b !important;
        border-right: 1px solid #1e293b;
      }
      div[data-testid="stExpander"] {
        background: #071022;
        border: 1px solid #1e293b;
        border-radius: 10px;
        margin-bottom: 8px;
      }
      div[data-testid="stMetric"] {
        background: #071022;
        border: 1px solid #1e293b;
        border-radius: 10px;
        padding: 10px 14px;
      }
    
      /* NASA-grade clean telemetry bar & smooth touch/orbit 3D scene */
      header[data-testid="stHeader"] {
        background: transparent !important;
        height: 2.5rem !important;
      }
      .block-container {
        padding-top: 2.6rem !important;
        padding-bottom: 1.2rem !important;
        max-width: 1480px !important;
      }
      .stPlotlyChart,
      .stPlotlyChart > div,
      .js-plotly-plot,
      .plot-container,
      .svg-container,
      canvas.gl-canvas {
        touch-action: none !important;
        -ms-touch-action: none !important;
        -webkit-user-select: none !important;
        user-select: none !important;
        cursor: grab !important;
      }
      .stPlotlyChart:active,
      canvas.gl-canvas:active {
        cursor: grabbing !important;
      }
      section[data-testid="stSidebar"] {
        background-color: #060d1b !important;
        border-right: 1px solid #1e293b;
      }
      div[data-testid="stExpander"] {
        background: #071022;
        border: 1px solid #1e293b;
        border-radius: 8px;
        margin-bottom: 6px;
      }
      div[data-testid="stMetric"] {
        background: #071022;
        border: 1px solid #1e293b;
        border-radius: 8px;
        padding: 8px 12px;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

ORBIT_PALETTE = ["#06b6d4", "#f59e0b", "#22c55e", "#a855f7", "#f43f5e", "#eab308"]

ENGINE_OPTIONS = [
    "Orekit Numerical (Full Force Models)",
    "Orekit DSST (Semi-Analytical Mean/Osculating)",
    "Orekit Eckstein-Hechler (Analytical J2-J6)",
    "Orekit Brouwer-Lyddane (Analytical J2-J5 + M2 Drag)",
    "Orekit Keplerian (Analytical Two-Body)",
    "Orekit SGP4/SDP4 (Analytical TLE)",
    "Vallado C++ SGP4 (Reference TLE Benchmark)",
    "Satellite Operator (Multi-Format Window)",
]

PRESET_CATALOG: dict[str, dict[str, Any]] = {
    "Sentinel-2A (Sun-Sync LEO · 786 km)": {
        "mode": "keplerian",
        "name": "SENTINEL-2A",
        "sma_km": 7164.137,
        "ecc": 0.00012,
        "inc_deg": 98.568,
        "raan_deg": 120.0,
        "aop_deg": 90.0,
        "ta_deg": 0.0,
    },
    "ISS Zarya (Low Earth Orbit · 415 km TLE)": {
        "mode": "tle",
        "name": "ISS (ZARYA)",
        "tle": (
            "ISS (ZARYA)\n"
            "1 25544U 98067A   26349.19297222  .00005459  00000+0  10397-3 0  9993\n"
            "2 25544  51.6314 124.2510 0007076 130.5829 229.5777 15.49880384599816"
        ),
    },
    "GPS BIIR-2 (MEO Navigation · 20,200 km)": {
        "mode": "keplerian",
        "name": "GPS-BIIR-2",
        "sma_km": 26560.0,
        "ecc": 0.0045,
        "inc_deg": 55.0,
        "raan_deg": 45.0,
        "aop_deg": 30.0,
        "ta_deg": 15.0,
    },
    "Molniya-3 (Highly Elliptical HEO)": {
        "mode": "keplerian",
        "name": "MOLNIYA-3",
        "sma_km": 26600.0,
        "ecc": 0.74,
        "inc_deg": 63.4,
        "raan_deg": 210.0,
        "aop_deg": 270.0,
        "ta_deg": 20.0,
    },
    "GSAT-Geo (Geostationary · 35,786 km)": {
        "mode": "keplerian",
        "name": "GSAT-GEO",
        "sma_km": 42164.0,
        "ecc": 0.0002,
        "inc_deg": 0.05,
        "raan_deg": 75.0,
        "aop_deg": 0.0,
        "ta_deg": 0.0,
    },
}

# [NASA_INIT_EPOCH_IST_START]
_SB_IST_DELTA = timedelta(hours=5, minutes=30)
_SB_IST_TZ = timezone(_SB_IST_DELTA)


def _parse_init_epoch_to_utc_dt(raw_epoch: str, default_tz_label: str) -> tuple[datetime, str]:
    """Parse manual Initial Epoch (IST, UTC, ISO Z, or offset) into aware UTC datetime."""
    import re as _re

    s = str(raw_epoch).strip()
    if not s:
        raise ValueError("Initial Epoch cannot be empty.")

    explicit_tz = None
    upper = s.upper()
    if upper.endswith(" IST"):
        s = s[:-4].strip()
        explicit_tz = "IST"
    elif upper.endswith(" UTC"):
        s = s[:-4].strip()
        explicit_tz = "UTC"
    elif upper.endswith("Z"):
        s = s[:-1].strip() + "+00:00"
        explicit_tz = "OFFSET"

    s_norm = _re.sub(r"^(\d{4})/(\d{2})/(\d{2})", r"\1-\2-\3", s)
    if " " in s_norm and "T" not in s_norm:
        s_norm = s_norm.replace(" ", "T", 1)

    if _re.fullmatch(r"\d{4}-\d{2}-\d{2}", s_norm):
        s_norm += "T00:00:00"
    elif _re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{1,2}:\d{2}", s_norm):
        s_norm += ":00"

    m_frac = _re.fullmatch(r"(.+?)\.(\d+)(Z|[+-]\d{2}:?\d{2})?", s_norm)
    if m_frac:
        base_part, frac_part, tz_part = m_frac.group(1), m_frac.group(2), m_frac.group(3) or ""
        frac_fixed = frac_part[:6].ljust(6, "0")
        s_norm = f"{base_part}.{frac_fixed}{tz_part}"

    s_norm = _re.sub(r"T(\d):", r"T0\1:", s_norm)

    dt_parsed = datetime.fromisoformat(s_norm)
    if dt_parsed.tzinfo is not None:
        return dt_parsed.astimezone(timezone.utc), "explicit"
    if explicit_tz == "IST":
        return dt_parsed.replace(tzinfo=_SB_IST_TZ).astimezone(timezone.utc), "IST suffix"
    if explicit_tz == "UTC":
        return dt_parsed.replace(tzinfo=timezone.utc), "UTC suffix"
    if "IST" in str(default_tz_label):
        return dt_parsed.replace(tzinfo=_SB_IST_TZ).astimezone(timezone.utc), "IST clock"
    return dt_parsed.replace(tzinfo=timezone.utc), "UTC clock"


def _fmt_epoch_utc_z(dt_utc: datetime) -> str:
    if dt_utc.microsecond:
        return dt_utc.isoformat(timespec="microseconds").replace("+00:00", "Z")
    return dt_utc.isoformat(timespec="seconds").replace("+00:00", "Z")


def _fmt_epoch_ist_str(dt_utc: datetime) -> str:
    dt_i = dt_utc.astimezone(_SB_IST_TZ)
    if dt_i.microsecond:
        return dt_i.strftime("%Y-%m-%d %H:%M:%S.%f").rstrip("0").rstrip(".")
    return dt_i.strftime("%Y-%m-%d %H:%M:%S")


def _on_sb_init_epoch_tz_change() -> None:
    """Auto-convert the sidebar Initial Epoch box when toggling IST <-> UTC."""
    old_tz = str(st.session_state.get("_sb_init_epoch_tz_prev", "IST (UTC+05:30)"))
    new_tz = str(st.session_state.get("_sb_init_epoch_tz", "IST (UTC+05:30)"))
    if new_tz == old_tz:
        return
    try:
        raw_cur = str(st.session_state.get("_sb_init_epoch_str", ""))
        dt_u, _ = _parse_init_epoch_to_utc_dt(raw_cur, old_tz)
        if "IST" in new_tz:
            st.session_state["_sb_init_epoch_str"] = _fmt_epoch_ist_str(dt_u)
        else:
            st.session_state["_sb_init_epoch_str"] = _fmt_epoch_utc_z(dt_u)
    except Exception:  # noqa: BLE001
        pass
    st.session_state["_sb_init_epoch_tz_prev"] = new_tz
# [NASA_INIT_EPOCH_IST_END]

if "mission_objects" not in st.session_state:
    st.session_state["mission_objects"] = []


def _pack_scene_entry(
    ephemeris: Any,
    df: Any,
    oem_text: str,
    report: Any,
    passes_df: pd.DataFrame,
    eclipse_df: pd.DataFrame,
    color: str,
) -> dict[str, Any]:
    seg = ephemeris.segments[0]
    stride = max(1, len(df) // 900)
    indices = list(range(0, len(df), stride))
    if indices[-1] != len(df) - 1:
        indices.append(len(df) - 1)
    sampled = df.iloc[indices]

    states_payload = [
        {
            "epoch": str(row["epoch"]),
            "x_km": round(float(row["x_m"]) / 1000.0, 4),
            "y_km": round(float(row["y_m"]) / 1000.0, 4),
            "z_km": round(float(row["z_m"]) / 1000.0, 4),
            "alt_km": round(float(row["altitude_km"]), 3),
            "speed_km_s": round(float(row["speed_km_s"]), 4),
            "sma_km": round(float(row["sma_km"]), 3),
            "inc_deg": round(float(row["inclination_deg"]), 4),
            "ecc": round(float(row["eccentricity"]), 6),
        }
        for _, row in sampled.iterrows()
    ]
    eng_str = str(seg.metadata.get("propagation_engine", "Orekit"))
    short_tag = (
        "VALLADO-SGP4"
        if "Vallado" in eng_str
        else (
            "OREKIT-SGP4"
            if "TLE" in eng_str
            else (
                "DSST"
                if "DSST" in eng_str
                else (
                    "ANALYTICAL"
                    if "Propagator" in eng_str and "Numerical" not in eng_str
                    else "NUMERICAL"
                )
            )
        )
    )
    return {
        "name": seg.satellite_name or "SATELLITE",
        "frame": seg.coordinate_frame or "GCRF",
        "engine_short": short_tag,
        "color": color,
        "states": states_payload,
        "ephemeris": ephemeris,
        "df": df,
        "oem_text": oem_text,
        "report": report,
        "passes_df": passes_df,
        "eclipse_df": eclipse_df,
    }


with st.sidebar:
    st.markdown(
        '<div class="console-header">'
        '<div class="console-title">🛰️ Mission Control Console</div>'
        '<div class="console-author">Mridul Gupta · Flight Dynamics & Astrodynamics</div>'
        "</div>",
        unsafe_allow_html=True,
    )
    _render_celestrak_tle_sidebar_widget()

    st.markdown(
        '<div class="section-tag">01 // CATALOG PRESET OR CUSTOM</div>',
        unsafe_allow_html=True,
    )
    preset_choice = st.selectbox(
        "Catalog",
        ["Custom Satellite Configuration", *PRESET_CATALOG.keys()],
        label_visibility="collapsed",
    )
    preset_data = PRESET_CATALOG.get(preset_choice)

    st.markdown(
        '<div class="section-tag">02 // PROPAGATION METHOD (7 ENGINES + OPERATOR)</div>',
        unsafe_allow_html=True,
    )
    def_eng = 5 if (preset_data and preset_data["mode"] == "tle") else 0
    engine = st.selectbox(
        "Propagation Method",
        ENGINE_OPTIONS,
        index=def_eng,
        label_visibility="collapsed",
        key="auto_engine_widget",
    )
    engine = render_sidebar_operator_solver_selector(engine)
    is_tle_engine = "SGP4" in engine

    st.markdown(
        '<div class="section-tag">03 // ORBITAL STATE INPUT</div>',
        unsafe_allow_html=True,
    )
    if preset_data:
        input_mode = (
            "Manual TLE Paste"
            if preset_data["mode"] == "tle"
            else "Manual Keplerian Elements"
        )
        st.caption(f"Active Preset: **{preset_choice}**")
    else:
        input_mode = st.selectbox(
            "Input Source",
            [
                "Manual Cartesian State",
                "Manual Keplerian Elements",
                "Manual TLE Paste",
                "Upload Any File (.opm/.oem/.sp3/.tle/.csv/.xlsx/.json/.xml/.txt)",
                "Keplerian Elements (6-DOF)",
                "Equinoctial Elements (GEO/MEO)",
                "Geodetic / Launch Injection (SECO)",
                "CCSDS OMM (JSON / XML + Live NORAD)",
                "CCSDS OEM Ephemeris",
            ],
            index=2 if is_tle_engine else 0,
            label_visibility="collapsed",
        )

    uploaded_file = None
    if input_mode.startswith("Upload"):
        uploaded_file = st.file_uploader(
            "Upload Orbital File",
            type=[
                "opm",
                "oem",
                "sp3",
                "tle",
                "csv",
                "xlsx",
                "xls",
                "json",
                "xml",
                "txt",
            ],
        )

    st.session_state.setdefault("_sb_init_epoch_tz", "IST (UTC+05:30)")
    st.session_state.setdefault("_sb_init_epoch_tz_prev", st.session_state["_sb_init_epoch_tz"])
    st.session_state.setdefault("_sb_init_epoch_str", "2026-12-15 05:30:00")

    sb_init_epoch_tz = st.session_state["_sb_init_epoch_tz"]
    sb_epoch_utc_str = "2026-12-15T00:00:00Z"
    sb_epoch_parse_err = None

    if input_mode in ("Manual Cartesian State", "Manual Keplerian Elements"):
        ep_c1, ep_c2 = st.columns([1.05, 1.55])
        with ep_c1:
            sb_init_epoch_tz = st.selectbox(
                "Epoch Clock",
                ["IST (UTC+05:30)", "UTC"],
                key="_sb_init_epoch_tz",
                on_change=_on_sb_init_epoch_tz_change,
                help="Enter Initial Epoch T0 in IST or UTC. Auto-converts to UTC for Orekit.",
            )
            st.session_state["_sb_init_epoch_tz_prev"] = sb_init_epoch_tz
        sb_is_ist = "IST" in sb_init_epoch_tz
        with ep_c2:
            sb_raw_epoch = st.text_input(
                "Initial Epoch (IST)" if sb_is_ist else "Initial Epoch (UTC)",
                key="_sb_init_epoch_str",
                help="e.g. 2026-12-20 17:02:26.247 (IST) or 2026-12-20T11:32:26.247Z (UTC).",
            )
        try:
            _ep_u_dt, _ep_src = _parse_init_epoch_to_utc_dt(sb_raw_epoch, sb_init_epoch_tz)
            sb_epoch_utc_str = _fmt_epoch_utc_z(_ep_u_dt)
            if sb_is_ist and _ep_src == "explicit":
                st.caption(
                    f"Explicit TZ kept → **`{sb_epoch_utc_str}`** "
                    f"(`{_fmt_epoch_ist_str(_ep_u_dt)} IST`)"
                )
            elif sb_is_ist:
                st.caption(
                    f"Auto-converted: `{_fmt_epoch_ist_str(_ep_u_dt)} IST` "
                    f"→ **`{sb_epoch_utc_str}`**"
                )
            else:
                st.caption(
                    f"In IST: `{_fmt_epoch_ist_str(_ep_u_dt)} IST` "
                    f"(`{sb_epoch_utc_str}`)"
                )
        except ValueError as _ep_err:
            sb_epoch_parse_err = str(_ep_err)
            st.warning(f"Initial Epoch format: {_ep_err}")
    elif input_mode in SIDEBAR_OPERATOR_MODES:
        sb_init_epoch_tz = st.selectbox(
            "Initial Epoch Clock (if no Z/offset)",
            ["IST (UTC+05:30)", "UTC"],
            key="_sb_init_epoch_tz",
            on_change=_on_sb_init_epoch_tz_change,
            help="Applies when Operator epoch has no trailing Z or +HH:MM offset (or append IST).",
        )
        st.session_state["_sb_init_epoch_tz_prev"] = sb_init_epoch_tz

    with st.form("mission_console_form"):
        sat_name = "SENTINEL-LEO"
        epoch_str = sb_epoch_utc_str
        input_frame = "GCRF"
        pos_x, pos_y, pos_z = 6_978_137.0, 0.0, 0.0
        vel_x, vel_y, vel_z = 0.0, -1_028.15, 7_488.35
        sma_km = (
            preset_data["sma_km"]
            if preset_data and "sma_km" in preset_data
            else 6978.137
        )
        ecc = preset_data["ecc"] if preset_data and "ecc" in preset_data else 0.001
        inc_deg = (
            preset_data["inc_deg"] if preset_data and "inc_deg" in preset_data else 97.8
        )
        raan_deg = (
            preset_data["raan_deg"]
            if preset_data and "raan_deg" in preset_data
            else 124.25
        )
        aop_deg = (
            preset_data["aop_deg"] if preset_data and "aop_deg" in preset_data else 90.0
        )
        ta_deg = (
            preset_data["ta_deg"] if preset_data and "ta_deg" in preset_data else 0.0
        )
        anom_type = "TRUE"
        iss_key = "ISS Zarya (Low Earth Orbit · 415 km TLE)"
        tle_default = (
            preset_data["tle"]
            if preset_data and "tle" in preset_data
            else PRESET_CATALOG[iss_key]["tle"]
        )
        tle_text = tle_default
        use_latest_file_state = True

        ALL_FRAMES = ["GCRF", "EME2000", "ITRF", "TEME", "TOD", "MOD"]

        if input_mode in ("Manual Cartesian State", *SIDEBAR_OPERATOR_MODES):
            if input_mode == "Manual Cartesian State":
                c_n, c_f = st.columns([1.6, 1.2])
                sat_name = c_n.text_input("Satellite Name", value="SENTINEL-LEO")
                input_frame = c_f.selectbox("Input Frame", ALL_FRAMES)
                p1, p2, p3 = st.columns(3)
                pos_x = p1.number_input("X (m)", value=6_978_137.0, format="%.2f")
                pos_y = p2.number_input("Y (m)", value=0.0, format="%.2f")
                pos_z = p3.number_input("Z (m)", value=0.0, format="%.2f")
                v1, v2, v3 = st.columns(3)
                vel_x = v1.number_input("VX (m/s)", value=0.0, format="%.3f")
                vel_y = v2.number_input("VY (m/s)", value=-1_028.15, format="%.3f")
                vel_z = v3.number_input("VZ (m/s)", value=7_488.35, format="%.3f")
            else:
                (
                    sat_name,
                    epoch_str,
                    input_frame,
                    pos_x,
                    pos_y,
                    pos_z,
                    vel_x,
                    vel_y,
                    vel_z,
                ) = render_sidebar_operator_inputs(input_mode)

        elif input_mode == "Manual Keplerian Elements":
            default_k_name = preset_data["name"] if preset_data else "KEPLER-SAT"
            c_n, c_f = st.columns([1.6, 1.2])
            sat_name = c_n.text_input("Satellite Name", value=default_k_name)
            input_frame = c_f.selectbox("Input Frame", ["GCRF", "EME2000", "TOD", "MOD"])
            k1, k2 = st.columns(2)
            sma_km = k1.number_input(
                "SMA a (km)", min_value=6480.0, value=float(sma_km)
            )
            ecc = k2.number_input(
                "Eccentricity e", 0.0, 0.98, float(ecc), format="%.5f"
            )
            k3, k4 = st.columns(2)
            inc_deg = k3.number_input("Inclination (°)", 0.0, 180.0, float(inc_deg))
            raan_deg = k4.number_input("RAAN Ω (°)", 0.0, 360.0, float(raan_deg))
            k5, k6 = st.columns(2)
            aop_deg = k5.number_input("Arg Perigee ω (°)", 0.0, 360.0, float(aop_deg))
            anom_type = k6.selectbox("Anomaly Type", ["TRUE", "MEAN"])
            ta_deg = st.number_input("Anomaly Angle (°)", 0.0, 360.0, float(ta_deg))

        elif input_mode == "Manual TLE Paste":
            tle_text = st.text_area(
                "Two-Line Element Set (TLE)",
                value=tle_default,
                height=110,
                key="auto_tle_text_widget",
            )

        else:
            use_latest_file_state = st.checkbox(
                "Start propagation from FINAL epoch in multi-record file",
                value=True,
            )

        st.markdown(
            '<div class="section-tag">04 // TIME HORIZON, FRAMES & VIEW SPEED</div>',
            unsafe_allow_html=True,
        )
        h1, h2 = st.columns(2)
        duration_days = h1.number_input(
            "Duration (days)",
            min_value=0.01,
            max_value=365.0,
            value=30.0,
            step=1.0,
        )
        # [DATE_RANGE_DURATION_SYNC_START]
        if st.session_state.get('_dr_range_active') and float(st.session_state.get('_dr_duration_days', 0.0)) > 0.0:
            duration_days = float(st.session_state['_dr_duration_days'])
        # [DATE_RANGE_DURATION_SYNC_END]
        start_delay_hours = h2.number_input(
            "Start After (hr)",
            min_value=0.0,
            max_value=8760.0,
            value=0.0,
            step=1.0,
        )
        output_step_s = st.number_input(
            "Output Step (s)",
            min_value=5.0,
            max_value=86400.0,
            value=300.0,
            step=30.0,
        )

        f_col1, f_col2 = st.columns(2)
        if engine.startswith("Vallado"):
            output_frame = f_col1.selectbox(
                "Output Frame", ["TEME"], key="auto_output_frame_widget"
            )
        else:
            output_frame = f_col1.selectbox(
                "Output Frame",
                ALL_FRAMES,
                index=3 if is_tle_engine else 0,
            )
        default_sim_speed = f_col2.number_input(
            "Initial 3D Speed (x)",
            min_value=0.05,
            max_value=500.0,
            value=0.25,
            step=0.05,
        )
        append_scene = st.checkbox(
            "Overlay onto active 3D scene (compare methods / multi-satellite)",
            value=False,
        )

        iers_conv = "IERS_2010"
        attitude_mode = "INERTIAL"
        orbit_rep, pos_angle_type = "CARTESIAN", "TRUE"
        integrator_choice = "dormand_prince_853"
        min_step_s, max_step_s, pos_tol_m = 0.001, 300.0, 0.01
        fixed_step_s, adams_steps = 10.0, 4
        mass_kg, drag_area, drag_cd, srp_area, srp_cr = 1200.0, 8.0, 2.2, 12.0, 1.3
        grav_deg, grav_ord = 20, 20
        enable_solid_tides, enable_ocean_tides = False, False
        ocean_deg, ocean_ord = 4, 4
        enable_drag, atm_model, sw_source = True, "nrlmsise00", "CUSTOM_FLUX"
        f107_daily, f107_mean, ap_idx, kp_idx = 150.0, 150.0, 15.0, 3.0
        hp_n, exp_rho0, exp_h0, exp_scale = 4.0, 3.614e-13, 700_000.0, 88_667.0
        enable_sun, enable_moon = True, True
        enable_jupiter, enable_venus, enable_mars = False, False, False
        enable_srp, enable_albedo, albedo_res, enable_rel = True, False, 10.0, False
        reentry_alt_km, custom_mu = 105.0, 398600.4418
        dsst_prop_type, dsst_init_type = "OSCULATING", "OSCULATING"
        bl_m2 = 0.0
        tle_verify_chk, tle_override_bstar_on, tle_bstar_val = True, False, 0.0001
        vallado_grav = "wgs72"

        # Impulsive Delta-V & Ground Station defaults
        en_dv, dv_hr, dv_x, dv_y, dv_z, dv_mode, dv_isp = (
            False,
            24.0,
            0.0,
            15.0,
            0.0,
            "VNC",
            300.0,
        )
        en_passes, gs_name, gs_lat, gs_lon, gs_alt, gs_el, en_eclipse = (
            True,
            "CHENNAI-GS1",
            13.0827,
            80.2707,
            50.0,
            10.0,
            True,
        )

        if engine.startswith(("Orekit Numerical", "Orekit DSST")):
            with st.expander(
                "⚙️ Integrator, Orbit Type, Attitude & IERS", expanded=False
            ):
                integrator_choice = st.selectbox(
                    "Hipparchus ODE Integrator",
                    [
                        "dormand_prince_853",
                        "dormand_prince_54",
                        "gragg_bulirsch_stoer",
                        "adams_moulton",
                        "adams_bashforth",
                        "classical_rk4",
                        "gill_rk4",
                    ],
                )
                i1, i2, i3 = st.columns(3)
                min_step_s = i1.number_input(
                    "Min Step (s)", 1e-5, 60.0, 0.001, format="%.4f"
                )
                max_step_s = i2.number_input("Max Step (s)", 1.0, 7200.0, 300.0)
                pos_tol_m = i3.number_input(
                    "Pos Tol (m)", 1e-4, 1000.0, 0.01, format="%.4f"
                )
                i4, i5 = st.columns(2)
                fixed_step_s = i4.number_input("RK4 Fixed Step (s)", 0.1, 600.0, 10.0)
                adams_steps = i5.number_input("Adams Multi-Steps", 2, 12, 4)

                o1, o2 = st.columns(2)
                orbit_rep = o1.selectbox(
                    "Orbit Representation",
                    ["CARTESIAN", "EQUINOCTIAL", "KEPLERIAN", "CIRCULAR"],
                )
                pos_angle_type = o2.selectbox(
                    "Position Angle", ["TRUE", "ECCENTRIC", "MEAN"]
                )
                a1, a2 = st.columns(2)
                attitude_mode = a1.selectbox(
                    "Attitude Law",
                    ["INERTIAL", "NADIR_POINTING", "LOF_LVLH", "LOF_VNC", "LOF_QSW"],
                )
                iers_conv = a2.selectbox(
                    "IERS Convention", ["IERS_2010", "IERS_2003", "IERS_1996"]
                )
                if engine.startswith("Orekit DSST"):
                    d1, d2 = st.columns(2)
                    dsst_prop_type = d1.selectbox("DSST Output", ["OSCULATING", "MEAN"])
                    dsst_init_type = d2.selectbox(
                        "DSST Initial", ["OSCULATING", "MEAN"]
                    )

            with st.expander(
                "🌍 Gravity Harmonics, Solid & Ocean Tides", expanded=False
            ):
                g1, g2 = st.columns(2)
                grav_deg = g1.number_input("Harmonic Degree (0-360)", 0, 360, 20)
                grav_ord = g2.number_input("Harmonic Order (0-360)", 0, 360, 20)
                custom_mu = st.number_input(
                    "Earth GM μ (km³/s²)",
                    300000.0,
                    500000.0,
                    398600.4418,
                    format="%.4f",
                )
                if engine.startswith("Orekit Numerical"):
                    enable_solid_tides = st.checkbox(
                        "IERS Solid Earth Tides (Sun+Moon)",
                        False,
                        key="auto_enable_solid_tides_widget",
                    )
                    enable_ocean_tides = st.checkbox("FES2004 Ocean Tides", False)
                    ot1, ot2 = st.columns(2)
                    ocean_deg = ot1.number_input("Ocean Tide Degree", 1, 20, 4)
                    ocean_ord = ot2.number_input("Ocean Tide Order", 1, 20, 4)

            with st.expander(
                "🌫️ Drag, Atmosphere & Space Weather (F10.7/Ap/Kp)", expanded=False
            ):
                enable_drag = st.checkbox(
                    "Enable Atmospheric Drag", value=True, key="auto_enable_drag_widget"
                )
                atm_model = st.selectbox(
                    "Atmosphere Density Model",
                    ["nrlmsise00", "dtm2000", "harris_priester", "simple_exponential"],
                )
                sw_source = st.selectbox(
                    "Space Weather Source",
                    [
                        "CUSTOM_FLUX",
                        "CSSI_DATA",
                        "MSAFE_AVERAGE",
                        "MSAFE_STRONG",
                        "MSAFE_WEAK",
                        "SW_LAST5YEARS",
                    ],
                    key="auto_space_weather_source_widget",
                )
                sw1, sw2 = st.columns(2)
                f107_daily = sw1.number_input("Daily F10.7 Flux", 50.0, 400.0, 150.0)
                f107_mean = sw2.number_input("81-Day Mean F10.7", 50.0, 400.0, 150.0)
                sw3, sw4 = st.columns(2)
                ap_idx = sw3.number_input("Geomagnetic Ap", 0.0, 400.0, 15.0)
                kp_idx = sw4.number_input("Geomagnetic Kp (0-9)", 0.0, 9.0, 3.0)
                hp_n = st.number_input(
                    "Harris-Priester Cosine Exp (2-6)", 2.0, 6.0, 4.0
                )
                ex1, ex2, ex3 = st.columns(3)
                exp_rho0 = ex1.number_input(
                    "Exp ρ0", 1e-18, 1.0, 3.614e-13, format="%.3e"
                )
                exp_h0 = ex2.number_input("Exp h0 (m)", 0.0, 2000000.0, 700000.0)
                exp_scale = ex3.number_input("Scale H (m)", 1000.0, 500000.0, 88667.0)

            with st.expander(
                "☀️ Spacecraft, Third-Body Planets, SRP, Albedo & GR", expanded=False
            ):
                s1, s2, s3 = st.columns(3)
                mass_kg = s1.number_input(
                    "Mass (kg)", 0.1, 1000000.0, 1200.0, key="auto_mass_kg_widget"
                )
                drag_area = s2.number_input(
                    "Drag Area (m²)", 0.0, 10000.0, 8.0, key="auto_drag_area_m2_widget"
                )
                drag_cd = s3.number_input(
                    "Drag Cd", 0.0, 10.0, 2.2, key="auto_drag_cd_widget"
                )
                r1, r2, r3 = st.columns(3)
                srp_area = r1.number_input(
                    "SRP Area (m²)", 0.0, 10000.0, 12.0, key="auto_srp_area_m2_widget"
                )
                srp_cr = r2.number_input("SRP Cr", 0.0, 5.0, 1.3)
                reentry_alt_km = r3.number_input(
                    "Re-entry Stop (km)", 0.0, 300.0, 105.0
                )

                b1, b2 = st.columns(2)
                enable_sun = b1.checkbox(
                    "Sun Gravity", value=True, key="auto_enable_sun_gravity_widget"
                )
                enable_moon = b2.checkbox(
                    "Moon Gravity", value=True, key="auto_enable_moon_gravity_widget"
                )
                if engine.startswith("Orekit Numerical"):
                    p1, p2, p3 = st.columns(3)
                    enable_jupiter = p1.checkbox("Jupiter", value=False)
                    enable_venus = p2.checkbox("Venus", value=False)
                    enable_mars = p3.checkbox("Mars", value=False)

                enable_srp = st.checkbox(
                    "Direct Solar Radiation Pressure (SRP)",
                    True,
                    key="auto_enable_srp_widget",
                )
                if st.checkbox(
                    "ECOM2 Empirical SRP (D0 / Y0 / B0)",
                    value=False,
                    key="num_enable_ecom2_srp",
                    help="Native Orekit ECOM2 Sun-DYB empirical SRP (validated to 3.35 m 30-day RMS on GPS G01).",
                ):
                    _ec1, _ec2, _ec3 = st.columns(3)
                    _ec1.number_input(
                        "D0 (nm/s²)",
                        value=-83.752,
                        step=0.100,
                        format="%.3f",
                        key="num_ecom2_d0",
                    )
                    _ec2.number_input(
                        "Y0 (nm/s²)",
                        value=-0.547,
                        step=0.050,
                        format="%.3f",
                        key="num_ecom2_y0",
                    )
                    _ec3.number_input(
                        "B0 (nm/s²)",
                        value=1.885,
                        step=0.050,
                        format="%.3f",
                        key="num_ecom2_b0",
                    )
                if engine.startswith("Orekit Numerical"):
                    enable_albedo = st.checkbox(
                        "Knocke Earth Albedo & IR Radiation", False
                    )
                    albedo_res = st.number_input("Albedo Grid Res (°)", 2.0, 45.0, 10.0)
                    enable_rel = st.checkbox(
                        "Post-Newtonian General Relativity",
                        False,
                        key="auto_enable_relativity_widget",
                    )

            if engine.startswith("Orekit Numerical"):
                with st.expander("🔥 Impulsive Delta-V Maneuver", expanded=False):
                    en_dv = st.checkbox("Execute Impulsive ΔV Burn", value=False)
                    m_c1, m_c2 = st.columns(2)
                    dv_hr = m_c1.number_input("Burn Offset (hr)", 0.0, 8760.0, 24.0)
                    dv_mode = m_c2.selectbox("ΔV Frame", ["VNC", "LVLH", "INERTIAL"])
                    m_c3, m_c4, m_c5 = st.columns(3)
                    dv_x = m_c3.number_input(
                        "ΔVX (m/s)", -5000.0, 5000.0, 0.0, format="%.2f"
                    )
                    dv_y = m_c4.number_input(
                        "ΔVY (m/s)", -5000.0, 5000.0, 15.0, format="%.2f"
                    )
                    dv_z = m_c5.number_input(
                        "ΔVZ (m/s)", -5000.0, 5000.0, 0.0, format="%.2f"
                    )
                    dv_isp = st.number_input("Thruster Isp (s)", 10.0, 10000.0, 300.0)

        elif "Analytical" in engine and not is_tle_engine:
            with st.expander("⚙️ Analytical Propagator Parameters", expanded=True):
                mass_kg = st.number_input(
                    "Spacecraft Mass (kg)", 0.1, 1000000.0, 1000.0
                )
                iers_conv = st.selectbox(
                    "IERS Convention", ["IERS_2010", "IERS_2003", "IERS_1996"]
                )
                if "Brouwer-Lyddane" in engine:
                    bl_m2 = st.number_input(
                        "Empirical Drag M2 (rad/s², e.g. 1e-14)",
                        min_value=0.0,
                        max_value=1e-6,
                        value=0.0,
                        format="%.3e",
                    )

        else:
            with st.expander("⚙️ SGP4 / SDP4 TLE Method Parameters", expanded=True):
                tle_verify_chk = st.checkbox("Enforce Modulo-10 Checksum", value=True)
                tle_override_bstar_on = st.checkbox("Override TLE B* Drag Term", False)
                tle_bstar_val = st.number_input(
                    "Custom B* (1/Earth-Radii)", -1.0, 1.0, 0.0001, format="%.6e"
                )
                if engine.startswith("Vallado"):
                    vallado_grav = st.selectbox(
                        "Vallado Earth Constants", ["wgs72", "wgs84", "wgs72old"]
                    )
                else:
                    t1, t2 = st.columns(2)
                    mass_kg = t1.number_input("Mass (kg)", 0.1, 1000000.0, 1000.0)
                    iers_conv = t2.selectbox(
                        "IERS Convention", ["IERS_2010", "IERS_2003", "IERS_1996"]
                    )
                    attitude_mode = st.selectbox(
                        "Attitude Law",
                        [
                            "INERTIAL",
                            "NADIR_POINTING",
                            "LOF_LVLH",
                            "LOF_VNC",
                            "LOF_QSW",
                        ],
                    )

        with st.expander("📡 Ground-Station Passes & Eclipse Windows", expanded=False):
            en_passes = st.checkbox("Compute Ground-Station AOS/LOS Passes", value=True)
            en_eclipse = st.checkbox(
                "Compute Earth Eclipse (Umbra) Windows", value=True
            )
            gs_name = st.text_input("Ground Station ID", value="CHENNAI-GS1")
            g1, g2 = st.columns(2)
            gs_lat = g1.number_input("Lat (°)", -90.0, 90.0, 13.0827, format="%.4f")
            gs_lon = g2.number_input("Lon (°)", -180.0, 180.0, 80.2707, format="%.4f")
            g3, g4 = st.columns(2)
            gs_alt = g3.number_input("Alt (m)", -500.0, 10000.0, 50.0)
            gs_el = g4.number_input("Min Elev (°)", 0.0, 89.0, 10.0)

        submitted = st.form_submit_button(
            "🚀 Simulate & Launch Trajectory",
            width="stretch",
        )

    if st.session_state["mission_objects"] and st.button(
        "🗑️ Clear Active Orbits",
        type="secondary",
        width="stretch",
    ):
        st.session_state["mission_objects"] = []
        st.session_state.pop("_od_prefer_tab1_ephem", None)
        st.session_state.pop("latest_propagated_ephemeris", None)
        st.session_state.pop("latest_ground_track_df", None)
        st.session_state.pop("_epoch_hdr_globe_payload", None)
        st.session_state.pop("_epoch_hdr_span_sig", None)
        st.rerun()

st.markdown(
    '<div class="brand-banner">'
    '<div class="brand-left">'
    '<span class="brand-title">🛰️ Satellite Orbit Prediction & Flight Dynamics Suite</span>'
    '<span class="brand-sub">Native Java Orekit Numerical · DSST · Eckstein-Hechler · '
    "Brouwer-Lyddane · SGP4/SDP4 · Impulsive ΔV · Ground Passes & Eclipse</span>"
    "</div>"
    '<div class="brand-author">MRIDUL GUPTA · ASTRODYNAMICS</div>'
    "</div>",
    unsafe_allow_html=True,
)

if submitted:
    try:
        duration_s = float(duration_days) * 86400.0
        start_delay_s = float(start_delay_hours) * 3600.0

        with st.spinner(f"Executing {engine}..."):
            if input_mode.startswith("Upload"):
                if uploaded_file is None:
                    raise ValueError("Upload an orbital data file first.")
                suffix = Path(uploaded_file.name).suffix
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(uploaded_file.getvalue())
                    tmp_path = Path(tmp.name)
                try:
                    sat_input = load_satellite_input_from_file(
                        tmp_path, use_latest_state=use_latest_file_state
                    )
                    sat_input.source_file = uploaded_file.name
                finally:
                    tmp_path.unlink(missing_ok=True)

            elif input_mode == "Manual TLE Paste":
                lines = [ln.strip() for ln in tle_text.splitlines() if ln.strip()]
                l1 = next((ln for ln in lines if ln.startswith("1 ")), None)
                l2 = next((ln for ln in lines if ln.startswith("2 ")), None)
                if not l1 or not l2:
                    raise ValueError("Both TLE Line 1 and Line 2 are required.")
                name = next(
                    (ln for ln in lines if not ln.startswith(("1 ", "2 "))),
                    "TLE-SAT",
                )
                sat_input = SatelliteInput(
                    satellite_name=name,
                    coordinate_frame="TEME",
                    source_format="tle",
                    tle_line1=l1,
                    tle_line2=l2,
                )

            elif input_mode == "Manual Keplerian Elements":
                if sb_epoch_parse_err:
                    raise ValueError(f"Invalid Initial Epoch: {sb_epoch_parse_err}")
                epoch_utc_final = sb_epoch_utc_str
                elems = OrbitalElements(
                    semi_major_axis_m=sma_km * 1000.0,
                    eccentricity=ecc,
                    inclination_deg=inc_deg,
                    raan_deg=raan_deg,
                    argument_of_perigee_deg=aop_deg,
                    true_anomaly_deg=ta_deg if anom_type == "TRUE" else None,
                    mean_anomaly_deg=ta_deg if anom_type == "MEAN" else None,
                )
                sat_input = SatelliteInput(
                    satellite_name=sat_name.strip() or "KEPLER-SAT",
                    epoch=epoch_utc_final,
                    time_scale="UTC",
                    coordinate_frame=input_frame,
                    orbital_elements=elems,
                    source_format="manual-keplerian",
                )

            else:
                if input_mode == "Manual Cartesian State":
                    if sb_epoch_parse_err:
                        raise ValueError(f"Invalid Initial Epoch: {sb_epoch_parse_err}")
                    epoch_utc_final = sb_epoch_utc_str
                else:
                    _op_dt_u, _ = _parse_init_epoch_to_utc_dt(epoch_str, sb_init_epoch_tz)
                    epoch_utc_final = _fmt_epoch_utc_z(_op_dt_u)
                sat_input = SatelliteInput(
                    satellite_name=sat_name.strip() or "CARTESIAN-SAT",
                    epoch=epoch_utc_final,
                    time_scale="UTC",
                    coordinate_frame=input_frame,
                    position_m=Vector3D(x=pos_x, y=pos_y, z=pos_z),
                    velocity_m_s=Vector3D(x=vel_x, y=vel_y, z=vel_z),
                    source_format="manual-cartesian",
                )

        if float(start_delay_hours) > 0.0 and sat_input.epoch:
            ep_raw = sat_input.epoch.strip()
            ep_iso = ep_raw[:-1] + "+00:00" if ep_raw.endswith("Z") else ep_raw
            ep_dt = datetime.fromisoformat(ep_iso).astimezone(timezone.utc)
            sat_input.epoch = (
                (ep_dt + timedelta(hours=float(start_delay_hours)))
                .isoformat(timespec="microseconds")
                .replace("+00:00", "Z")
            )

        if is_tle_engine:
            if not sat_input.tle_line1 or not sat_input.tle_line2:
                raise ValueError(
                    "SGP4/SDP4 requires TLE lines. Switch input to TLE "
                    "or choose an Orekit Numerical/DSST/Analytical engine."
                )
            bstar_ov = float(tle_bstar_val) if tle_override_bstar_on else None
            if engine.startswith("Vallado"):
                ephemeris = propagate_vallado_sgp4(
                    sat_input,
                    duration_s=duration_s,
                    step_s=float(output_step_s),
                    gravity_constants=vallado_grav,
                    verify_checksum=tle_verify_chk,
                    bstar_override=bstar_ov,
                )
            else:
                tle_cfg = TLEPropagatorConfig(
                    output_frame=output_frame,
                    iers_conventions=iers_conv,
                    verify_checksum=tle_verify_chk,
                    mass_kg=float(mass_kg),
                    attitude_mode=attitude_mode,
                    bstar_override=bstar_ov,
                )
                ephemeris = propagate_tle(
                    sat_input,
                    duration_s=duration_s,
                    step_s=float(output_step_s),
                    tle_config=tle_cfg,
                )
        else:
            if (
                sat_input.tle_line1
                and sat_input.position_m is None
                and sat_input.orbital_elements.semi_major_axis_m is None
            ):
                raise ValueError(
                    "TLE input selected with non-TLE engine. Choose Orekit SGP4 "
                    "or Vallado SGP4 for TLEs, or provide a Cartesian/Keplerian/file state."
                )
            cfg = OrekitPropagatorConfig(
                integrator_type=integrator_choice,
                min_step_s=float(min_step_s),
                max_step_s=float(max_step_s),
                position_tolerance_m=float(pos_tol_m),
                rk4_fixed_step_s=float(fixed_step_s),
                adams_n_steps=int(adams_steps),
                orbit_type=orbit_rep,
                position_angle_type=pos_angle_type,
                attitude_mode=attitude_mode,
                output_frame=output_frame,
                iers_conventions=iers_conv,
                central_body_mu_m3_s2=float(custom_mu) * 1e9,
                mass_kg=float(mass_kg),
                drag_area_m2=float(drag_area),
                drag_coeff_cd=float(drag_cd),
                srp_area_m2=float(srp_area),
                srp_coeff_cr=float(srp_cr),
                enable_ecom2_srp=bool(
                    st.session_state.get("num_enable_ecom2_srp", False)
                ),
                ecom2_d0_nm_s2=float(st.session_state.get("num_ecom2_d0", -83.752)),
                ecom2_y0_nm_s2=float(st.session_state.get("num_ecom2_y0", -0.547)),
                ecom2_b0_nm_s2=float(st.session_state.get("num_ecom2_b0", 1.885)),
                gravity_degree=int(grav_deg),
                gravity_order=int(min(grav_ord, grav_deg)),
                enable_solid_tides=bool(enable_solid_tides),
                enable_ocean_tides=bool(enable_ocean_tides),
                ocean_tides_degree=int(ocean_deg),
                ocean_tides_order=int(min(ocean_ord, ocean_deg)),
                enable_drag=bool(enable_drag),
                atmosphere_model=atm_model,
                space_weather_source=sw_source,
                solar_f107_daily=float(f107_daily),
                solar_f107_mean=float(f107_mean),
                geomagnetic_ap=float(ap_idx),
                geomagnetic_kp=float(kp_idx),
                hp_cosine_exponent=float(hp_n),
                exp_rho0_kg_m3=float(exp_rho0),
                exp_h0_m=float(exp_h0),
                exp_scale_height_m=float(exp_scale),
                enable_sun_gravity=bool(enable_sun),
                enable_moon_gravity=bool(enable_moon),
                enable_jupiter_gravity=bool(enable_jupiter),
                enable_venus_gravity=bool(enable_venus),
                enable_mars_gravity=bool(enable_mars),
                enable_srp=bool(enable_srp),
                enable_knocke_albedo_ir=bool(enable_albedo),
                knocke_angular_res_deg=float(albedo_res),
                enable_relativity=bool(enable_rel),
                reentry_stop_altitude_m=float(reentry_alt_km) * 1000.0,
                enable_impulsive_maneuver=bool(en_dv),
                maneuver_offset_hours=float(dv_hr),
                maneuver_dv_x_m_s=float(dv_x),
                maneuver_dv_y_m_s=float(dv_y),
                maneuver_dv_z_m_s=float(dv_z),
                maneuver_frame_mode=dv_mode,
                maneuver_isp_s=float(dv_isp),
                dsst_propagation_type=dsst_prop_type,
                dsst_initial_state_type=dsst_init_type,
                brouwer_lyddane_m2_rad_s2=float(bl_m2),
                station_name=gs_name,
                station_lat_deg=float(gs_lat),
                station_lon_deg=float(gs_lon),
                station_alt_m=float(gs_alt),
                min_elevation_deg=float(gs_el),
                station_min_el_deg=float(gs_el),
                enable_pass_analysis=bool(en_passes),
                enable_ground_station=bool(en_passes),
                enable_eclipse_analysis=bool(en_eclipse),
                enable_eclipse_log=bool(en_eclipse),
            )

            if engine.startswith("Orekit DSST"):
                ephemeris = propagate_orekit_dsst(
                    sat_input,
                    duration_s=duration_s,
                    step_s=float(output_step_s),
                    config=cfg,
                )
            elif "Eckstein-Hechler" in engine:
                ephemeris = propagate_orekit_analytical(
                    sat_input,
                    duration_s=duration_s,
                    step_s=float(output_step_s),
                    method="eckstein_hechler",
                    config=cfg,
                )
            elif "Brouwer-Lyddane" in engine:
                ephemeris = propagate_orekit_analytical(
                    sat_input,
                    duration_s=duration_s,
                    step_s=float(output_step_s),
                    method="brouwer_lyddane",
                    config=cfg,
                )
            elif "Keplerian" in engine:
                ephemeris = propagate_orekit_analytical(
                    sat_input,
                    duration_s=duration_s,
                    step_s=float(output_step_s),
                    method="keplerian",
                    config=cfg,
                )
            else:
                ephemeris = propagate_orekit_numerical(
                    sat_input,
                    duration_s=duration_s,
                    step_s=float(output_step_s),
                    config=cfg,
                )

        report = validate_ephemeris(ephemeris)
        df = ephemeris_to_dataframe(ephemeris, include_orbital_elements=True)
        oem_text = export_ephemeris_oem(
            ephemeris, originator="MRIDUL_GUPTA_FLIGHT_DYNAMICS"
        )
        seg_states = ephemeris.segments[0].states
        passes_df = (
            compute_ground_station_passes(seg_states, gs_lat, gs_lon, gs_alt, gs_el)
            if en_passes
            else pd.DataFrame()
        )
        eclipse_df = (
            compute_eclipse_windows(seg_states) if en_eclipse else pd.DataFrame()
        )

        existing = list(st.session_state["mission_objects"]) if append_scene else []
        color = ORBIT_PALETTE[len(existing) % len(ORBIT_PALETTE)]
        entry = _pack_scene_entry(
            ephemeris, df, oem_text, report, passes_df, eclipse_df, color
        )
        entry["sim_speed"] = float(default_sim_speed)
        existing.append(entry)
        st.session_state["mission_objects"] = existing
        st.session_state["_od_prefer_tab1_ephem"] = False
        st.session_state["latest_propagated_ephemeris"] = ephemeris
        st.session_state.pop("latest_ground_track_df", None)

    except Exception as exc:  # noqa: BLE001
        st.error(f"Propagation failed: {exc}")
        with st.expander("Technical Traceback"):
            st.code(traceback.format_exc())

mission_objects = st.session_state["mission_objects"]
active_speed = mission_objects[-1].get("sim_speed", 2.0) if mission_objects else 2.0

globe_payload = [
    {
        "name": obj["name"],
        "frame": obj["frame"],
        "engine_short": obj["engine_short"],
        "color": obj["color"],
        "states": obj["states"],
    }
    for obj in mission_objects
]

# [DATE_RANGE_PROPAGATION_START]
from datetime import datetime as _dr_dt, timezone as _dr_tz
from src.ui.date_range_controls import render_propagation_controls as _render_dr_controls
_dr_seed = st.session_state.setdefault('_dr_seed_utc', _dr_dt.now(_dr_tz.utc))
_render_dr_controls(default_epoch_utc=_dr_seed, frame_name='EME2000')
# [DATE_RANGE_PROPAGATION_END]
_render_interactive_epoch_header()
components.html(
    _inject_epoch_markers_into_globe_html(
        build_mission_globe_html(
            globe_payload, default_speed=active_speed, height_px=690
        )
    ),
    height=696,
    scrolling=False,
)
_render_ground_track_and_pass_predictor()
from src.orbit.mission_v2 import render_v2_mission_analysis_suite

render_v2_mission_analysis_suite(
    tracks=_extract_ephemeris_tracks_from_state(),
    chosen_track=st.session_state.get("_epoch_hdr_track"),
    chk_date=st.session_state.get("_epoch_hdr_date"),
    chk_time=st.session_state.get("_epoch_hdr_time"),
)

if mission_objects:
    latest = mission_objects[-1]
    ephemeris = latest["ephemeris"]
    df = latest["df"]
    report = latest["report"]
    oem_text = latest["oem_text"]
    passes_df = latest["passes_df"]
    eclipse_df = latest["eclipse_df"]
    seg = ephemeris.segments[0]

    init_m = cartesian_to_orbital_metrics(seg.states[0])
    final_m = cartesian_to_orbital_metrics(seg.states[-1])
    delta_alt = final_m["altitude_km"] - init_m["altitude_km"]
    delta_sma = final_m["semi_major_axis_km"] - init_m["semi_major_axis_km"]

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Generated States", f"{len(df):,}")
    m2.metric(
        "Final Altitude",
        f"{final_m['altitude_km']:,.2f} km",
        f"{delta_alt:+.2f} km",
    )
    m3.metric(
        "Semi-Major Axis",
        f"{final_m['semi_major_axis_km']:,.2f} km",
        f"{delta_sma:+.2f} km",
    )
    m4.metric("Inclination", f"{final_m['inclination_deg']:.4f}°")
    m5.metric("Orbital Period", f"{final_m['period_min']:.2f} min")

    tab_charts, tab_events, tab_table, tab_val, tab_export = st.tabs(
        [
            "📈 Orbital Evolution",
            "📡 Passes & Eclipses",
            "📋 Ephemeris Table",
            "✅ Force & Validation Audit",
            "⬇️ Export CSV & OEM",
        ]
    )

    with tab_charts:
        plot_stride = max(1, len(df) // 1200)
        cdf = df.iloc[::plot_stride]
        c_left, c_right = st.columns(2)

        fig_alt = go.Figure(
            go.Scatter(
                x=cdf["epoch"],
                y=cdf["altitude_km"],
                mode="lines",
                line={"color": "#06b6d4", "width": 2},
                name="Altitude (km)",
            )
        )
        fig_alt.update_layout(
            title="Geodetic Altitude Profile vs. UTC Epoch",
            paper_bgcolor="#070e1d",
            plot_bgcolor="#070e1d",
            font={"color": "#cbd5e1"},
            height=310,
            margin={"l": 40, "r": 20, "t": 38, "b": 32},
            xaxis={"gridcolor": "#1e293b"},
            yaxis={"title": "Altitude (km)", "gridcolor": "#1e293b"},
        )
        c_left.plotly_chart(fig_alt, width="stretch")

        fig_sma = go.Figure(
            go.Scatter(
                x=cdf["epoch"],
                y=cdf["sma_km"],
                mode="lines",
                line={"color": "#f59e0b", "width": 2},
                name="SMA (km)",
            )
        )
        fig_sma.update_layout(
            title="Osculating Semi-Major Axis Evolution",
            paper_bgcolor="#070e1d",
            plot_bgcolor="#070e1d",
            font={"color": "#cbd5e1"},
            height=310,
            margin={"l": 40, "r": 20, "t": 38, "b": 32},
            xaxis={"gridcolor": "#1e293b"},
            yaxis={"title": "SMA (km)", "gridcolor": "#1e293b"},
        )
        c_right.plotly_chart(fig_sma, width="stretch")

    with tab_events:
        ev_l, ev_r = st.columns(2)
        ev_l.subheader(f"Ground-Station Passes ({gs_name})")
        if passes_df is not None and not passes_df.empty:
            _btm_ts = st.session_state.get("_global_ts_mode", "IST (UTC+05:30)")
            ev_l.dataframe(_apply_table_ts_mode(passes_df, _btm_ts), width="stretch", height=280)
        else:
            ev_l.info("No passes above elevation mask or pass analysis disabled.")

        ev_r.subheader("Earth Eclipse (Umbra) Windows")
        if eclipse_df is not None and not eclipse_df.empty:
            _btm_ts = st.session_state.get("_global_ts_mode", "IST (UTC+05:30)")
            ev_r.dataframe(_apply_table_ts_mode(eclipse_df, _btm_ts), width="stretch", height=280)
        else:
            ev_r.info("No umbra windows detected or eclipse analysis disabled.")

    with tab_table:
        _tbl_ts = st.session_state.get("_global_ts_mode", "IST (UTC+05:30)")
        st.dataframe(_apply_table_ts_mode(df, _tbl_ts), width="stretch", height=340)

    with tab_val:
        st.write(
            f"**Engine:** `{seg.metadata.get('propagation_engine')}` | "
            f"**Frame:** `{seg.coordinate_frame}` | "
            f"**Span:** `{seg.states[0].epoch}` → `{seg.states[-1].epoch}`"
        )
        if seg.metadata.get("integrator"):
            st.write(f"**ODE Integrator:** `{seg.metadata['integrator']}`")
        if seg.metadata.get("force_models"):
            st.write(
                "**Active Models & Events:** "
                f"`{', '.join(seg.metadata['force_models'])}`"
            )
        if ephemeris.warnings:
            for w_msg in ephemeris.warnings:
                st.warning(w_msg)
        if report.is_valid:
            st.success(
                f"Validation passed ({report.checked_states:,} states verified, "
                f"{len(report.warnings)} warnings)."
            )
        else:
            st.error(f"Validation detected {len(report.errors)} error(s).")

    with tab_export:
        d1, d2 = st.columns(2)
        _exp_ts = st.session_state.get("_global_ts_mode", "IST (UTC+05:30)")
        _exp_sfx = _ts_file_suffix(_exp_ts)
        _df_exp = _apply_table_ts_mode(df, _exp_ts)
        d1.download_button(
            f"⬇️ Download Complete Ephemeris + Elements ({_exp_sfx.upper()} .csv)",
            data=_df_exp.to_csv(index=False).encode("utf-8"),
            file_name=f"{seg.satellite_name}_ephemeris_{_exp_sfx}.csv",
            mime="text/csv",
            width="stretch",
        )
        d2.download_button(
            "⬇️ Download CCSDS OEM v2.0 (.oem)",
            data=oem_text.encode("utf-8"),
            file_name=f"{seg.satellite_name}_ephemeris.oem",
            mime="text/plain",
            width="stretch",
        )

render_orbit_determination_section()
render_one_year_decay_section()

render_live_tracker_panel()
