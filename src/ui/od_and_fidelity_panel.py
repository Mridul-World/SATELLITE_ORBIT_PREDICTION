"""Mission Orbit Visualizer, Ground-Track CSV, Orbit Determination & 1-Year Decay Suite."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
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


def _gcrf_to_wgs84_and_chennai(
    x_m: float, y_m: float, z_m: float, epoch_utc: str
) -> tuple[float, float, float, float, float]:
    """Convert GCRF (m) to WGS84 (lat, lon, alt_km) plus Chennai slant range and elevation."""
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

    gs_lat = math.radians(CHENNAI_LAT)
    gs_lon = math.radians(CHENNAI_LON)
    n_gs = a / math.sqrt(1.0 - e2 * (math.sin(gs_lat) ** 2))
    gs_x = (n_gs + CHENNAI_ALT_M) * math.cos(gs_lat) * math.cos(gs_lon)
    gs_y = (n_gs + CHENNAI_ALT_M) * math.cos(gs_lat) * math.sin(gs_lon)
    gs_z = (n_gs * (1.0 - e2) + CHENNAI_ALT_M) * math.sin(gs_lat)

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


def _compute_ground_track_dataframe(states: list[Any], sat_name: str) -> pd.DataFrame:
    """Convert GCRF states to WGS84 Lat, Lon, Altitude, Destination, and Chennai range."""
    t0 = datetime.fromisoformat(states[0].epoch.replace("Z", "+00:00"))
    rows: list[dict[str, Any]] = []

    use_orekit_frames = False
    try:
        from org.hipparchus.geometry.euclidean.threed import Vector3D as OrekitVec
        from org.orekit.bodies import GeodeticPoint, OneAxisEllipsoid
        from org.orekit.frames import FramesFactory, TopocentricFrame
        from org.orekit.time import AbsoluteDate, TimeScalesFactory
        from org.orekit.utils import Constants, IERSConventions

        utc = TimeScalesFactory.getUTC()
        gcrf = FramesFactory.getGCRF()
        itrf = FramesFactory.getITRF(IERSConventions.IERS_2010, True)
        earth = OneAxisEllipsoid(
            Constants.WGS84_EARTH_EQUATORIAL_RADIUS,
            Constants.WGS84_EARTH_FLATTENING,
            itrf,
        )
        chennai_pt = GeodeticPoint(
            math.radians(CHENNAI_LAT), math.radians(CHENNAI_LON), CHENNAI_ALT_M
        )
        chennai_topo = TopocentricFrame(earth, chennai_pt, "CHENNAI-GS1")
        use_orekit_frames = True
    except ImportError:
        use_orekit_frames = False

    for idx, state in enumerate(states):
        epoch_str = state.epoch
        dt_now = datetime.fromisoformat(epoch_str.replace("Z", "+00:00"))
        elapsed_hr = (dt_now - t0).total_seconds() / 3600.0
        px, py, pz = (
            float(state.position_m.x),
            float(state.position_m.y),
            float(state.position_m.z),
        )
        vx, vy, vz = (
            float(state.velocity_m_s.x),
            float(state.velocity_m_s.y),
            float(state.velocity_m_s.z),
        )

        if use_orekit_frames:
            date = AbsoluteDate(epoch_str.replace("Z", ""), utc)
            pos_gcrf = OrekitVec(px, py, pz)
            pos_itrf = gcrf.getTransformTo(itrf, date).transformPosition(pos_gcrf)
            geo = earth.transform(pos_itrf, itrf, date)
            lat_deg = math.degrees(float(geo.getLatitude()))
            lon_deg = math.degrees(float(geo.getLongitude()))
            alt_km = float(geo.getAltitude()) / 1000.0
            el_deg = math.degrees(
                float(chennai_topo.getElevation(pos_itrf, itrf, date))
            )
            rng_km = float(chennai_topo.getRange(pos_itrf, itrf, date)) / 1000.0
        else:
            lat_deg, lon_deg, alt_km, rng_km, el_deg = _gcrf_to_wgs84_and_chennai(
                px, py, pz, epoch_str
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
                "Chennai Slant Range (km)": round(rng_km, 1),
                "Chennai Elevation (deg)": round(el_deg, 2),
                "X_GCRF (km)": round(px / 1000.0, 3),
                "Y_GCRF (km)": round(py / 1000.0, 3),
                "Z_GCRF (km)": round(pz / 1000.0, 3),
                "Vx_GCRF (km/s)": round(vx / 1000.0, 5),
                "Vy_GCRF (km/s)": round(vy / 1000.0, 5),
                "Vz_GCRF (km/s)": round(vz / 1000.0, 5),
            }
        )

    return pd.DataFrame(rows)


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
    """Run a clean Orekit numerical propagation for the selected preset in Tab 1."""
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
    """Build animated 2D world ground track with moving satellite marker and Chennai station."""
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
                lon=[CHENNAI_LON],
                lat=[CHENNAI_LAT],
                mode="markers+text",
                name="Chennai / Thaiyur GS",
                text=["CHENNAI-GS1"],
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


def render_orbit_determination_section() -> None:
    """Render 4-tab Interactive Moving Orbit, Ground-Track CSV, OD & 1-Yr Decay UI."""
    st.divider()
    st.header("Interactive Moving Orbit, Ground-Track CSV & Astrodynamics Suite")

    tab_orbit, tab_csv, tab_od, tab_decay = st.tabs(
        [
            "🛰️ Interactive Moving Orbit (3D + Ground Track)",
            "📍 Exact Lat / Lon / Destination & CSV Export",
            "🎯 Batch-LS Orbit Determination",
            "📉 1-Year Orbital Decay & Lifetime",
        ]
    )

    with tab_orbit:
        c_src, c_dur, c_step, c_btn = st.columns([1.4, 0.8, 0.8, 1.0])
        preset_choice = c_src.selectbox(
            "Orbit Trajectory Source",
            [
                "Use Active Sidebar Propagation (if run)",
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
                "Run any orbit in Tab 1 or the sidebar first to populate the ground-track table."
            )
        else:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Total Ephemeris Points", f"{len(df_gt):,}")
            m2.metric(
                "Final Latitude / Longitude",
                f"{df_gt['Latitude (deg)'].iloc[-1]:.3f}°, {df_gt['Longitude (deg)'].iloc[-1]:.3f}°",
            )
            m3.metric("Final Altitude", f"{df_gt['Altitude (km)'].iloc[-1]:,.2f} km")
            m4.metric(
                "Final Ground Destination",
                df_gt["Destination / Overflight Region"].iloc[-1],
            )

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
    """Render Batch Least-Squares Orbit Determination workbench inside Tab 3."""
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
                    rows = [
                        r.strip().split(",")
                        for r in custom_csv.strip().splitlines()
                        if r.strip()
                    ]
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
                est_vel_err = float(
                    np.linalg.norm(np.array(od_res.estimated_velocity_m_s) - true_v0)
                )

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
        v = np.array(
            [state.velocity_m_s.x, state.velocity_m_s.y, state.velocity_m_s.z],
            dtype=float,
        )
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
    """Render 1-Year Orbital Decay & Lifetime Forecast workbench inside Tab 4."""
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
    """Backward-compatible entry point (now rendered inside Tab 4 of the unified suite)."""
