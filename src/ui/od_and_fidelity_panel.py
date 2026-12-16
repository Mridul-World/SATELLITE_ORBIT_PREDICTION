"""Streamlit UI Panel for 50x50 Mode, Batch-LS Orbit Determination & 1-Year Decay Forecast."""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.input_handlers.models import SatelliteInput, Vector3D
from src.orbit.orbit_determination import (
    PositionObservation,
    run_batch_ls_orbit_determination,
)
from src.propagation import numerical_propagator as num_mod

MU_EARTH = 3.986004418e14
RE_WGS84 = 6378137.0
YEAR_SECONDS = 365.25 * 86400.0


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
            if st.session_state.get("ultra_high_accuracy_mode", False):
                cfg_cls = num_mod.OrekitPropagatorConfig
                if hasattr(cfg_cls, "high_accuracy"):
                    config = cfg_cls.high_accuracy()
            return orig_fn(
                satellite, duration_s=duration_s, step_s=step_s, config=config
            )

        _wrapped_propagate._ultra_wrapped = True  # type: ignore[attr-defined]
        num_mod.propagate_orekit_numerical = _wrapped_propagate


def render_orbit_determination_section() -> None:
    """Render interactive Batch Least-Squares Orbit Determination workbench."""
    st.divider()
    st.header("Orbit Determination (Orekit Batch Least-Squares)")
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
                            epoch_utc=st.epoch,
                            position_m=(
                                st.position_m.x + float(rng.normal(0.0, sigma_m)),
                                st.position_m.y + float(rng.normal(0.0, sigma_m)),
                                st.position_m.z + float(rng.normal(0.0, sigma_m)),
                            ),
                            sigma_m=sigma_m,
                        )
                        for st in truth_ephem.segments[0].states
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
    for st in states:
        r = np.array([st.position_m.x, st.position_m.y, st.position_m.z], dtype=float)
        v = np.array(
            [st.velocity_m_s.x, st.velocity_m_s.y, st.velocity_m_s.z], dtype=float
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


def render_one_year_decay_section() -> None:
    """Render interactive 1-Year Orbital Decay & Lifetime Forecast workbench (Orekit DSST)."""
    st.divider()
    st.header("1-Year Orbital Decay & Lifetime Forecast (Orekit DSST + NRLMSISE-00)")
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
