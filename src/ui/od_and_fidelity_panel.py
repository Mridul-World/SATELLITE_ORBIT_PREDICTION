"""Streamlit UI Panel for 50x50 Ultra-High-Accuracy Mode & Batch-LS Orbit Determination."""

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
