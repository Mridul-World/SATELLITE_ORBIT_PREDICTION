from __future__ import annotations

import math
import platform
import sys
import traceback

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.input_handlers.models import SatelliteInput, Vector3D
from src.propagation.numerical_propagator import propagate_cartesian
from src.propagation.tle_propagator import propagate_tle
from src.validation.ephemeris_validator import validate_ephemeris

st.set_page_config(
    page_title="Satellite Orbit Prediction",
    page_icon="🛰️",
    layout="wide",
)

st.title("🛰️ Satellite Orbit Prediction")
st.caption("Orbit input · Propagation engine · Ephemeris results")

with st.expander("System information"):
    col1, col2 = st.columns(2)
    col1.metric("Python", platform.python_version())
    col2.metric("Platform", platform.system())
    st.code(sys.executable)

st.divider()

engine = st.radio(
    "Select propagation engine",
    ["Orekit Numerical", "SGP4 (TLE)"],
    horizontal=True,
)

if engine == "Orekit Numerical":
    st.info(
        "Input must be a Cartesian position and velocity in the GCRF frame. "
        "The current numerical model includes central Newtonian Earth gravity "
        "only; it does not yet include drag, Earth's non-spherical gravity, "
        "or third-body perturbations."
    )
else:
    st.info(
        "SGP4 requires a valid two-line element set (TLE). "
        "Long-range forecasts from a TLE can have substantial uncertainty, "
        "especially when the TLE is old."
    )

with st.form("propagation_form"):
    st.subheader("Orbit input")

    if engine == "SGP4 (TLE)":
        tle_text = st.text_area(
            "Paste TLE data",
            height=150,
            placeholder=("ISS (ZARYA)\n1 25544U ...\n2 25544 ..."),
            help="Paste the satellite name (optional) followed by TLE line 1 and line 2.",
        )
    else:
        satellite_name = st.text_input(
            "Satellite name",
            value="My satellite",
        )
        epoch = st.text_input(
            "Initial epoch (ISO 8601 with timezone)",
            value="",
            placeholder="2026-12-15T00:00:00Z",
        )

        st.caption("Position in GCRF, metres (m)")
        px, py, pz = st.columns(3)
        with px:
            position_x = st.number_input("X position (m)", value=0.0)
        with py:
            position_y = st.number_input("Y position (m)", value=0.0)
        with pz:
            position_z = st.number_input("Z position (m)", value=0.0)

        st.caption("Velocity in GCRF, metres per second (m/s)")
        vx, vy, vz = st.columns(3)
        with vx:
            velocity_x = st.number_input("X velocity (m/s)", value=0.0)
        with vy:
            velocity_y = st.number_input("Y velocity (m/s)", value=0.0)
        with vz:
            velocity_z = st.number_input("Z velocity (m/s)", value=0.0)

    st.subheader("Propagation settings")
    settings1, settings2 = st.columns(2)

    with settings1:
        duration_days = st.number_input(
            "Propagation duration (days)",
            min_value=0.01,
            max_value=365.0,
            value=30.0,
            step=1.0,
        )

    with settings2:
        step_seconds = st.number_input(
            "Output / integration step (seconds)",
            min_value=1.0,
            max_value=3600.0,
            value=60.0,
            step=10.0,
        )

    submitted = st.form_submit_button(
        "🚀 Run orbit propagation",
        type="primary",
        use_container_width=True,
    )


if submitted:
    try:
        duration_seconds = duration_days * 86400.0

        if not math.isfinite(duration_seconds) or duration_seconds <= 0:
            raise ValueError("Propagation duration must be positive.")

        if not math.isfinite(step_seconds) or step_seconds <= 0:
            raise ValueError("Propagation step must be positive.")

        with st.spinner("Preparing input and propagating orbit..."):
            if engine == "SGP4 (TLE)":
                lines = [line.strip() for line in tle_text.splitlines() if line.strip()]

                line1 = next(
                    (line for line in lines if line.startswith("1 ")),
                    None,
                )
                line2 = next(
                    (line for line in lines if line.startswith("2 ")),
                    None,
                )

                if not line1 or not line2:
                    raise ValueError(
                        "Could not find both TLE lines. "
                        "Paste a valid line 1 and line 2."
                    )

                if len(line1) != 69 or len(line2) != 69:
                    raise ValueError(
                        "Each TLE line must contain exactly 69 characters. "
                        "Check that the TLE was copied completely."
                    )

                name = next(
                    (line for line in lines if not line.startswith(("1 ", "2 "))),
                    "Unknown satellite",
                )

                satellite = SatelliteInput(
                    satellite_name=name,
                    source_format="tle",
                    coordinate_frame="TEME",
                    tle_line1=line1,
                    tle_line2=line2,
                )

                ephemeris = propagate_tle(
                    satellite,
                    duration_s=duration_seconds,
                    step_s=step_seconds,
                )

            else:
                if not epoch.strip():
                    raise ValueError("Please enter the initial epoch.")

                satellite = SatelliteInput(
                    satellite_name=satellite_name.strip() or "Satellite",
                    epoch=epoch.strip(),
                    time_scale="UTC",
                    coordinate_frame="GCRF",
                    position_m=Vector3D(
                        x=position_x,
                        y=position_y,
                        z=position_z,
                    ),
                    velocity_m_s=Vector3D(
                        x=velocity_x,
                        y=velocity_y,
                        z=velocity_z,
                    ),
                    source_format="manual",
                )

                ephemeris = propagate_cartesian(
                    satellite,
                    duration_s=duration_seconds,
                    step_s=step_seconds,
                )

            report = validate_ephemeris(ephemeris)

        st.session_state["orbit_ephemeris"] = ephemeris
        st.session_state["orbit_report"] = report
        st.session_state["orbit_engine"] = engine

    except Exception as exc:  # noqa: BLE001
        st.error(f"Propagation failed: {exc}")
        with st.expander("Technical error details"):
            st.code(traceback.format_exc())


if "orbit_ephemeris" in st.session_state:
    ephemeris = st.session_state["orbit_ephemeris"]
    report = st.session_state["orbit_report"]
    result_engine = st.session_state["orbit_engine"]

    st.divider()
    st.header("Propagation results")
    st.write(f"**Engine:** {result_engine}")

    rows = []
    for segment in ephemeris.segments:
        for state in segment.states:
            rows.append(
                {
                    "epoch": state.epoch,
                    "x_m": state.position_m.x,
                    "y_m": state.position_m.y,
                    "z_m": state.position_m.z,
                    "vx_m_s": state.velocity_m_s.x,
                    "vy_m_s": state.velocity_m_s.y,
                    "vz_m_s": state.velocity_m_s.z,
                    "frame": segment.coordinate_frame or "Not specified",
                }
            )

    if not rows:
        st.error("The propagation returned no ephemeris states.")
    else:
        df = pd.DataFrame(rows)

        first_epoch = df.iloc[0]["epoch"]
        last_epoch = df.iloc[-1]["epoch"]

        metric1, metric2, metric3 = st.columns(3)
        metric1.metric("Generated states", f"{len(df):,}")
        metric2.metric("Validation errors", len(report.errors))
        metric3.metric("Validation warnings", len(report.warnings))

        st.write(f"**Start epoch:** {first_epoch}")
        st.write(f"**End epoch:** {last_epoch}")

        if report.is_valid:
            st.success("Ephemeris validation passed.")
        else:
            st.error("Ephemeris validation found errors.")

        st.write(
            f"Validation checked {report.checked_segments} segment(s) "
            f"and {report.checked_states} state(s)."
        )

        if report.errors:
            st.subheader("Validation errors")
            for issue in report.errors:
                st.error(f"{issue.code}: {issue.message}")

        if report.warnings:
            st.subheader("Validation warnings")
            for issue in report.warnings:
                st.warning(f"{issue.code}: {issue.message}")

        st.subheader("3D orbit trajectory")

        # Limit plotted points for browser performance; CSV retains all states.
        stride = max(1, len(df) // 1500)
        plot_df = df.iloc[::stride]

        figure = go.Figure(
            data=[
                go.Scatter3d(
                    x=plot_df["x_m"],
                    y=plot_df["y_m"],
                    z=plot_df["z_m"],
                    mode="lines",
                    name="Satellite trajectory",
                )
            ]
        )
        figure.update_layout(
            scene={
                "xaxis_title": "X (m)",
                "yaxis_title": "Y (m)",
                "zaxis_title": "Z (m)",
                "aspectmode": "data",
            },
            height=650,
            margin={"l": 0, "r": 0, "t": 30, "b": 0},
        )
        st.plotly_chart(figure, use_container_width=True)

        st.subheader("Ephemeris data")
        st.dataframe(df.head(200), use_container_width=True)

        csv_data = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download complete ephemeris (CSV)",
            data=csv_data,
            file_name="satellite_ephemeris.csv",
            mime="text/csv",
            use_container_width=True,
        )

        if ephemeris.warnings:
            st.subheader("Propagation warnings")
            for warning in ephemeris.warnings:
                st.warning(str(warning))

        st.caption(
            "The CSV contains all generated states. The table shows the first "
            "200 states, and the 3D plot may be downsampled for display. "
            "Validation checks data consistency and physical plausibility; "
            "it does not prove that a one-month prediction matches the "
            "satellite's actual future orbit."
        )
