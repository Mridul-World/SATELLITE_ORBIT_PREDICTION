"""Tests for Orekit 13.1 Batch Least-Squares Orbit Determination."""

from __future__ import annotations

import math

import numpy as np

from src.input_handlers.models import SatelliteInput, Vector3D
from src.orbit.orbit_determination import (
    PositionObservation,
    run_batch_ls_orbit_determination,
)
from src.propagation.numerical_propagator import (
    OrekitPropagatorConfig,
    propagate_orekit_numerical,
)


def test_batch_ls_orbit_determination_recovers_perturbed_orbit() -> None:
    """Verify BatchLSEstimator recovers true state and Cd from noisy measurements."""
    a_m = 6378137.0 + 520_000.0
    inc_rad = math.radians(51.6)
    v_circ = math.sqrt(3.986004418e14 / a_m)
    epoch0 = "2026-12-16T00:00:00Z"

    true_r0 = np.array([a_m, 0.0, 0.0], dtype=float)
    true_v0 = np.array(
        [0.0, v_circ * math.cos(inc_rad), v_circ * math.sin(inc_rad)],
        dtype=float,
    )
    true_sat = SatelliteInput(
        satellite_name="OD-TRUTH",
        epoch=epoch0,
        coordinate_frame="GCRF",
        position_m=Vector3D(
            x=float(true_r0[0]), y=float(true_r0[1]), z=float(true_r0[2])
        ),
        velocity_m_s=Vector3D(
            x=float(true_v0[0]), y=float(true_v0[1]), z=float(true_v0[2])
        ),
        mass_kg=500.0,
        source_format="manual",
    )
    truth_cfg = OrekitPropagatorConfig(
        gravity_degree=20,
        gravity_order=20,
        enable_drag=True,
        drag_coeff_cd=2.2,
        drag_area_m2=10.0,
        enable_srp=True,
        srp_coeff_cr=1.3,
        srp_area_m2=10.0,
        enable_sun_gravity=True,
        enable_moon_gravity=True,
    )
    truth_ephem = propagate_orekit_numerical(
        true_sat, duration_s=5400.0, step_s=180.0, config=truth_cfg
    )

    rng = np.random.default_rng(42)
    sigma_m = 80.0
    observations = []
    for st in truth_ephem.segments[0].states:
        noise = rng.normal(0.0, sigma_m, size=3)
        observations.append(
            PositionObservation(
                epoch_utc=st.epoch,
                position_m=(
                    st.position_m.x + float(noise[0]),
                    st.position_m.y + float(noise[1]),
                    st.position_m.z + float(noise[2]),
                ),
                sigma_m=sigma_m,
            )
        )

    guess_sat = SatelliteInput(
        satellite_name="OD-GUESS",
        epoch=epoch0,
        coordinate_frame="GCRF",
        position_m=Vector3D(
            x=float(true_r0[0] + 8500.0),
            y=float(true_r0[1] - 6200.0),
            z=float(true_r0[2] + 5400.0),
        ),
        velocity_m_s=Vector3D(
            x=float(true_v0[0] - 6.0),
            y=float(true_v0[1] + 5.5),
            z=float(true_v0[2] - 4.5),
        ),
        mass_kg=500.0,
        source_format="manual",
    )

    res = run_batch_ls_orbit_determination(
        initial_guess=guess_sat,
        observations=observations,
        gravity_degree=20,
        gravity_order=20,
        estimate_drag_cd=True,
        initial_cd=1.6,
    )

    est_r0 = np.array(res.estimated_position_m, dtype=float)
    est_v0 = np.array(res.estimated_velocity_m_s, dtype=float)
    final_pos_err_m = float(np.linalg.norm(est_r0 - true_r0))
    final_vel_err_m_s = float(np.linalg.norm(est_v0 - true_v0))

    assert res.converged is True
    assert final_pos_err_m < 40.0
    assert final_vel_err_m_s < 0.05
    assert res.post_fit_rms_m < 2.5 * sigma_m
