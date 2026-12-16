"""Unit & integration tests for v2.0 Mission Analysis Suite."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from src.input_handlers.models import SatelliteInput, Vector3D
from src.orbit.mission_v2 import (
    build_hohmann_maneuver_schedule,
    compute_hohmann_transfer,
    compute_sensor_swath,
    estimate_pass_slant_and_doppler,
    screen_conjunction,
    simulate_two_burn_transfer_orekit,
)
from src.propagation.numerical_propagator import propagate_orekit_numerical


def test_hohmann_transfer_leo_to_geo_with_plane_change() -> None:
    """Verify Hohmann + combined plane-change delta-V and propellant math."""
    plan = compute_hohmann_transfer(
        initial_alt_km=400.0,
        target_alt_km=35786.0,
        delta_inc_deg=28.5,
        initial_mass_kg=1000.0,
        isp_s=310.0,
    )
    assert plan.is_raising is True
    assert plan.dv1_m_s == pytest.approx(2397.47, abs=1.0)
    assert plan.dv2_m_s == pytest.approx(1824.06, abs=1.0)
    assert plan.total_dv_m_s == pytest.approx(4221.54, abs=1.5)
    assert 5.2 < plan.transfer_time_s / 3600.0 < 5.35
    assert 700.0 < plan.propellant_mass_kg < 760.0
    assert plan.final_mass_kg == pytest.approx(
        1000.0 - plan.propellant_mass_kg, abs=1e-6
    )

    burns = build_hohmann_maneuver_schedule(plan, burn1_delay_s=300.0)
    assert len(burns) == 2
    assert burns[0]["trigger_s"] == pytest.approx(300.0)
    assert burns[1]["trigger_s"] == pytest.approx(300.0 + plan.transfer_time_s)


def test_simulate_two_burn_transfer_orekit_raises_orbit() -> None:
    """Verify 3-leg Orekit Hohmann propagation raises orbit from 400 km to ~800 km."""
    plan = compute_hohmann_transfer(
        initial_alt_km=400.0,
        target_alt_km=800.0,
        delta_inc_deg=0.0,
        initial_mass_kg=500.0,
        isp_s=300.0,
    )
    series = simulate_two_burn_transfer_orekit(
        plan=plan,
        epoch_utc="2026-12-16T00:00:00Z",
        inclination_deg=51.6,
        burn1_delay_s=300.0,
        post_burn_coast_s=1800.0,
        step_s=60.0,
    )
    states = series.segments[0].states
    assert len(states) > 30
    r0_km = (
        states[0].position_m.x ** 2
        + states[0].position_m.y ** 2
        + states[0].position_m.z ** 2
    ) ** 0.5 / 1000.0
    rf_km = (
        states[-1].position_m.x ** 2
        + states[-1].position_m.y ** 2
        + states[-1].position_m.z ** 2
    ) ** 0.5 / 1000.0
    assert (r0_km - 6378.137) == pytest.approx(400.0, abs=5.0)
    assert (rf_km - 6378.137) == pytest.approx(800.0, abs=25.0)


def test_screen_conjunction_refines_tca_and_miss_distance() -> None:
    """Verify golden-section TCA refinement between two LEO orbits."""
    sat1 = SatelliteInput(
        satellite_name="PRIMARY-LEO",
        epoch="2026-12-16T00:00:00Z",
        coordinate_frame="GCRF",
        position_m=Vector3D(x=6878137.0, y=0.0, z=0.0),
        velocity_m_s=Vector3D(x=0.0, y=7612.6, z=0.0),
        source_format="manual",
    )
    # Slightly phase-shifted / inclined secondary orbit creating a close approach
    sat2 = SatelliteInput(
        satellite_name="SECONDARY-OBJ",
        epoch="2026-12-16T00:00:00Z",
        coordinate_frame="GCRF",
        position_m=Vector3D(x=6878137.0, y=15000.0, z=2000.0),
        velocity_m_s=Vector3D(x=0.0, y=7610.0, z=120.0),
        source_format="manual",
    )
    res1 = propagate_orekit_numerical(sat1, duration_s=5400.0, step_s=60.0)
    res2 = propagate_orekit_numerical(sat2, duration_s=5400.0, step_s=60.0)
    st1 = res1.segments[0].states
    st2 = res2.segments[0].states
    ep1 = [
        datetime.fromisoformat(s.epoch.replace("Z", "+00:00")).astimezone(timezone.utc)
        for s in st1
    ]
    ep2 = [
        datetime.fromisoformat(s.epoch.replace("Z", "+00:00")).astimezone(timezone.utc)
        for s in st2
    ]

    conj = screen_conjunction(
        primary_states=st1,
        primary_epochs=ep1,
        primary_frame="GCRF",
        secondary_states=st2,
        secondary_epochs=ep2,
        secondary_frame="GCRF",
        primary_name="PRIMARY-LEO",
        secondary_name="SECONDARY-OBJ",
        num_samples=180,
    )
    assert conj.min_range_km < 20.0
    assert "ADVISORY" in conj.risk_level or "WARNING" in conj.risk_level
    assert len(conj.sample_ranges_km) == 181


def test_sensor_swath_and_rf_link_geometry() -> None:
    """Verify nadir sensor swath width, horizon clamping, and Doppler shift."""
    swath = compute_sensor_swath(altitude_km=500.0, half_cone_deg=15.0)
    assert swath.swath_width_km == pytest.approx(270.4, abs=2.0)
    assert swath.slant_range_edge_km > 500.0
    assert swath.horizon_distance_km > 2500.0

    # Excess half-cone clamps cleanly to Earth horizon angle
    wide = compute_sensor_swath(altitude_km=500.0, half_cone_deg=89.0)
    assert wide.half_cone_deg == pytest.approx(wide.max_half_cone_deg, abs=1e-6)

    slant_km, doppler_khz = estimate_pass_slant_and_doppler(
        altitude_km=500.0, max_elevation_deg=45.0, carrier_freq_ghz=2.2
    )
    assert 680.0 < slant_km < 710.0
    assert 30.0 < doppler_khz < 45.0
