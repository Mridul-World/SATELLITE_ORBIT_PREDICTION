"""Tests for the Orekit Cartesian numerical propagation engine."""

import math

import pytest

from src.input_handlers.models import SatelliteInput, Vector3D
from src.propagation.numerical_propagator import propagate_cartesian


@pytest.fixture
def satellite():
    return SatelliteInput(
        satellite_name="TEST-SATELLITE",
        epoch="2025-01-01T12:00:00Z",
        coordinate_frame="GCRF",
        position_m=Vector3D(x=7000000.0, y=0.0, z=0.0),
        velocity_m_s=Vector3D(x=0.0, y=7500.0, z=0.0),
        source_format="manual",
    )


def test_cartesian_propagation_returns_ephemeris(satellite):
    result = propagate_cartesian(
        satellite=satellite,
        duration_s=600.0,
        step_s=60.0,
        mass_kg=1000.0,
    )

    assert result.source_format == "orekit-numerical"
    assert len(result.segments) == 1

    segment = result.segments[0]

    assert segment.satellite_name == "TEST-SATELLITE"
    assert segment.coordinate_frame == "GCRF"
    assert segment.time_system == "UTC"
    assert len(segment.states) == 11


def test_propagation_has_correct_initial_and_final_epochs(satellite):
    result = propagate_cartesian(satellite, duration_s=600.0, step_s=60.0)
    states = result.segments[0].states

    assert states[0].epoch == "2025-01-01T12:00:00.000000Z"
    assert states[-1].epoch == "2025-01-01T12:10:00.000000Z"


def test_propagation_states_contain_finite_values(satellite):
    result = propagate_cartesian(satellite, duration_s=600.0, step_s=60.0)

    for state in result.segments[0].states:
        values = [
            state.position_m.x,
            state.position_m.y,
            state.position_m.z,
            state.velocity_m_s.x,
            state.velocity_m_s.y,
            state.velocity_m_s.z,
        ]
        assert all(math.isfinite(value) for value in values)


def test_propagation_metadata_identifies_force_model(satellite):
    result = propagate_cartesian(satellite, duration_s=600.0)
    metadata = result.segments[0].metadata

    assert metadata["propagation_engine"] == "Orekit NumericalPropagator"
    assert metadata["force_models"] == ["NewtonianAttraction"]
    assert metadata["integrator_step_s"] == 60.0


@pytest.mark.parametrize(
    ("duration_s", "step_s", "mass_kg"),
    [
        (0.0, 60.0, 1000.0),
        (-10.0, 60.0, 1000.0),
        (600.0, 0.0, 1000.0),
        (600.0, -1.0, 1000.0),
        (600.0, 60.0, 0.0),
        (600.0, 60.0, -100.0),
    ],
)
def test_propagation_rejects_invalid_configuration(
    satellite, duration_s, step_s, mass_kg
):
    with pytest.raises(ValueError):
        propagate_cartesian(
            satellite,
            duration_s=duration_s,
            step_s=step_s,
            mass_kg=mass_kg,
        )


def test_propagation_rejects_timezone_naive_epoch(satellite):
    satellite.epoch = "2025-01-01T12:00:00"

    with pytest.raises(ValueError, match="timezone"):
        propagate_cartesian(satellite, duration_s=600.0)


def test_propagation_rejects_missing_cartesian_state(satellite):
    satellite.position_m = None

    with pytest.raises(ValueError, match="position_m"):
        propagate_cartesian(satellite, duration_s=600.0)
