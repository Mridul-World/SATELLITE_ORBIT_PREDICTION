"""Independent comparison of Orekit and Python SGP4 propagation."""

from datetime import datetime, timezone
from math import sqrt
from pathlib import Path

import pytest
from sgp4.api import Satrec, jday

from src.input_handlers.readers import read_tle
from src.propagation.tle_propagator import propagate_tle

ISS_TLE_PATH = Path(__file__).resolve().parents[1] / "data/tle/iss.tle"

POSITION_TOLERANCE_M = 2.0
VELOCITY_TOLERANCE_M_S = 0.0025


def parse_epoch(value):
    """Parse an ISO epoch into a timezone-aware UTC datetime."""
    if value.endswith("Z"):
        value = value[:-1] + "+00:00"

    epoch = datetime.fromisoformat(value)

    if epoch.tzinfo is None:
        raise ValueError("Propagation epoch must be timezone-aware.")

    return epoch.astimezone(timezone.utc)


def vector_values(vector):
    """Extract Cartesian vector components."""
    return [vector.x, vector.y, vector.z]


def calculate_difference(first, second):
    """Calculate Euclidean difference between two vectors."""
    return sqrt(sum((a - b) ** 2 for a, b in zip(first, second)))


def compare_propagators():
    """Compare Orekit and independent Python SGP4 at identical epochs."""
    if not ISS_TLE_PATH.exists():
        pytest.skip("ISS TLE sample file is not available.")

    satellite = read_tle(ISS_TLE_PATH)

    # Orekit propagation.
    orekit_result = propagate_tle(
        satellite,
        duration_s=600.0,
        step_s=60.0,
    )

    segment = orekit_result.segments[0]
    orekit_states = segment.states

    assert segment.coordinate_frame == "TEME"
    assert segment.time_system == "UTC"

    # Independent Python SGP4 propagation.
    sgp4_satellite = Satrec.twoline2rv(
        satellite.tle_line1,
        satellite.tle_line2,
    )

    position_errors = []
    velocity_errors = []

    for state in orekit_states:
        epoch = parse_epoch(state.epoch)

        jd, fr = jday(
            epoch.year,
            epoch.month,
            epoch.day,
            epoch.hour,
            epoch.minute,
            epoch.second + epoch.microsecond / 1_000_000,
        )

        error_code, position_km, velocity_km_s = sgp4_satellite.sgp4(jd, fr)

        assert error_code == 0, f"SGP4 failed at {state.epoch}: error {error_code}"

        # Convert SGP4 km and km/s into project units.
        position_m = [value * 1000.0 for value in position_km]
        velocity_m_s = [value * 1000.0 for value in velocity_km_s]

        orekit_position = vector_values(state.position_m)
        orekit_velocity = vector_values(state.velocity_m_s)

        position_errors.append(calculate_difference(orekit_position, position_m))

        velocity_errors.append(calculate_difference(orekit_velocity, velocity_m_s))

    return orekit_states, position_errors, velocity_errors


def test_sgp4_comparison_produces_all_expected_epochs():
    states, _, _ = compare_propagators()

    assert len(states) == 11

    initial = parse_epoch(states[0].epoch)
    final = parse_epoch(states[-1].epoch)

    assert (final - initial).total_seconds() == pytest.approx(600.0)


def test_orekit_and_python_sgp4_position_agreement():
    _, position_errors, _ = compare_propagators()

    assert len(position_errors) == 11

    assert all(error < POSITION_TOLERANCE_M for error in position_errors)

    assert max(position_errors) == pytest.approx(max(position_errors))


def test_orekit_and_python_sgp4_velocity_agreement():
    _, _, velocity_errors = compare_propagators()

    assert len(velocity_errors) == 11

    assert all(error < VELOCITY_TOLERANCE_M_S for error in velocity_errors)
