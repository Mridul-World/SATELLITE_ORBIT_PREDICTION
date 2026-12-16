"""Validation tests for the Orekit TLE propagation engine."""

import pytest

from src.input_handlers.models import SatelliteInput
from src.propagation.tle_propagator import propagate_tle


def make_satellite(line1=None, line2=None):
    return SatelliteInput(
        satellite_name="TEST-TLE",
        source_format="tle",
        tle_line1=line1,
        tle_line2=line2,
    )


@pytest.mark.parametrize(
    ("duration_s", "step_s"),
    [
        (0.0, 60.0),
        (-60.0, 60.0),
        (600.0, 0.0),
        (600.0, -1.0),
    ],
)
def test_rejects_invalid_propagation_configuration(duration_s, step_s):
    with pytest.raises(ValueError):
        propagate_tle(
            make_satellite(),
            duration_s=duration_s,
            step_s=step_s,
        )


def test_rejects_missing_tle_lines():
    with pytest.raises(ValueError, match="both TLE lines"):
        propagate_tle(make_satellite(), duration_s=600.0)


def test_rejects_invalid_tle_line_identifiers():
    satellite = make_satellite(
        line1="2 " + "0" * 67,
        line2="1 " + "0" * 67,
    )

    with pytest.raises(ValueError, match="line identifiers"):
        propagate_tle(satellite, duration_s=600.0)


def test_rejects_tle_lines_with_wrong_length():
    satellite = make_satellite(
        line1="1 " + "0" * 20,
        line2="2 " + "0" * 20,
    )

    with pytest.raises(ValueError, match="69 characters"):
        propagate_tle(satellite, duration_s=600.0)


def test_real_tle_final_epoch_matches_requested_duration():
    from datetime import datetime
    from pathlib import Path

    from src.input_handlers.readers import read_tle

    tle_path = Path("data/tle/iss.tle")
    if not tle_path.exists():
        pytest.skip("ISS TLE sample file is not available.")

    satellite = read_tle(tle_path)
    result = propagate_tle(
        satellite,
        duration_s=600.0,
        step_s=60.0,
    )

    states = result.segments[0].states
    initial = datetime.fromisoformat(
        states[0].epoch[:-1] + "+00:00"
        if states[0].epoch.endswith("Z")
        else states[0].epoch
    )
    final = datetime.fromisoformat(
        states[-1].epoch[:-1] + "+00:00"
        if states[-1].epoch.endswith("Z")
        else states[-1].epoch
    )

    assert (final - initial).total_seconds() == pytest.approx(600.0)
    assert len(states) == 11
