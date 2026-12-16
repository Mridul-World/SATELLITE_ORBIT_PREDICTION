import pytest

from src.input_handlers.models import (
    EphemerisSegment,
    EphemerisSeries,
    EphemerisState,
    Vector3D,
)
from src.validation import validate_ephemeris
from src.validation.time_validator import parse_epoch


def make_state(
    epoch="2026-01-01T00:00:00",
    position=(7_000_000.0, 0.0, 0.0),
    velocity=(0.0, 7_500.0, 0.0),
):
    return EphemerisState(
        epoch=epoch,
        position_m=Vector3D(
            x=position[0],
            y=position[1],
            z=position[2],
        ),
        velocity_m_s=Vector3D(
            x=velocity[0],
            y=velocity[1],
            z=velocity[2],
        ),
    )


def make_series(states):
    return EphemerisSeries(
        source_format="test",
        segments=[
            EphemerisSegment(
                satellite_name="TEST-SAT",
                states=states,
            )
        ],
    )


def test_valid_ephemeris_passes():
    series = make_series(
        [
            make_state("2026-01-01T00:00:00"),
            make_state("2026-01-01T00:01:00"),
        ]
    )

    report = validate_ephemeris(series)

    assert report.is_valid is True
    assert report.checked_segments == 1
    assert report.checked_states == 2
    assert report.errors == []


def test_duplicate_epochs_are_detected():
    series = make_series(
        [
            make_state("2026-01-01T00:00:00"),
            make_state("2026-01-01T00:00:00"),
        ]
    )

    report = validate_ephemeris(series)

    assert report.is_valid is False
    assert any(issue.code == "DUPLICATE_EPOCH" for issue in report.errors)


def test_out_of_order_epochs_are_detected():
    series = make_series(
        [
            make_state("2026-01-01T00:02:00"),
            make_state("2026-01-01T00:01:00"),
        ]
    )

    report = validate_ephemeris(series)

    assert report.is_valid is False
    assert any(issue.code == "OUT_OF_ORDER_EPOCH" for issue in report.errors)


def test_invalid_epoch_is_detected():
    series = make_series(
        [
            make_state("not-a-date"),
        ]
    )

    report = validate_ephemeris(series)

    assert report.is_valid is False
    assert any(issue.code == "INVALID_EPOCH" for issue in report.errors)


def test_empty_ephemeris_is_detected():
    series = EphemerisSeries(source_format="test")

    report = validate_ephemeris(series)

    assert report.is_valid is False
    assert any(issue.code == "NO_SEGMENTS" for issue in report.errors)


def test_empty_segment_is_detected():
    series = make_series([])

    report = validate_ephemeris(series)

    assert report.is_valid is False
    assert any(issue.code == "EMPTY_SEGMENT" for issue in report.errors)


def test_suspicious_position_generates_warning():
    series = make_series(
        [
            make_state(position=(1_000_000.0, 0.0, 0.0)),
        ]
    )

    report = validate_ephemeris(series)

    assert report.is_valid is True
    assert any(issue.code == "LOW_POSITION_MAGNITUDE" for issue in report.warnings)


def test_zero_velocity_generates_warning():
    series = make_series(
        [
            make_state(velocity=(0.0, 0.0, 0.0)),
        ]
    )

    report = validate_ephemeris(series)

    assert report.is_valid is True
    assert any(issue.code == "ZERO_VELOCITY" for issue in report.warnings)


def test_parse_epoch_accepts_iso_format():
    result = parse_epoch("2026-01-01T00:00:00")

    assert result.year == 2026
    assert result.month == 1
    assert result.day == 1


def test_parse_epoch_rejects_invalid_value():
    with pytest.raises(ValueError):
        parse_epoch("invalid-date")
