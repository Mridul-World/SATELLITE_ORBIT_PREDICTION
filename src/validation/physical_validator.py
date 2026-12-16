import math

from src.input_handlers.models import EphemerisSegment, EphemerisState
from src.validation.models import ValidationReport


def _vector_is_finite(values: tuple[float, float, float]) -> bool:
    return all(math.isfinite(value) for value in values)


def _vector_magnitude(values: tuple[float, float, float]) -> float:
    return math.sqrt(sum(value * value for value in values))


def validate_state_physics(
    state: EphemerisState,
    report: ValidationReport,
    satellite_name: str,
    min_position_m: float = 6_000_000.0,
    max_position_m: float = 1_000_000_000.0,
    max_velocity_m_s: float = 20_000.0,
) -> None:
    """Check finite values and configurable plausibility limits."""

    position = (
        state.position_m.x,
        state.position_m.y,
        state.position_m.z,
    )
    velocity = (
        state.velocity_m_s.x,
        state.velocity_m_s.y,
        state.velocity_m_s.z,
    )

    if not _vector_is_finite(position):
        report.add_error(
            code="NONFINITE_POSITION",
            message="Position contains NaN or infinite values.",
            satellite_name=satellite_name,
            epoch=state.epoch,
        )
        return

    if not _vector_is_finite(velocity):
        report.add_error(
            code="NONFINITE_VELOCITY",
            message="Velocity contains NaN or infinite values.",
            satellite_name=satellite_name,
            epoch=state.epoch,
        )
        return

    position_magnitude = _vector_magnitude(position)
    velocity_magnitude = _vector_magnitude(velocity)

    if position_magnitude < min_position_m:
        report.add_warning(
            code="LOW_POSITION_MAGNITUDE",
            message=(
                f"Position magnitude ({position_magnitude:.2f} m) "
                "is below the configured plausibility threshold."
            ),
            satellite_name=satellite_name,
            epoch=state.epoch,
        )

    if position_magnitude > max_position_m:
        report.add_warning(
            code="HIGH_POSITION_MAGNITUDE",
            message=(
                f"Position magnitude ({position_magnitude:.2f} m) "
                "exceeds the configured plausibility threshold."
            ),
            satellite_name=satellite_name,
            epoch=state.epoch,
        )

    if velocity_magnitude == 0:
        report.add_warning(
            code="ZERO_VELOCITY",
            message="Velocity magnitude is zero.",
            satellite_name=satellite_name,
            epoch=state.epoch,
        )
    elif velocity_magnitude > max_velocity_m_s:
        report.add_warning(
            code="HIGH_VELOCITY",
            message=(
                f"Velocity magnitude ({velocity_magnitude:.2f} m/s) "
                "exceeds the configured plausibility threshold."
            ),
            satellite_name=satellite_name,
            epoch=state.epoch,
        )


def validate_segment_physics(
    segment: EphemerisSegment,
    report: ValidationReport,
) -> None:
    satellite_name = segment.satellite_name or segment.object_id or "Unknown"

    for state in segment.states:
        validate_state_physics(
            state=state,
            report=report,
            satellite_name=satellite_name,
        )
