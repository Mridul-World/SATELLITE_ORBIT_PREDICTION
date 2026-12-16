from src.input_handlers.models import EphemerisSeries
from src.validation.models import ValidationReport
from src.validation.physical_validator import validate_segment_physics
from src.validation.time_validator import validate_segment_times


def validate_ephemeris(
    ephemeris: EphemerisSeries,
) -> ValidationReport:
    """
    Validate the structure, timestamps, and physical plausibility
    of an ephemeris series.
    """
    report = ValidationReport()

    if not ephemeris.segments:
        report.add_error(
            code="NO_SEGMENTS",
            message="Ephemeris contains no satellite segments.",
        )
        return report

    for segment in ephemeris.segments:
        report.checked_segments += 1

        satellite_name = segment.satellite_name or segment.object_id or "Unknown"

        if not segment.states:
            report.add_error(
                code="EMPTY_SEGMENT",
                message="Satellite segment contains no ephemeris states.",
                satellite_name=satellite_name,
            )
            continue

        report.checked_states += len(segment.states)

        validate_segment_times(segment, report)
        validate_segment_physics(segment, report)

    return report
