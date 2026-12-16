from datetime import datetime

from src.input_handlers.models import EphemerisSegment
from src.validation.models import ValidationReport


def parse_epoch(epoch: str) -> datetime:
    """Parse an ISO-8601 epoch string."""
    if not isinstance(epoch, str) or not epoch.strip():
        raise ValueError("Epoch must be a non-empty ISO-8601 string.")

    normalized = epoch.strip().replace("Z", "+00:00")

    try:
        return datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ValueError(f"Invalid ISO-8601 epoch: {epoch}") from exc


def validate_segment_times(
    segment: EphemerisSegment,
    report: ValidationReport,
) -> None:
    """Check timestamp validity, duplicates, and chronological order."""
    satellite_name = segment.satellite_name or segment.object_id or "Unknown"

    parsed_epochs = []

    for state in segment.states:
        try:
            parsed = parse_epoch(state.epoch)
            parsed_epochs.append((parsed, state.epoch))
        except (ValueError, TypeError) as exc:
            report.add_error(
                code="INVALID_EPOCH",
                message=str(exc),
                satellite_name=satellite_name,
                epoch=str(state.epoch),
            )

    seen = set()
    previous = None

    for parsed, original in parsed_epochs:
        if parsed in seen:
            report.add_error(
                code="DUPLICATE_EPOCH",
                message="Duplicate timestamp found in ephemeris segment.",
                satellite_name=satellite_name,
                epoch=original,
            )
        else:
            seen.add(parsed)

        if previous is not None:
            if parsed < previous:
                report.add_error(
                    code="OUT_OF_ORDER_EPOCH",
                    message="Timestamps are not in chronological order.",
                    satellite_name=satellite_name,
                    epoch=original,
                )
            elif parsed == previous:
                pass

        previous = parsed
