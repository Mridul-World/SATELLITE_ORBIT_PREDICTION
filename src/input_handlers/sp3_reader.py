from datetime import datetime, timedelta
from pathlib import Path

from .models import (
    EphemerisSegment,
    EphemerisSeries,
    EphemerisState,
    Vector3D,
)


def _parse_epoch(line: str) -> str:
    """Parse an SP3 epoch record."""
    parts = line.split()

    if len(parts) < 7 or parts[0] != "*":
        raise ValueError(f"Invalid SP3 epoch record: {line}")

    year, month, day, hour, minute = map(int, parts[1:6])
    seconds = float(parts[6])

    whole_seconds = int(seconds)
    microseconds = round((seconds - whole_seconds) * 1_000_000)

    epoch = datetime(
        year,
        month,
        day,
        hour,
        minute,
        whole_seconds,
    ) + timedelta(microseconds=microseconds)

    return epoch.isoformat(timespec="microseconds")


def read_sp3(file_path: str | Path) -> EphemerisSeries:
    """
    Read basic SP3 position and velocity records.

    Position: km converted to m.
    Velocity: dm/s converted to m/s.
    """
    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"SP3 file not found: {path}")

    records = {}
    warnings = []
    current_epoch = None

    with path.open(
        "r",
        encoding="utf-8",
        errors="replace",
    ) as file:
        for line_number, raw_line in enumerate(file, start=1):
            line = raw_line.strip()

            if not line:
                continue

            if line.startswith("*"):
                try:
                    current_epoch = _parse_epoch(line)
                except (ValueError, OverflowError) as exc:
                    raise ValueError(
                        f"Invalid SP3 epoch at line {line_number}: {line}"
                    ) from exc
                continue

            if not line.startswith(("P", "V")):
                continue

            if current_epoch is None:
                warnings.append(
                    f"Ignored record before first epoch at line {line_number}."
                )
                continue

            parts = line.split()

            if len(parts) < 4:
                warnings.append(f"Ignored incomplete record at line {line_number}.")
                continue

            # Correct SP3 record layout:
            # PG01 X Y Z CLOCK
            # VG01 VX VY VZ CLOCK
            record_type = line[0]
            satellite_id = line[1:4]

            try:
                x, y, z = map(float, parts[1:4])
            except ValueError:
                warnings.append(f"Ignored invalid coordinates at line {line_number}.")
                continue

            if any(abs(value) >= 999999 for value in (x, y, z)):
                warnings.append(
                    f"Ignored missing-coordinate record for "
                    f"{satellite_id} at {current_epoch}."
                )
                continue

            key = (satellite_id, current_epoch)
            records.setdefault(key, {})

            if record_type == "P":
                records[key]["position"] = (
                    x * 1000,
                    y * 1000,
                    z * 1000,
                )

            elif record_type == "V":
                records[key]["velocity"] = (
                    x / 10,
                    y / 10,
                    z / 10,
                )

    if not records:
        raise ValueError("No valid SP3 satellite records were found.")

    satellites = {}

    for (satellite_id, epoch), record in records.items():
        if "position" not in record:
            warnings.append(
                f"Missing position for {satellite_id} at {epoch}; state was skipped."
            )
            continue

        if "velocity" not in record:
            velocity = (0.0, 0.0, 0.0)

            warnings.append(
                f"Missing velocity for {satellite_id} "
                f"at {epoch}; zero velocity was substituted."
            )
        else:
            velocity = record["velocity"]

        position = record["position"]

        state = EphemerisState(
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

        satellites.setdefault(
            satellite_id,
            [],
        ).append(state)

    segments = [
        EphemerisSegment(
            satellite_name=satellite_id,
            states=sorted(
                states,
                key=lambda state: state.epoch,
            ),
            metadata={
                "satellite_id": satellite_id,
            },
        )
        for satellite_id, states in sorted(satellites.items())
        if states
    ]

    if not segments:
        raise ValueError("No valid SP3 position states were found.")

    return EphemerisSeries(
        source_format="sp3",
        source_file=str(path),
        segments=segments,
        warnings=warnings,
    )
