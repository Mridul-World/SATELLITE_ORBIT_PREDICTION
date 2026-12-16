from pathlib import Path

from .models import (
    EphemerisSegment,
    EphemerisSeries,
    EphemerisState,
    Vector3D,
)


def read_oem(file_path: str) -> EphemerisSeries:
    """
    Read CCSDS OEM ephemeris files.

    OEM position and velocity values are interpreted as km and km/s,
    then converted to the project's standard units: m and m/s.
    """

    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"OEM file not found: {file_path}")

    lines = path.read_text(
        encoding="utf-8",
        errors="replace",
    ).splitlines()

    segments = []
    metadata = {}
    states = []
    inside_metadata = False
    inside_covariance = False
    warnings = []

    def save_segment():
        nonlocal metadata, states

        if states:
            segments.append(
                EphemerisSegment(
                    satellite_name=metadata.get("OBJECT_NAME"),
                    object_id=metadata.get("OBJECT_ID"),
                    center_name=metadata.get("CENTER_NAME"),
                    coordinate_frame=metadata.get("REF_FRAME"),
                    time_system=metadata.get("TIME_SYSTEM"),
                    states=states,
                    metadata=metadata.copy(),
                )
            )

        metadata = {}
        states = []

    for line_number, raw_line in enumerate(lines, start=1):
        line = raw_line.strip()

        if not line or line.startswith("COMMENT"):
            continue

        if line == "META_START":
            if states:
                save_segment()

            metadata = {}
            states = []
            inside_metadata = True
            continue

        if line == "META_STOP":
            inside_metadata = False
            continue

        if line == "COVARIANCE_START":
            inside_covariance = True
            continue

        if line == "COVARIANCE_STOP":
            inside_covariance = False
            continue

        if inside_covariance:
            continue

        if inside_metadata:
            if "=" in line:
                key, value = line.split("=", 1)
                metadata[key.strip()] = value.strip()
            continue

        if line.startswith(("CCSDS_", "CREATION_DATE", "ORIGINATOR")):
            continue

        if line.startswith("COMMENT"):
            continue

        if not metadata:
            continue

        parts = line.split()

        if len(parts) != 7:
            warnings.append(
                f"Line {line_number}: expected epoch and six state values; skipped."
            )
            continue

        try:
            epoch = parts[0]
            x, y, z, vx, vy, vz = map(float, parts[1:])
        except ValueError:
            warnings.append(
                f"Line {line_number}: invalid state-vector values; skipped."
            )
            continue

        states.append(
            EphemerisState(
                epoch=epoch,
                position_m=Vector3D(
                    x=x * 1000.0,
                    y=y * 1000.0,
                    z=z * 1000.0,
                ),
                velocity_m_s=Vector3D(
                    x=vx * 1000.0,
                    y=vy * 1000.0,
                    z=vz * 1000.0,
                ),
            )
        )

    save_segment()

    if not segments:
        raise ValueError("No valid OEM ephemeris records found in the file.")

    for index, segment in enumerate(segments, start=1):
        if not segment.coordinate_frame:
            warnings.append(f"Segment {index}: coordinate frame is missing.")

        if not segment.time_system:
            warnings.append(f"Segment {index}: time system is missing.")

    return EphemerisSeries(
        source_file=path.name,
        segments=segments,
        warnings=warnings,
    )
