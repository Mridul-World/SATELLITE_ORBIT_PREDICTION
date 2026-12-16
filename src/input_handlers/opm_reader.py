import re
from pathlib import Path

from .models import OrbitalElements, SatelliteInput, Vector3D


def _get_number(value: str) -> float:
    """Extract a numeric value, ignoring optional unit annotations."""
    match = re.search(
        r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[Ee][-+]?\d+)?",
        value,
    )
    if not match:
        raise ValueError(f"Invalid numeric value: {value}")
    return float(match.group())


def read_opm(file_path: str | Path) -> SatelliteInput:
    """
    Read a basic CCSDS OPM file in KVN format.

    Cartesian positions are converted from km to m.
    Cartesian velocities are converted from km/s to m/s.
    Keplerian semi-major axis is converted from km to m.
    """
    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"OPM file not found: {path}")

    values: dict[str, str] = {}

    with path.open("r", encoding="utf-8") as file:
        for raw_line in file:
            line = raw_line.strip()

            if not line or line.startswith("COMMENT"):
                continue

            if "=" not in line:
                continue

            key, value = line.split("=", 1)
            values[key.strip().upper()] = value.strip()

    epoch = values.get("EPOCH")
    if not epoch:
        raise ValueError("OPM file is missing the EPOCH field.")

    metadata = {
        key: values[key]
        for key in (
            "CCSDS_OPM_VERS",
            "CREATION_DATE",
            "ORIGINATOR",
            "OBJECT_ID",
            "CENTER_NAME",
        )
        if key in values
    }

    common = {
        "satellite_name": values.get("OBJECT_NAME"),
        "epoch": epoch,
        "time_scale": values.get("TIME_SYSTEM"),
        "coordinate_frame": values.get("REF_FRAME"),
        "source_format": "opm",
        "source_file": str(path),
        "metadata": metadata,
    }

    cartesian_keys = ("X", "Y", "Z", "X_DOT", "Y_DOT", "Z_DOT")

    if all(key in values for key in cartesian_keys):
        return SatelliteInput(
            **common,
            position_m=Vector3D(
                x=_get_number(values["X"]) * 1000,
                y=_get_number(values["Y"]) * 1000,
                z=_get_number(values["Z"]) * 1000,
            ),
            velocity_m_s=Vector3D(
                x=_get_number(values["X_DOT"]) * 1000,
                y=_get_number(values["Y_DOT"]) * 1000,
                z=_get_number(values["Z_DOT"]) * 1000,
            ),
        )

    if "A" in values and "EC" in values:
        return SatelliteInput(
            **common,
            orbital_elements=OrbitalElements(
                semi_major_axis_m=_get_number(values["A"]) * 1000,
                eccentricity=_get_number(values["EC"]),
                inclination_deg=_get_number(values["IN"]) if "IN" in values else None,
                raan_deg=_get_number(values["RAAN"]) if "RAAN" in values else None,
                argument_of_perigee_deg=_get_number(values["AOP"])
                if "AOP" in values
                else None,
                true_anomaly_deg=_get_number(values["TA"]) if "TA" in values else None,
                mean_anomaly_deg=_get_number(values["MA"]) if "MA" in values else None,
            ),
        )

    raise ValueError(
        "OPM file must contain either a complete Cartesian state "
        "vector or Keplerian elements including A and EC."
    )
