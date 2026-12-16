"""Universal satellite input loader for OPM, OEM, SP3, TLE, CSV, Excel, JSON, XML, and text."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd

from src.input_handlers.models import (
    EphemerisSeries,
    OrbitalElements,
    SatelliteInput,
    Vector3D,
)
from src.input_handlers.normalizer import normalize_column_names
from src.input_handlers.readers import read_file


def _ensure_utc_epoch(epoch_val: Any) -> str:
    raw = str(epoch_val).strip()
    if not raw:
        raise ValueError("Epoch value is empty.")
    if " " in raw and "T" not in raw:
        parts = raw.split()
        if len(parts) == 2:
            raw = f"{parts[0]}T{parts[1]}"
    if raw.endswith("Z") or "+" in raw[10:] or "-" in raw[10:]:
        return raw
    return raw + "Z"


def _dict_to_satellite_input(
    record: dict[str, Any],
    source_format: str,
    source_file: str | None = None,
) -> SatelliteInput:
    lower = {str(k).strip().lower(): v for k, v in record.items()}
    norm = normalize_column_names(record)

    sat_name = str(
        lower.get("satellite_name")
        or lower.get("object_name")
        or lower.get("satellite")
        or "SATELLITE"
    ).strip()
    frame = (
        str(
            lower.get("coordinate_frame")
            or lower.get("ref_frame")
            or lower.get("frame")
            or "GCRF"
        )
        .strip()
        .upper()
    )

    if "tle_line1" in lower and "tle_line2" in lower:
        return SatelliteInput(
            satellite_name=sat_name,
            coordinate_frame="TEME",
            source_format=source_format,
            source_file=source_file,
            tle_line1=str(lower["tle_line1"]).strip(),
            tle_line2=str(lower["tle_line2"]).strip(),
        )

    epoch_raw = norm.get("epoch") or lower.get("epoch")
    if epoch_raw is None:
        raise ValueError("Input record is missing an 'epoch' field.")
    epoch_iso = _ensure_utc_epoch(epoch_raw)

    if all(k in norm for k in ("x", "y", "z", "vx", "vy", "vz")):
        px, py, pz = float(norm["x"]), float(norm["y"]), float(norm["z"])
        vx, vy, vz = float(norm["vx"]), float(norm["vy"]), float(norm["vz"])
        if 6_000.0 <= (px**2 + py**2 + pz**2) ** 0.5 <= 500_000.0:
            px, py, pz = px * 1000.0, py * 1000.0, pz * 1000.0
        if 0.5 <= (vx**2 + vy**2 + vz**2) ** 0.5 <= 25.0:
            vx, vy, vz = vx * 1000.0, vy * 1000.0, vz * 1000.0

        return SatelliteInput(
            satellite_name=sat_name,
            epoch=epoch_iso,
            time_scale="UTC",
            coordinate_frame=frame,
            position_m=Vector3D(x=px, y=py, z=pz),
            velocity_m_s=Vector3D(x=vx, y=vy, z=vz),
            source_format=source_format,
            source_file=source_file,
        )

    sma = (
        lower.get("semi_major_axis_m")
        or lower.get("a_m")
        or lower.get("a")
        or (
            float(lower["semi_major_axis_km"]) * 1000.0
            if "semi_major_axis_km" in lower
            else None
        )
    )
    ecc = (
        lower.get("eccentricity")
        if "eccentricity" in lower
        else lower.get("e", lower.get("ec"))
    )
    if sma is not None and ecc is not None:
        sma_val = float(sma)
        if 6_000.0 <= sma_val <= 500_000.0:
            sma_val *= 1000.0
        return SatelliteInput(
            satellite_name=sat_name,
            epoch=epoch_iso,
            time_scale="UTC",
            coordinate_frame=frame,
            orbital_elements=OrbitalElements(
                semi_major_axis_m=sma_val,
                eccentricity=float(ecc),
                inclination_deg=float(
                    lower.get("inclination_deg", lower.get("inc", lower.get("in", 0.0)))
                ),
                raan_deg=float(lower.get("raan_deg", lower.get("raan", 0.0))),
                argument_of_perigee_deg=float(
                    lower.get("argument_of_perigee_deg", lower.get("aop", 0.0))
                ),
                true_anomaly_deg=float(lower["true_anomaly_deg"])
                if "true_anomaly_deg" in lower
                else (float(lower["ta"]) if "ta" in lower else None),
                mean_anomaly_deg=float(lower["mean_anomaly_deg"])
                if "mean_anomaly_deg" in lower
                else (float(lower["ma"]) if "ma" in lower else None),
            ),
            source_format=source_format,
            source_file=source_file,
        )

    raise ValueError(
        "Could not extract Cartesian state (epoch, x, y, z, vx, vy, vz), "
        "Keplerian elements (epoch, a, e, ...), or TLE lines from input."
    )


def load_satellite_input_from_file(
    file_path: str | Path,
    use_latest_state: bool = True,
) -> SatelliteInput:
    """Load any supported orbital file into a SatelliteInput."""
    path = Path(file_path)
    parsed = read_file(str(path))

    if isinstance(parsed, SatelliteInput):
        if parsed.epoch:
            parsed.epoch = _ensure_utc_epoch(parsed.epoch)
        if not parsed.coordinate_frame:
            parsed.coordinate_frame = "TEME" if parsed.tle_line1 else "GCRF"
        return parsed

    if isinstance(parsed, EphemerisSeries):
        if not parsed.segments or not parsed.segments[0].states:
            raise ValueError(f"No states found in {path.name}.")
        seg = parsed.segments[0]
        state = seg.states[-1] if use_latest_state else seg.states[0]
        frame = (seg.coordinate_frame or "GCRF").strip().upper()
        if frame in ("IGS20", "IGS14", "WGS84"):
            frame = "ITRF"
        return SatelliteInput(
            satellite_name=seg.satellite_name or seg.object_id or path.stem,
            epoch=_ensure_utc_epoch(state.epoch),
            time_scale=seg.time_system or "UTC",
            coordinate_frame=frame,
            position_m=state.position_m,
            velocity_m_s=state.velocity_m_s,
            source_format=parsed.source_format,
            source_file=path.name,
            metadata=seg.metadata,
        )

    if isinstance(parsed, pd.DataFrame):
        if parsed.empty:
            raise ValueError(f"File {path.name} is empty.")
        row = parsed.iloc[-1 if use_latest_state else 0].to_dict()
        return _dict_to_satellite_input(
            row, source_format="tabular", source_file=path.name
        )

    if isinstance(parsed, dict):
        target = parsed
        if len(target) == 1 and isinstance(next(iter(target.values())), dict):
            target = next(iter(target.values()))
        return _dict_to_satellite_input(
            target, source_format="structured", source_file=path.name
        )

    if isinstance(parsed, str):
        lines = [ln.strip() for ln in parsed.splitlines() if ln.strip()]
        l1 = next((ln for ln in lines if ln.startswith("1 ") and len(ln) >= 69), None)
        l2 = next((ln for ln in lines if ln.startswith("2 ") and len(ln) >= 69), None)
        if l1 and l2:
            name = next(
                (ln for ln in lines if not ln.startswith(("1 ", "2 "))), path.stem
            )
            return SatelliteInput(
                satellite_name=name,
                coordinate_frame="TEME",
                source_format="tle",
                source_file=path.name,
                tle_line1=l1[:69],
                tle_line2=l2[:69],
            )
        kv = {}
        for ln in lines:
            if "=" in ln and not ln.startswith("COMMENT"):
                k, v = ln.split("=", 1)
                kv[k.strip()] = re.sub(r"\[.*?\]", "", v).strip()
        if kv:
            return _dict_to_satellite_input(
                kv, source_format="text", source_file=path.name
            )

    raise ValueError(f"Could not parse satellite input from {path.name}.")
