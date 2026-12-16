"""Standard ephemeris export formatters: CCSDS OEM 2.0 and CSV."""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

from src.input_handlers.models import EphemerisSeries
from src.orbit.elements import cartesian_to_orbital_metrics


def ephemeris_to_dataframe(
    ephemeris: EphemerisSeries,
    include_orbital_elements: bool = True,
) -> pd.DataFrame:
    """Convert an EphemerisSeries into a pandas DataFrame with orbital elements."""
    rows: list[dict[str, float | str]] = []
    for segment in ephemeris.segments:
        frame = segment.coordinate_frame or "GCRF"
        sat_name = segment.satellite_name or segment.object_id or "SATELLITE"
        for state in segment.states:
            row: dict[str, float | str] = {
                "satellite_name": sat_name,
                "epoch": state.epoch,
                "frame": frame,
                "x_m": state.position_m.x,
                "y_m": state.position_m.y,
                "z_m": state.position_m.z,
                "vx_m_s": state.velocity_m_s.x,
                "vy_m_s": state.velocity_m_s.y,
                "vz_m_s": state.velocity_m_s.z,
            }
            if include_orbital_elements:
                m = cartesian_to_orbital_metrics(state)
                row.update(
                    {
                        "altitude_km": round(m["altitude_km"], 4),
                        "speed_km_s": round(m["speed_km_s"], 6),
                        "sma_km": round(m["semi_major_axis_km"], 4),
                        "eccentricity": round(m["eccentricity"], 7),
                        "inclination_deg": round(m["inclination_deg"], 4),
                        "raan_deg": round(m["raan_deg"], 4),
                        "arg_perigee_deg": round(m["arg_perigee_deg"], 4),
                        "true_anomaly_deg": round(m["true_anomaly_deg"], 4),
                    }
                )
            rows.append(row)
    return pd.DataFrame(rows)


def export_ephemeris_oem(
    ephemeris: EphemerisSeries,
    originator: str = "SATELLITE_ORBIT_PREDICTION",
) -> str:
    """Serialize an EphemerisSeries to CCSDS OEM v2.0 format (km, km/s)."""
    if not ephemeris.segments:
        raise ValueError("Cannot export empty EphemerisSeries to CCSDS OEM.")

    creation_utc = (
        datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    )
    lines = [
        "CCSDS_OEM_VERS = 2.0",
        f"CREATION_DATE = {creation_utc}",
        f"ORIGINATOR = {originator}",
        "",
    ]

    for segment in ephemeris.segments:
        if not segment.states:
            continue
        lines.extend(
            [
                "META_START",
                f"OBJECT_NAME = {segment.satellite_name or 'SATELLITE'}",
                f"OBJECT_ID = {segment.object_id or 'SAT-001'}",
                f"CENTER_NAME = {segment.center_name or 'EARTH'}",
                f"REF_FRAME = {segment.coordinate_frame or 'GCRF'}",
                f"TIME_SYSTEM = {segment.time_system or 'UTC'}",
                f"START_TIME = {segment.states[0].epoch}",
                f"STOP_TIME = {segment.states[-1].epoch}",
                "META_STOP",
                "",
            ]
        )
        for s in segment.states:
            lines.append(
                f"{s.epoch} "
                f"{s.position_m.x / 1000.0:.9f} "
                f"{s.position_m.y / 1000.0:.9f} "
                f"{s.position_m.z / 1000.0:.9f} "
                f"{s.velocity_m_s.x / 1000.0:.9f} "
                f"{s.velocity_m_s.y / 1000.0:.9f} "
                f"{s.velocity_m_s.z / 1000.0:.9f}"
            )
        lines.append("")

    return "\n".join(lines)
