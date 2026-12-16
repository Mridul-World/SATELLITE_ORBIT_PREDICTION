"""TLE orbit propagation using Orekit's TLE propagator."""

from __future__ import annotations

from datetime import datetime, timezone
from math import isfinite

from src.input_handlers.models import (
    EphemerisSegment,
    EphemerisSeries,
    EphemerisState,
    SatelliteInput,
    Vector3D,
)
from src.propagation.orekit_runtime import ensure_orekit_initialized


def _validate_positive_finite(name: str, value: float) -> None:
    if not isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number.")


def _format_epoch(epoch: datetime) -> str:
    return (
        epoch.astimezone(timezone.utc)
        .isoformat(timespec="microseconds")
        .replace("+00:00", "Z")
    )


def propagate_tle(
    satellite: SatelliteInput,
    duration_s: float,
    step_s: float = 60.0,
) -> EphemerisSeries:
    """Propagate a TLE using Orekit's SGP4/SDP4-based TLE propagator.

    Output coordinates are expressed in TEME, the native frame for TLE
    propagation. Position is in metres and velocity in metres per second.
    """
    _validate_positive_finite("duration_s", duration_s)
    _validate_positive_finite("step_s", step_s)

    line1 = satellite.tle_line1
    line2 = satellite.tle_line2

    if not line1 or not line2:
        raise ValueError("TLE propagation requires both TLE lines.")

    line1 = line1.rstrip()
    line2 = line2.rstrip()

    if not line1.startswith("1 ") or not line2.startswith("2 "):
        raise ValueError("Invalid TLE line identifiers; expected '1 ' and '2 '.")

    if len(line1) != 69 or len(line2) != 69:
        raise ValueError("Each TLE line must contain exactly 69 characters.")

    ensure_orekit_initialized()

    from org.orekit.frames import FramesFactory
    from org.orekit.propagation.analytical.tle import TLE, TLEPropagator
    from org.orekit.time import TimeScalesFactory

    tle = TLE(line1, line2)
    propagator = TLEPropagator.selectExtrapolator(tle)

    utc = TimeScalesFactory.getUTC()
    frame = FramesFactory.getTEME()
    initial_date = tle.getDate()

    # Convert Orekit's initial epoch to a timezone-aware Python datetime.
    java_date = initial_date.toDate(utc)
    offsets: list[float] = [0.0]
    next_offset = float(step_s)

    while next_offset < duration_s:
        offsets.append(next_offset)
        next_offset += step_s

    if offsets[-1] != duration_s:
        offsets.append(float(duration_s))

    states: list[EphemerisState] = []

    for offset in offsets:
        target_date = initial_date.shiftedBy(float(offset))
        state = propagator.propagate(target_date)
        pv = state.getPVCoordinates(frame)

        position = pv.getPosition()
        velocity = pv.getVelocity()

        sample_epoch = datetime.fromtimestamp(
            java_date.getTime() / 1000.0 + offset,
            tz=timezone.utc,
        )

        states.append(
            EphemerisState(
                epoch=_format_epoch(sample_epoch),
                position_m=Vector3D(
                    x=float(position.getX()),
                    y=float(position.getY()),
                    z=float(position.getZ()),
                ),
                velocity_m_s=Vector3D(
                    x=float(velocity.getX()),
                    y=float(velocity.getY()),
                    z=float(velocity.getZ()),
                ),
            )
        )

    segment = EphemerisSegment(
        satellite_name=satellite.satellite_name,
        object_id=str(tle.getSatelliteNumber()),
        coordinate_frame="TEME",
        time_system="UTC",
        states=states,
        metadata={
            "propagation_engine": "Orekit TLEPropagator",
            "tle_model": "Orekit SGP4/SDP4",
            "force_models": [],
            "integrator": None,
            "duration_s": float(duration_s),
            "output_step_s": float(step_s),
            "tle_line1": line1,
            "tle_line2": line2,
        },
    )

    return EphemerisSeries(
        source_format="orekit-tle",
        source_file=satellite.source_file,
        segments=[segment],
    )
