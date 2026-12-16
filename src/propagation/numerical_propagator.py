"""Cartesian numerical orbit propagation using Orekit."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from math import isfinite

from src.input_handlers.models import (
    EphemerisSegment,
    EphemerisSeries,
    EphemerisState,
    SatelliteInput,
    Vector3D,
)
from src.propagation.orekit_runtime import ensure_orekit_initialized


def _parse_utc_epoch(epoch: str) -> datetime:
    """Parse an ISO-8601 epoch and normalize it to UTC."""
    try:
        parsed = datetime.fromisoformat(
            epoch[:-1] + "+00:00" if epoch.endswith("Z") else epoch
        )
    except ValueError as exc:
        raise ValueError(f"Invalid ISO-8601 epoch: {epoch!r}") from exc

    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(
            "Epoch must include a timezone, for example '2025-01-01T12:00:00Z'."
        )

    return parsed.astimezone(timezone.utc)


def _validate_positive_finite(name: str, value: float) -> None:
    if not isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number.")


def _make_epoch_string(epoch: datetime) -> str:
    """Return a UTC ISO-8601 timestamp with a Z suffix."""
    return epoch.isoformat(timespec="microseconds").replace("+00:00", "Z")


def propagate_cartesian(
    satellite: SatelliteInput,
    duration_s: float,
    step_s: float = 60.0,
    mass_kg: float = 1000.0,
) -> EphemerisSeries:
    """Propagate a Cartesian initial state with Orekit central gravity.

    Args:
        satellite: Input containing an epoch, position, and velocity.
        duration_s: Total propagation duration in seconds.
        step_s: Requested output sampling interval in seconds.
        mass_kg: Spacecraft mass in kilograms.

    Returns:
        An EphemerisSeries containing the initial state and propagated states.

    Notes:
        Position is in metres, velocity in metres per second, and the
        propagation frame is GCRF. The force model currently includes
        central Newtonian gravity only.
    """
    _validate_positive_finite("duration_s", duration_s)
    _validate_positive_finite("step_s", step_s)
    _validate_positive_finite("mass_kg", mass_kg)

    if satellite.epoch is None:
        raise ValueError("Satellite input must contain an epoch.")

    if satellite.position_m is None or satellite.velocity_m_s is None:
        raise ValueError(
            "Cartesian propagation requires both position_m and velocity_m_s."
        )

    epoch = _parse_utc_epoch(satellite.epoch)

    ensure_orekit_initialized()

    from org.hipparchus.geometry.euclidean.threed import Vector3D as OrekitVector3D
    from org.hipparchus.ode.nonstiff import ClassicalRungeKuttaIntegrator
    from org.orekit.forces.gravity import NewtonianAttraction
    from org.orekit.frames import FramesFactory
    from org.orekit.orbits import CartesianOrbit, OrbitType
    from org.orekit.propagation import SpacecraftState
    from org.orekit.propagation.numerical import NumericalPropagator
    from org.orekit.time import AbsoluteDate, TimeScalesFactory
    from org.orekit.utils import Constants, PVCoordinates

    utc = TimeScalesFactory.getUTC()
    frame = FramesFactory.getGCRF()
    mu = Constants.WGS84_EARTH_MU

    seconds = epoch.second + epoch.microsecond / 1_000_000.0
    initial_date = AbsoluteDate(
        epoch.year,
        epoch.month,
        epoch.day,
        epoch.hour,
        epoch.minute,
        seconds,
        utc,
    )

    position = OrekitVector3D(
        satellite.position_m.x,
        satellite.position_m.y,
        satellite.position_m.z,
    )
    velocity = OrekitVector3D(
        satellite.velocity_m_s.x,
        satellite.velocity_m_s.y,
        satellite.velocity_m_s.z,
    )

    initial_pv = PVCoordinates(position, velocity)
    initial_orbit = CartesianOrbit(initial_pv, frame, initial_date, mu)
    initial_state = SpacecraftState(initial_orbit, mass_kg)

    # Fixed-step classical Runge-Kutta integration.
    integrator = ClassicalRungeKuttaIntegrator(float(step_s))
    propagator = NumericalPropagator(integrator)
    propagator.setOrbitType(OrbitType.CARTESIAN)
    propagator.setInitialState(initial_state)
    propagator.addForceModel(NewtonianAttraction(mu))

    # Include the initial state, regular samples, and the exact final epoch.
    offsets: list[float] = [0.0]
    next_offset = float(step_s)

    while next_offset < duration_s:
        offsets.append(next_offset)
        next_offset += step_s

    if offsets[-1] != duration_s:
        offsets.append(float(duration_s))

    states: list[EphemerisState] = []

    for offset in offsets:
        if offset == 0.0:
            state = initial_state
        else:
            target_date = initial_date.shiftedBy(float(offset))
            state = propagator.propagate(target_date)

        pv = state.getPVCoordinates(frame)
        orekit_position = pv.getPosition()
        orekit_velocity = pv.getVelocity()

        sample_epoch = epoch + timedelta(seconds=offset)

        states.append(
            EphemerisState(
                epoch=_make_epoch_string(sample_epoch),
                position_m=Vector3D(
                    x=float(orekit_position.getX()),
                    y=float(orekit_position.getY()),
                    z=float(orekit_position.getZ()),
                ),
                velocity_m_s=Vector3D(
                    x=float(orekit_velocity.getX()),
                    y=float(orekit_velocity.getY()),
                    z=float(orekit_velocity.getZ()),
                ),
            )
        )

    segment = EphemerisSegment(
        satellite_name=satellite.satellite_name,
        coordinate_frame="GCRF",
        time_system="UTC",
        states=states,
        metadata={
            "propagation_engine": "Orekit NumericalPropagator",
            "orbit_type": "Cartesian",
            "force_models": ["NewtonianAttraction"],
            "earth_gravitational_parameter_m3_s2": float(mu),
            "mass_kg": float(mass_kg),
            "integrator": "ClassicalRungeKuttaIntegrator",
            "integrator_step_s": float(step_s),
            "duration_s": float(duration_s),
        },
    )

    return EphemerisSeries(
        source_format="orekit-numerical",
        source_file=satellite.source_file,
        segments=[segment],
    )
