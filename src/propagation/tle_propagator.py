"""Independent SGP4/SDP4 TLE propagation (Orekit Java & Vallado Python SGP4)."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from math import isfinite
from typing import Any, Literal

from src.input_handlers.models import (
    EphemerisSegment,
    EphemerisSeries,
    EphemerisState,
    SatelliteInput,
    Vector3D,
)
from src.propagation.config import TLEPropagatorConfig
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


def compute_tle_checksum(line: str) -> int:
    """Compute modulo-10 checksum for the first 68 characters of a TLE line."""
    total = 0
    for char in line[:68]:
        if char.isdigit():
            total += int(char)
        elif char == "-":
            total += 1
    return total % 10


def _format_bstar_field(bstar: float) -> str:
    """Format a B* drag value into standard 8-char TLE exponential notation."""
    if bstar == 0.0:
        return " 00000-0"
    sign = "-" if bstar < 0 else " "
    val = abs(bstar)
    exp = math.floor(math.log10(val)) + 1
    mantissa = round((val / (10.0**exp)) * 100000)
    if mantissa >= 100000:
        mantissa //= 10
        exp += 1
    exp_sign = "+" if exp >= 0 else "-"
    return f"{sign}{mantissa:05d}{exp_sign}{abs(exp):1d}"


def override_tle_bstar(line1: str, new_bstar: float) -> str:
    """Replace columns 54-61 of TLE Line 1 with a custom B* and recompute checksum."""
    bstar_str = _format_bstar_field(new_bstar)
    updated_prefix = line1[:53] + bstar_str + line1[61:68]
    chk = compute_tle_checksum(updated_prefix + "0")
    return f"{updated_prefix}{chk}"


def validate_tle_lines(
    line1: str, line2: str, verify_checksum: bool = True
) -> tuple[str, str]:
    """Validate TLE formatting, catalog numbers, and modulo-10 checksums."""
    if not line1 or not line2:
        raise ValueError("TLE propagation requires both TLE lines.")

    l1 = line1.rstrip()
    l2 = line2.rstrip()

    if not l1.startswith("1 ") or not l2.startswith("2 "):
        raise ValueError("Invalid TLE line identifiers; expected '1 ' and '2 '.")

    if len(l1) != 69 or len(l2) != 69:
        raise ValueError("Each TLE line must contain exactly 69 characters.")

    if l1[2:7] != l2[2:7]:
        raise ValueError("TLE catalog numbers do not match.")

    if verify_checksum:
        for idx, line in ((1, l1), (2, l2)):
            if not line[68].isdigit() or int(line[68]) != compute_tle_checksum(line):
                raise ValueError(f"Invalid TLE line {idx} modulo-10 checksum.")

    return l1, l2


def _resolve_tle_frame(frame_key: str, iers_name: str) -> Any:
    from org.orekit.frames import FramesFactory
    from org.orekit.utils import IERSConventions

    iers = (
        IERSConventions.IERS_2003
        if iers_name == "IERS_2003"
        else (
            IERSConventions.IERS_1996
            if iers_name == "IERS_1996"
            else IERSConventions.IERS_2010
        )
    )
    if frame_key == "TEME":
        return FramesFactory.getTEME()
    if frame_key == "GCRF":
        return FramesFactory.getGCRF()
    if frame_key == "EME2000":
        return FramesFactory.getEME2000()
    if frame_key == "ITRF":
        return FramesFactory.getITRF(iers, True)
    if frame_key == "TOD":
        return FramesFactory.getTOD(iers, True)
    if frame_key == "MOD":
        return FramesFactory.getMOD(iers)
    raise ValueError(f"Unsupported TLE output frame: {frame_key!r}")


def propagate_tle(
    satellite: SatelliteInput,
    duration_s: float,
    step_s: float = 60.0,
    output_frame: Literal["TEME", "GCRF", "EME2000", "ITRF", "TOD", "MOD"] = "TEME",
    verify_checksum: bool = True,
    tle_config: TLEPropagatorConfig | None = None,
) -> EphemerisSeries:
    """Propagate a TLE using Orekit's native Java SGP4/SDP4 TLEPropagator."""
    _validate_positive_finite("duration_s", duration_s)
    _validate_positive_finite("step_s", step_s)

    cfg = tle_config or TLEPropagatorConfig(
        output_frame=output_frame,
        verify_checksum=verify_checksum,
    )

    line1, line2 = validate_tle_lines(
        satellite.tle_line1 or "",
        satellite.tle_line2 or "",
        verify_checksum=cfg.verify_checksum,
    )

    if cfg.bstar_override is not None:
        line1 = override_tle_bstar(line1, float(cfg.bstar_override))

    ensure_orekit_initialized()

    from org.orekit.attitudes import FrameAlignedProvider, LofOffset, NadirPointing
    from org.orekit.bodies import OneAxisEllipsoid
    from org.orekit.frames import FramesFactory, LOFType
    from org.orekit.propagation.analytical.tle import TLE, TLEPropagator
    from org.orekit.time import TimeScalesFactory
    from org.orekit.utils import Constants, IERSConventions

    tle = TLE(line1, line2)
    teme = FramesFactory.getTEME()
    itrf = FramesFactory.getITRF(IERSConventions.IERS_2010, True)
    earth = OneAxisEllipsoid(
        Constants.WGS84_EARTH_EQUATORIAL_RADIUS,
        Constants.WGS84_EARTH_FLATTENING,
        itrf,
    )

    att_key = cfg.attitude_mode.strip().upper()
    if att_key == "NADIR_POINTING":
        att_prov = NadirPointing(teme, earth)
    elif att_key == "LOF_LVLH":
        att_prov = LofOffset(teme, LOFType.LVLH)
    elif att_key == "LOF_VNC":
        att_prov = LofOffset(teme, LOFType.VNC)
    elif att_key == "LOF_QSW":
        att_prov = LofOffset(teme, LOFType.QSW)
    else:
        att_prov = FrameAlignedProvider(teme)

    propagator = TLEPropagator.selectExtrapolator(tle, att_prov, float(cfg.mass_kg))

    utc = TimeScalesFactory.getUTC()
    frame_key = cfg.output_frame.strip().upper()
    frame = _resolve_tle_frame(frame_key, cfg.iers_conventions)

    initial_date = tle.getDate()
    java_date = initial_date.toDate(utc)

    offsets: list[float] = [0.0]
    next_offset = float(step_s)
    while next_offset < duration_s:
        offsets.append(next_offset)
        next_offset += float(step_s)
    if offsets[-1] != duration_s:
        offsets.append(float(duration_s))

    states: list[EphemerisState] = []
    for offset in offsets:
        state = propagator.propagate(initial_date.shiftedBy(float(offset)))
        pv = state.getPVCoordinates(frame)
        pos = pv.getPosition()
        vel = pv.getVelocity()

        sample_epoch = datetime.fromtimestamp(
            java_date.getTime() / 1000.0 + offset, tz=timezone.utc
        )
        states.append(
            EphemerisState(
                epoch=_format_epoch(sample_epoch),
                position_m=Vector3D(
                    x=float(pos.getX()), y=float(pos.getY()), z=float(pos.getZ())
                ),
                velocity_m_s=Vector3D(
                    x=float(vel.getX()), y=float(vel.getY()), z=float(vel.getZ())
                ),
            )
        )

    segment = EphemerisSegment(
        satellite_name=satellite.satellite_name or f"NORAD-{tle.getSatelliteNumber()}",
        object_id=str(tle.getSatelliteNumber()),
        center_name="EARTH",
        coordinate_frame=frame_key,
        time_system="UTC",
        states=states,
        metadata={
            "propagation_engine": "Orekit TLEPropagator",
            "tle_model": "Orekit SGP4/SDP4",
            "bstar": float(tle.getBStar()),
            "mass_kg": float(cfg.mass_kg),
            "attitude_mode": cfg.attitude_mode,
            "iers_conventions": cfg.iers_conventions,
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


def propagate_vallado_sgp4(
    satellite: SatelliteInput,
    duration_s: float,
    step_s: float = 60.0,
    gravity_constants: Literal["wgs72", "wgs84", "wgs72old"] = "wgs72",
    verify_checksum: bool = True,
    bstar_override: float | None = None,
) -> EphemerisSeries:
    """Propagate a TLE using Vallado's C++ SGP4 engine (`python-sgp4`) in TEME."""
    from sgp4.api import WGS72, WGS72OLD, WGS84, Satrec, jday

    _validate_positive_finite("duration_s", duration_s)
    _validate_positive_finite("step_s", step_s)

    line1, line2 = validate_tle_lines(
        satellite.tle_line1 or "",
        satellite.tle_line2 or "",
        verify_checksum=verify_checksum,
    )
    if bstar_override is not None:
        line1 = override_tle_bstar(line1, float(bstar_override))

    grav_map = {"wgs72": WGS72, "wgs84": WGS84, "wgs72old": WGS72OLD}
    satrec = Satrec.twoline2rv(line1, line2, grav_map[gravity_constants])

    year = satrec.epochyr + (2000 if satrec.epochyr < 57 else 1900)
    base_epoch = datetime(year, 1, 1, tzinfo=timezone.utc) + timedelta(
        days=satrec.epochdays - 1.0
    )

    offsets: list[float] = [0.0]
    nxt = float(step_s)
    while nxt < duration_s:
        offsets.append(nxt)
        nxt += float(step_s)
    if offsets[-1] != duration_s:
        offsets.append(float(duration_s))

    states: list[EphemerisState] = []
    for offset in offsets:
        dt = base_epoch + timedelta(seconds=offset)
        jd, fr = jday(
            dt.year,
            dt.month,
            dt.day,
            dt.hour,
            dt.minute,
            dt.second + dt.microsecond / 1_000_000.0,
        )
        err, r_km, v_km_s = satrec.sgp4(jd, fr)
        if err != 0:
            raise RuntimeError(f"Vallado SGP4 error code {err} at {dt.isoformat()}")
        states.append(
            EphemerisState(
                epoch=_format_epoch(dt),
                position_m=Vector3D(
                    x=float(r_km[0] * 1000.0),
                    y=float(r_km[1] * 1000.0),
                    z=float(r_km[2] * 1000.0),
                ),
                velocity_m_s=Vector3D(
                    x=float(v_km_s[0] * 1000.0),
                    y=float(v_km_s[1] * 1000.0),
                    z=float(v_km_s[2] * 1000.0),
                ),
            )
        )

    segment = EphemerisSegment(
        satellite_name=satellite.satellite_name or f"NORAD-{satrec.satnum}",
        object_id=str(satrec.satnum),
        center_name="EARTH",
        coordinate_frame="TEME",
        time_system="UTC",
        states=states,
        metadata={
            "propagation_engine": f"Vallado C++ SGP4 ({gravity_constants.upper()})",
            "force_models": [f"Vallado SGP4 ({gravity_constants.upper()})"],
            "duration_s": float(duration_s),
            "output_step_s": float(step_s),
        },
    )
    return EphemerisSeries(
        source_format="vallado-sgp4",
        source_file=satellite.source_file,
        segments=[segment],
    )
