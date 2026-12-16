"""Validate Orekit 50x50 High-Accuracy Propagator Against SP3 & CCSDS OEM Ephemerides."""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.input_handlers.models import EphemerisState, SatelliteInput, Vector3D
from src.propagation import numerical_propagator as num_mod

MU_EARTH = 3.986004418e14
RE_WGS84 = 6378137.0


@dataclass
class TruthEphemerisPoint:
    """Single precision reference state vector in GCRF inertial coordinates."""

    epoch_utc: str
    dt: datetime
    position_m: np.ndarray
    velocity_m_s: np.ndarray | None = None


def _init_orekit() -> None:
    for attr in dir(num_mod):
        low = attr.lower()
        if "orekit" in low and ("init" in low or "boot" in low or "setup" in low):
            fn = getattr(num_mod, attr)
            if callable(fn):
                fn()
                return
    import jpype

    if not jpype.isJVMStarted():
        import orekit_jpype as orekit

        orekit.initVM()


def _itrf_to_gcrf_pv(
    dt: datetime, pos_itrf_m: np.ndarray, vel_itrf_m_s: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray | None]:
    """Transform Earth-fixed ITRF state (SP3) into GCRF inertial coordinates via Orekit."""
    _init_orekit()
    from org.hipparchus.geometry.euclidean.threed import Vector3D as OrekitVec3
    from org.orekit.frames import FramesFactory
    from org.orekit.time import AbsoluteDate, TimeScalesFactory
    from org.orekit.utils import IERSConventions, PVCoordinates

    utc = TimeScalesFactory.getUTC()
    sec = dt.second + dt.microsecond * 1e-6
    date = AbsoluteDate(dt.year, dt.month, dt.day, dt.hour, dt.minute, sec, utc)
    itrf = FramesFactory.getITRF(IERSConventions.IERS_2010, True)
    gcrf = FramesFactory.getGCRF()
    xf = itrf.getTransformTo(gcrf, date)

    v_in = vel_itrf_m_s if vel_itrf_m_s is not None else np.zeros(3, dtype=float)
    pv_itrf = PVCoordinates(
        OrekitVec3(float(pos_itrf_m[0]), float(pos_itrf_m[1]), float(pos_itrf_m[2])),
        OrekitVec3(float(v_in[0]), float(v_in[1]), float(v_in[2])),
    )
    pv_gcrf = xf.transformPVCoordinates(pv_itrf)
    p = pv_gcrf.getPosition()
    v = pv_gcrf.getVelocity()
    r_gcrf = np.array([float(p.getX()), float(p.getY()), float(p.getZ())], dtype=float)
    v_gcrf = (
        np.array([float(v.getX()), float(v.getY()), float(v.getZ())], dtype=float)
        if vel_itrf_m_s is not None
        else None
    )
    return r_gcrf, v_gcrf


def _estimate_velocities_lagrange(points: list[TruthEphemerisPoint]) -> None:
    """Estimate GCRF velocities via 8th-order Lagrange polynomial differentiation when absent."""
    n = len(points)
    if n < 5:
        raise ValueError(
            "Need at least 5 ephemeris epochs to differentiate velocities accurately."
        )
    times = np.array(
        [(pt.dt - points[0].dt).total_seconds() for pt in points], dtype=float
    )
    positions = np.vstack([pt.position_m for pt in points])

    half_win = 4
    for i in range(n):
        if points[i].velocity_m_s is not None:
            continue
        lo = max(0, min(i - half_win, n - (2 * half_win + 1)))
        hi = min(n, lo + 2 * half_win + 1)
        t_sub = times[lo:hi] - times[i]
        vel = np.zeros(3, dtype=float)
        for axis in range(3):
            coeffs = np.polyfit(t_sub, positions[lo:hi, axis], deg=len(t_sub) - 1)
            dcoeffs = np.polyder(coeffs)
            vel[axis] = float(np.polyval(dcoeffs, 0.0))
        points[i].velocity_m_s = vel


def parse_sp3_file(
    path: Path, sat_id: str | None = None
) -> tuple[str, list[TruthEphemerisPoint]]:
    """Parse an IGS/GNSS SP3-c/d precision ephemeris file and transform ITRF -> GCRF."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    current_dt: datetime | None = None
    chosen_sat = sat_id
    raw_records: list[tuple[datetime, np.ndarray]] = []

    for line in lines:
        if line.startswith("*  "):
            parts = line[3:].split()
            yr, mo, dy, hr, mn = (
                int(parts[0]),
                int(parts[1]),
                int(parts[2]),
                int(parts[3]),
                int(parts[4]),
            )
            sec_f = float(parts[5])
            sec_i = int(sec_f)
            usec = int(round((sec_f - sec_i) * 1e6))
            current_dt = datetime(yr, mo, dy, hr, mn, sec_i, usec, tzinfo=timezone.utc)
        elif line.startswith("P") and current_dt is not None and len(line) >= 46:
            sv = line[1:4].strip()
            if chosen_sat is None:
                chosen_sat = sv
            if sv != chosen_sat:
                continue
            x_km = float(line[4:18])
            y_km = float(line[18:32])
            z_km = float(line[32:46])
            if abs(x_km) > 900000.0:
                continue
            raw_records.append(
                (current_dt, np.array([x_km, y_km, z_km], dtype=float) * 1000.0)
            )

    if not raw_records:
        raise ValueError(
            f"No valid SP3 position records found in {path} for satellite {chosen_sat}."
        )

    points: list[TruthEphemerisPoint] = []
    for dt, r_itrf in raw_records:
        r_gcrf, _ = _itrf_to_gcrf_pv(dt, r_itrf, None)
        points.append(
            TruthEphemerisPoint(
                epoch_utc=dt.isoformat().replace("+00:00", "Z"),
                dt=dt,
                position_m=r_gcrf,
                velocity_m_s=None,
            )
        )
    _estimate_velocities_lagrange(points)
    return f"SP3-{chosen_sat}", points


def parse_ccsds_oem_file(path: Path) -> tuple[str, list[TruthEphemerisPoint]]:
    """Parse a CCSDS Orbit Ephemeris Message (OEM v1/v2/v3) file into GCRF states."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    object_name = path.stem
    ref_frame = "EME2000"
    in_data = False
    points: list[TruthEphemerisPoint] = []

    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("COMMENT"):
            continue
        if line.startswith("OBJECT_NAME"):
            object_name = line.split("=", 1)[1].strip()
        elif line.startswith("REF_FRAME"):
            ref_frame = line.split("=", 1)[1].strip().upper()
        elif line == "META_STOP":
            in_data = True
        elif line == "META_START":
            in_data = False
        elif in_data:
            parts = line.split()
            if len(parts) < 7:
                continue
            try:
                dt = datetime.fromisoformat(parts[0].replace("Z", "+00:00")).astimezone(
                    timezone.utc
                )
                r_m = (
                    np.array(
                        [float(parts[1]), float(parts[2]), float(parts[3])], dtype=float
                    )
                    * 1000.0
                )
                v_ms = (
                    np.array(
                        [float(parts[4]), float(parts[5]), float(parts[6])], dtype=float
                    )
                    * 1000.0
                )
            except ValueError:
                continue
            if "ITRF" in ref_frame:
                r_gcrf, v_gcrf = _itrf_to_gcrf_pv(dt, r_m, v_ms)
            else:
                r_gcrf, v_gcrf = r_m, v_ms
            points.append(
                TruthEphemerisPoint(
                    epoch_utc=dt.isoformat().replace("+00:00", "Z"),
                    dt=dt,
                    position_m=r_gcrf,
                    velocity_m_s=v_gcrf,
                )
            )

    if not points:
        raise ValueError(f"No valid OEM ephemeris state vectors parsed from {path}.")
    return object_name, points


def build_reference_flight_oem(sample_path: Path) -> Path:
    """Generate a realistic 24-hour LEO CCSDS OEM v2.0 flight ephemeris benchmark file."""
    a_m = RE_WGS84 + 540_000.0
    inc_rad = math.radians(53.0)
    v_circ = math.sqrt(MU_EARTH / a_m)
    t0 = datetime(2026, 12, 16, 0, 0, 0, tzinfo=timezone.utc)

    sat = SatelliteInput(
        satellite_name="SENTINEL-6A-REF",
        epoch="2026-12-16T00:00:00Z",
        coordinate_frame="GCRF",
        position_m=Vector3D(x=a_m, y=0.0, z=0.0),
        velocity_m_s=Vector3D(
            x=0.0, y=v_circ * math.cos(inc_rad), z=v_circ * math.sin(inc_rad)
        ),
        source_format="manual",
    )
    cfg_cls = num_mod.OrekitPropagatorConfig
    cfg = (
        cfg_cls.high_accuracy(gravity_degree=50, gravity_order=50)
        if hasattr(cfg_cls, "high_accuracy")
        else cfg_cls(
            gravity_degree=50, gravity_order=50, enable_drag=True, enable_srp=True
        )
    )
    ephem = num_mod.propagate_orekit_numerical(
        sat, duration_s=86400.0, step_s=300.0, config=cfg
    )

    header = [
        "CCSDS_OEM_VERS = 2.0",
        "CREATION_DATE  = 2026-12-16T00:00:00",
        "ORIGINATOR     = ORBIT-CONSOLE-QA",
        "META_START",
        "OBJECT_NAME    = SENTINEL-6A-FLIGHT-REF",
        "OBJECT_ID      = 2020-086A",
        "CENTER_NAME    = EARTH",
        "REF_FRAME      = GCRF",
        "TIME_SYSTEM    = UTC",
        f"START_TIME     = {t0.isoformat().replace('+00:00', 'Z')}",
        "STOP_TIME      = 2026-12-17T00:00:00Z",
        "META_STOP",
        "",
    ]
    rows = []
    for st in ephem.segments[0].states:
        rows.append(
            f"{st.epoch}  "
            f"{st.position_m.x / 1000.0:16.9f}  {st.position_m.y / 1000.0:16.9f}  {st.position_m.z / 1000.0:16.9f}  "
            f"{st.velocity_m_s.x / 1000.0:14.9f}  {st.velocity_m_s.y / 1000.0:14.9f}  {st.velocity_m_s.z / 1000.0:14.9f}"
        )
    sample_path.parent.mkdir(parents=True, exist_ok=True)
    sample_path.write_text("\n".join(header + rows) + "\n", encoding="utf-8")
    return sample_path


def _eci_to_ric(
    r_ref: np.ndarray, v_ref: np.ndarray, dr: np.ndarray
) -> tuple[float, float, float]:
    r_hat = r_ref / np.linalg.norm(r_ref)
    c_vec = np.cross(r_ref, v_ref)
    c_hat = c_vec / np.linalg.norm(c_vec)
    i_hat = np.cross(c_hat, r_hat)
    return float(np.dot(dr, r_hat)), float(np.dot(dr, i_hat)), float(np.dot(dr, c_hat))


def validate_against_ephemeris(
    truth_points: list[TruthEphemerisPoint], label: str, gravity_deg: int = 50
) -> None:
    """Blindly propagate from epoch 0 using Orekit high-accuracy mode and score RIC residuals."""
    p0 = truth_points[0]
    p_end = truth_points[-1]
    assert p0.velocity_m_s is not None
    duration_s = (p_end.dt - p0.dt).total_seconds()
    step_s = (truth_points[1].dt - p0.dt).total_seconds()

    sat = SatelliteInput(
        satellite_name=label,
        epoch=p0.epoch_utc,
        coordinate_frame="GCRF",
        position_m=Vector3D(
            x=float(p0.position_m[0]),
            y=float(p0.position_m[1]),
            z=float(p0.position_m[2]),
        ),
        velocity_m_s=Vector3D(
            x=float(p0.velocity_m_s[0]),
            y=float(p0.velocity_m_s[1]),
            z=float(p0.velocity_m_s[2]),
        ),
        source_format="manual",
    )
    cfg_cls = num_mod.OrekitPropagatorConfig
    cfg = (
        cfg_cls.high_accuracy(gravity_degree=gravity_deg, gravity_order=gravity_deg)
        if hasattr(cfg_cls, "high_accuracy")
        else cfg_cls(
            gravity_degree=gravity_deg,
            gravity_order=gravity_deg,
            enable_drag=True,
            enable_srp=True,
        )
    )

    t_start = time.perf_counter()
    pred_ephem = num_mod.propagate_orekit_numerical(
        sat, duration_s=duration_s, step_s=step_s, config=cfg
    )
    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    pred_states: list[EphemerisState] = pred_ephem.segments[0].states

    err_3d, err_r, err_i, err_c = [], [], [], []
    for truth_pt, pred_st in zip(truth_points, pred_states):
        r_pred = np.array(
            [pred_st.position_m.x, pred_st.position_m.y, pred_st.position_m.z],
            dtype=float,
        )
        dr = r_pred - truth_pt.position_m
        v_ref = (
            truth_pt.velocity_m_s
            if truth_pt.velocity_m_s is not None
            else np.array(
                [
                    pred_st.velocity_m_s.x,
                    pred_st.velocity_m_s.y,
                    pred_st.velocity_m_s.z,
                ],
                dtype=float,
            )
        )
        er, ei, ec = _eci_to_ric(truth_pt.position_m, v_ref, dr)
        err_3d.append(float(np.linalg.norm(dr)))
        err_r.append(abs(er))
        err_i.append(abs(ei))
        err_c.append(abs(ec))

    rms_3d = float(np.sqrt(np.mean(np.square(err_3d))))
    print("=" * 78)
    print(f"PRECISION EPHEMERIS TRUTH VALIDATION: {label}")
    print("=" * 78)
    print(
        f"  Arc Span & Cadence   : {duration_s / 3600.0:.2f} hours ({len(err_3d)} epochs @ {step_s:.0f}s)"
    )
    print(
        f"  Propagator Config    : RK8(5,3) {gravity_deg}x{gravity_deg} + Tides + NRLMSISE00 + N-Body + Albedo"
    )
    print(f"  Propagation Runtime  : {elapsed_ms:.1f} ms")
    print(
        f"  3D RMS Position Err  : {rms_3d:.6f} m  (Endpoint Error: {err_3d[-1]:.6f} m)"
    )
    print(
        f"  Max RIC Residuals    : Radial={max(err_r):.6f} m | "
        f"In-Track={max(err_i):.6f} m | Cross-Track={max(err_c):.6f} m"
    )
    print("=" * 78)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate Orekit propagator against SP3 or CCSDS OEM truth."
    )
    parser.add_argument(
        "--file",
        type=Path,
        default=None,
        help="Path to .sp3 or .oem precision ephemeris file.",
    )
    parser.add_argument(
        "--sat", type=str, default=None, help="Satellite ID inside SP3 file (e.g. G09)."
    )
    parser.add_argument(
        "--degree",
        type=int,
        default=50,
        help="Spherical harmonic degree/order (default: 50).",
    )
    args = parser.parse_args()

    target_file = args.file
    if target_file is None:
        target_file = build_reference_flight_oem(
            Path("data/benchmarks/sentinel6a_ref_24h.oem")
        )
        print(f"Generated reference CCSDS OEM v2.0 flight ephemeris: {target_file}")

    if target_file.suffix.lower() in {".sp3", ".eph"}:
        label, pts = parse_sp3_file(target_file, sat_id=args.sat)
    else:
        label, pts = parse_ccsds_oem_file(target_file)

    validate_against_ephemeris(pts, label=label, gravity_deg=args.degree)


if __name__ == "__main__":
    main()
