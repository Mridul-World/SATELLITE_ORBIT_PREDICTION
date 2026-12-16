"""Comprehensive System Accuracy, Multi-Engine & Physics Audit Suite."""

from __future__ import annotations

import dataclasses
import inspect
import math
import time
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np

from src.input_handlers.models import EphemerisState, SatelliteInput, Vector3D
from src.orbit.mission_v2 import (
    compute_hohmann_transfer,
    screen_conjunction,
    simulate_two_burn_transfer_orekit,
)
from src.propagation import numerical_propagator as num_mod
from src.propagation import tle_propagator as tle_mod

MU_EARTH = 3.986004418e14
RE_WGS84 = 6378137.0
J2_EARTH = 1.08262668e-3

ISS_TLE_L1 = "1 25544U 98067A   26349.50000000  .00016717  00000-0  30142-3 0  9994"
ISS_TLE_L2 = "2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.49815350482914"


def _build_high_fidelity_config() -> Any:
    """Instantiate OrekitPropagatorConfig with full perturbation suite enabled."""
    cfg_cls = getattr(num_mod, "OrekitPropagatorConfig")
    if dataclasses.is_dataclass(cfg_cls):
        field_names = {f.name for f in dataclasses.fields(cfg_cls)}
    elif hasattr(cfg_cls, "model_fields"):
        field_names = set(cfg_cls.model_fields.keys())
    else:
        field_names = set(inspect.signature(cfg_cls).parameters.keys())

    desired: dict[str, Any] = {
        "gravity_degree": 20,
        "gravity_order": 20,
        "enable_drag": True,
        "use_drag": True,
        "drag_coeff_cd": 2.2,
        "drag_area_m2": 10.0,
        "enable_srp": True,
        "use_srp": True,
        "srp_coeff_cr": 1.3,
        "srp_area_m2": 10.0,
        "enable_third_body": True,
        "use_third_body": True,
        "include_sun": True,
        "include_moon": True,
        "enable_solid_tides": True,
        "use_solid_tides": True,
        "enable_relativity": True,
        "use_relativity": True,
    }
    kwargs = {k: v for k, v in desired.items() if k in field_names}
    return cfg_cls(**kwargs)


def _eci_to_ric(
    r_ref: np.ndarray, v_ref: np.ndarray, dr: np.ndarray
) -> tuple[float, float, float]:
    r_hat = r_ref / np.linalg.norm(r_ref)
    h_vec = np.cross(r_ref, v_ref)
    c_hat = h_vec / np.linalg.norm(h_vec)
    i_hat = np.cross(c_hat, r_hat)
    return float(np.dot(dr, r_hat)), float(np.dot(dr, i_hat)), float(np.dot(dr, c_hat))


def section_1_architecture_inventory() -> Any:
    print("=" * 78)
    print("1. SYSTEM ARCHITECTURE: 4 PROPAGATION ENGINES & FORCE MODELS")
    print("=" * 78)
    cfg = _build_high_fidelity_config()
    print("  Available Propagators:")
    print(
        "    1. propagate_tle                -> Vallado SGP4/SDP4 (Orekit TLEPropagator)"
    )
    print(
        "    2. propagate_orekit_numerical   -> Dormand-Prince RK8(5,3) High-Precision"
    )
    print(
        "    3. propagate_orekit_dsst        -> Draper Semianalytical Satellite Theory (DSST)"
    )
    print(
        "    4. propagate_orekit_analytical  -> Eckstein-Hechler (J2-J6) & Brouwer-Lyddane"
    )
    print("\n  High-Fidelity OrekitPropagatorConfig Parameters:")
    if dataclasses.is_dataclass(cfg):
        items = dataclasses.asdict(cfg).items()
    elif hasattr(cfg, "model_dump"):
        items = cfg.model_dump().items()
    else:
        items = vars(cfg).items()
    for k, v in items:
        print(f"    - {k:<24}: {v}")
    print()
    return cfg


def section_2_sgp4_reference_validation() -> None:
    from sgp4.api import Satrec, jday

    print("=" * 78)
    print("2. OREKIT SGP4 vs. INDEPENDENT PYTHON-SGP4 REFERENCE (24-HOUR ARC)")
    print("=" * 78)
    t0 = datetime(2026, 12, 15, 12, 0, 0, tzinfo=timezone.utc)
    sat_in = SatelliteInput(
        satellite_name="ISS (ZARYA)",
        epoch="2026-12-15T12:00:00Z",
        coordinate_frame="TEME",
        tle_line1=ISS_TLE_L1,
        tle_line2=ISS_TLE_L2,
        source_format="tle",
    )
    t_start = time.perf_counter()
    series = tle_mod.propagate_tle(sat_in, duration_s=86400.0, step_s=60.0)
    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    states = series.segments[0].states

    satrec = Satrec.twoline2rv(ISS_TLE_L1, ISS_TLE_L2)
    err_3d, err_r, err_i, err_c, err_v = [], [], [], [], []
    for idx, st in enumerate(states):
        dt = t0 + timedelta(seconds=idx * 60.0)
        jd, fr = jday(dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second)
        code, r_km, v_kms = satrec.sgp4(jd, fr)
        if code != 0:
            continue
        r_ref = np.array(r_km, dtype=float) * 1000.0
        v_ref = np.array(v_kms, dtype=float) * 1000.0
        r_ork = np.array(
            [st.position_m.x, st.position_m.y, st.position_m.z], dtype=float
        )
        v_ork = np.array(
            [st.velocity_m_s.x, st.velocity_m_s.y, st.velocity_m_s.z], dtype=float
        )
        dr = r_ork - r_ref
        r_e, i_e, c_e = _eci_to_ric(r_ref, v_ref, dr)
        err_3d.append(float(np.linalg.norm(dr)))
        err_r.append(abs(r_e))
        err_i.append(abs(i_e))
        err_c.append(abs(c_e))
        err_v.append(float(np.linalg.norm(v_ork - v_ref)) * 1000.0)

    print(f"  Samples: {len(err_3d)} | Runtime: {elapsed_ms:.1f} ms")
    print(
        f"  3D RMS Position Diff : {np.sqrt(np.mean(np.square(err_3d))):.6f} m (Max: {np.max(err_3d):.6f} m)"
    )
    print(
        f"  Max RIC Breakdown    : R={max(err_r):.6f} m | I={max(err_i):.6f} m | C={max(err_c):.6f} m"
    )
    print(f"  3D RMS Velocity Diff : {np.sqrt(np.mean(np.square(err_v))):.6f} mm/s\n")


def section_3_full_force_j2_and_multi_engine(cfg: Any) -> None:
    print("=" * 78)
    print(
        "3. FULL-FORCE NUMERICAL (20x20 + DRAG + SRP + 3RD-BODY) vs. DSST & ANALYTICAL"
    )
    print("=" * 78)
    alt_km = 500.0
    a_m = RE_WGS84 + alt_km * 1000.0
    inc_deg = 51.6
    inc_rad = math.radians(inc_deg)
    v_circ = math.sqrt(MU_EARTH / a_m)

    sat = SatelliteInput(
        satellite_name="LEO-500KM-BENCH",
        epoch="2026-12-16T00:00:00Z",
        coordinate_frame="GCRF",
        position_m=Vector3D(x=a_m, y=0.0, z=0.0),
        velocity_m_s=Vector3D(
            x=0.0, y=v_circ * math.cos(inc_rad), z=v_circ * math.sin(inc_rad)
        ),
        mass_kg=500.0,
        source_format="manual",
    )

    # A. Two-body baseline
    t0 = time.perf_counter()
    res_2b = num_mod.propagate_orekit_numerical(sat, duration_s=86400.0, step_s=60.0)
    t_2b_ms = (time.perf_counter() - t0) * 1000.0

    # B. Full-force high-fidelity numerical
    t0 = time.perf_counter()
    res_hf = num_mod.propagate_orekit_numerical(
        sat, duration_s=86400.0, step_s=60.0, config=cfg
    )
    t_hf_ms = (time.perf_counter() - t0) * 1000.0
    st_hf = res_hf.segments[0].states
    forces_hf = res_hf.segments[0].metadata.get("force_models", [])

    # C. DSST Semianalytical
    t0 = time.perf_counter()
    res_dsst = num_mod.propagate_orekit_dsst(
        sat, duration_s=86400.0, step_s=60.0, config=cfg
    )
    t_dsst_ms = (time.perf_counter() - t0) * 1000.0
    st_dsst = res_dsst.segments[0].states

    # D. Analytical Zonal Harmonics
    t0 = time.perf_counter()
    res_ana = num_mod.propagate_orekit_analytical(
        sat, duration_s=86400.0, step_s=60.0, config=cfg
    )
    t_ana_ms = (time.perf_counter() - t0) * 1000.0
    st_ana = res_ana.segments[0].states

    # Verify J2 nodal regression rate on High-Fidelity Numerical
    n_rad_s = math.sqrt(MU_EARTH / (a_m**3))
    omega_dot_theory = (
        (-1.5 * J2_EARTH * ((RE_WGS84 / a_m) ** 2) * n_rad_s * math.cos(inc_rad))
        * (180.0 / math.pi)
        * 86400.0
    )

    raans = []
    for st in st_hf:
        r = np.array([st.position_m.x, st.position_m.y, st.position_m.z], dtype=float)
        v = np.array(
            [st.velocity_m_s.x, st.velocity_m_s.y, st.velocity_m_s.z], dtype=float
        )
        h = np.cross(r, v)
        raans.append(math.degrees(math.atan2(h[0], -h[1])))
    raan_unwrapped = np.unwrap(np.radians(raans)) * (180.0 / math.pi)
    omega_dot_hf = float(raan_unwrapped[-1] - raan_unwrapped[0])
    j2_err_pct = abs(omega_dot_hf - omega_dot_theory) / abs(omega_dot_theory) * 100.0

    def _rms_km(s_a: list[Any], s_b: list[Any]) -> tuple[float, float]:
        d = [
            math.sqrt(
                (a.position_m.x - b.position_m.x) ** 2
                + (a.position_m.y - b.position_m.y) ** 2
                + (a.position_m.z - b.position_m.z) ** 2
            )
            / 1000.0
            for a, b in zip(s_a, s_b)
        ]
        return float(np.sqrt(np.mean(np.square(d)))), float(d[-1])

    rms_dsst, end_dsst = _rms_km(st_hf, st_dsst)
    rms_ana, end_ana = _rms_km(st_hf, st_ana)
    rms_2b, end_2b = _rms_km(st_hf, res_2b.segments[0].states)

    print(f"  Active Force Models  : {', '.join(forces_hf)}")
    print(f"  Analytical J2 dRAAN  : {omega_dot_theory:+.4f} deg/day")
    print(
        f"  Orekit HF dRAAN      : {omega_dot_hf:+.4f} deg/day (Diff vs 1st-order theory: {j2_err_pct:.2f}%)"
    )
    print("\n  24-Hour Engine Comparison (vs. Full-Force RK8(5,3) Reference):")
    print(f"    - RK8(5,3) Full-Force: {t_hf_ms:7.1f} ms | Reference Trajectory")
    print(
        f"    - DSST Semianalytical: {t_dsst_ms:7.1f} ms | 24h RMS={rms_dsst:6.3f} km | 24h End={end_dsst:6.3f} km"
    )
    print(
        f"    - Analytical J2-J6   : {t_ana_ms:7.1f} ms | 24h RMS={rms_ana:6.3f} km | 24h End={end_ana:6.3f} km"
    )
    print(
        f"    - Two-Body Keplerian : {t_2b_ms:7.1f} ms | 24h RMS={rms_2b:6.3f} km | 24h End={end_2b:6.3f} km\n"
    )


def section_4_v2_astrodynamics_closure() -> None:
    print("=" * 78)
    print("4. v2.0 ASTRODYNAMICS CLOSURE (HOHMANN BURNS & GOLDEN-SECTION TCA)")
    print("=" * 78)
    plan = compute_hohmann_transfer(
        initial_alt_km=400.0, target_alt_km=800.0, initial_mass_kg=500.0, isp_s=300.0
    )
    series = simulate_two_burn_transfer_orekit(
        plan=plan,
        epoch_utc="2026-12-16T00:00:00Z",
        inclination_deg=51.6,
        burn1_delay_s=300.0,
        post_burn_coast_s=3600.0,
        step_s=30.0,
    )
    states = series.segments[0].states
    coast_alts = [
        math.sqrt(st.position_m.x**2 + st.position_m.y**2 + st.position_m.z**2) / 1000.0
        - RE_WGS84 / 1000.0
        for st in states[-60:]
    ]
    mean_alt = float(np.mean(coast_alts))

    t0 = datetime(2026, 12, 16, 0, 0, 0, tzinfo=timezone.utc)
    true_tca_s = 1837.42
    true_miss_km = 2.500
    p_states, s_states, epochs = [], [], []
    for i in range(61):
        ts = i * 60.0
        dt = t0 + timedelta(seconds=ts)
        epochs.append(dt)
        p_states.append(
            EphemerisState(
                epoch=dt.isoformat().replace("+00:00", "Z"),
                position_m=Vector3D(x=7000e3, y=7500.0 * (ts - true_tca_s), z=0.0),
                velocity_m_s=Vector3D(x=0.0, y=7500.0, z=0.0),
            )
        )
        s_states.append(
            EphemerisState(
                epoch=dt.isoformat().replace("+00:00", "Z"),
                position_m=Vector3D(
                    x=7000e3 + true_miss_km * 1000.0,
                    y=0.0,
                    z=7500.0 * (ts - true_tca_s),
                ),
                velocity_m_s=Vector3D(x=0.0, y=0.0, z=7500.0),
            )
        )

    conj = screen_conjunction(
        primary_states=p_states,
        primary_epochs=epochs,
        primary_frame="GCRF",
        secondary_states=s_states,
        secondary_epochs=epochs,
        secondary_frame="GCRF",
        num_samples=120,
    )
    print(
        f"  Hohmann 400->800 km  : Mean Final Alt={mean_alt:.2f} km (Target=800.00 km, Error={abs(mean_alt - 800.0):.2f} km)"
    )
    print(
        f"  Golden-Section TCA   : Timing Error={abs(conj.tca_offset_s - true_tca_s) * 1000.0:.2f} ms | Miss Error={abs(conj.min_range_km - true_miss_km) * 1000.0:.4f} m"
    )
    print("=" * 78)


if __name__ == "__main__":
    cfg_hf = section_1_architecture_inventory()
    section_2_sgp4_reference_validation()
    section_3_full_force_j2_and_multi_engine(cfg_hf)
    section_4_v2_astrodynamics_closure()
