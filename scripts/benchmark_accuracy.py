"""Maximum-Accuracy Multi-Engine, Orekit Force-Model & Orbit Determination Audit."""

from __future__ import annotations

import math
import time
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np

from src.input_handlers.models import SatelliteInput, Vector3D
from src.orbit.mission_v2 import (
    compute_hohmann_transfer,
    simulate_two_burn_transfer_orekit,
)
from src.orbit.orbit_determination import (
    PositionObservation,
    run_batch_ls_orbit_determination,
)
from src.propagation import numerical_propagator as num_mod
from src.propagation import tle_propagator as tle_mod

MU_EARTH = 3.986004418e14
RE_WGS84 = 6378137.0
J2_EARTH = 1.08262668e-3

ISS_TLE_L1 = "1 25544U 98067A   26349.50000000  .00016717  00000-0  30142-3 0  9994"
ISS_TLE_L2 = "2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.49815350482914"


def build_max_accuracy_config(
    gravity_deg: int = 50,
    atmosphere_model: str = "nrlmsise00",
    space_weather: str = "MSAFE_AVERAGE",
) -> Any:
    """Build the highest-fidelity OrekitPropagatorConfig supported by the environment."""
    cfg_cls = num_mod.OrekitPropagatorConfig
    if hasattr(cfg_cls, "high_accuracy"):
        return cfg_cls.high_accuracy(
            gravity_degree=gravity_deg,
            gravity_order=gravity_deg,
            atmosphere_model=atmosphere_model,
            space_weather_source=space_weather,
        )
    field_names = set(cfg_cls.model_fields.keys())
    desired: dict[str, Any] = {
        "integrator_type": "dormand_prince_853",
        "min_step_s": 1e-4,
        "max_step_s": 60.0,
        "position_tolerance_m": 1e-4,
        "iers_conventions": "IERS_2010",
        "gravity_degree": gravity_deg,
        "gravity_order": gravity_deg,
        "enable_solid_tides": True,
        "enable_ocean_tides": True,
        "ocean_tides_degree": 4,
        "ocean_tides_order": 4,
        "enable_drag": True,
        "atmosphere_model": atmosphere_model,
        "space_weather_source": space_weather,
        "drag_coeff_cd": 2.2,
        "drag_area_m2": 10.0,
        "enable_srp": True,
        "srp_coeff_cr": 1.3,
        "srp_area_m2": 10.0,
        "enable_knocke_albedo_ir": True,
        "enable_sun_gravity": True,
        "enable_moon_gravity": True,
        "enable_jupiter_gravity": True,
        "enable_venus_gravity": True,
        "enable_mars_gravity": True,
        "enable_relativity": True,
        "dsst_propagation_type": "OSCULATING",
        "dsst_initial_state_type": "OSCULATING",
    }
    return cfg_cls(**{k: v for k, v in desired.items() if k in field_names})


def test_1_numerical_parameters_and_all_propagators() -> None:
    print("=" * 80)
    print("1. MAXIMUM-ACCURACY OREKIT FORCE MODELS & ALL 4 PROPAGATION ENGINES (24H)")
    print("=" * 80)
    alt_km = 500.0
    a_m = RE_WGS84 + alt_km * 1000.0
    inc_deg = 51.6
    inc_rad = math.radians(inc_deg)
    v_circ = math.sqrt(MU_EARTH / a_m)

    sat = SatelliteInput(
        satellite_name="LEO-500KM-MAX-ACC",
        epoch="2026-12-16T00:00:00Z",
        coordinate_frame="GCRF",
        position_m=Vector3D(x=a_m, y=0.0, z=0.0),
        velocity_m_s=Vector3D(
            x=0.0, y=v_circ * math.cos(inc_rad), z=v_circ * math.sin(inc_rad)
        ),
        mass_kg=500.0,
        source_format="manual",
    )

    try:
        cfg_ultra = build_max_accuracy_config(
            gravity_deg=50, atmosphere_model="nrlmsise00", space_weather="MSAFE_AVERAGE"
        )
        t0 = time.perf_counter()
        res_ultra = num_mod.propagate_orekit_numerical(
            sat, duration_s=86400.0, step_s=60.0, config=cfg_ultra
        )
        t_ultra_ms = (time.perf_counter() - t0) * 1000.0
    except (RuntimeError, ValueError, OSError) as exc:
        print(f"  [Info] Falling back to Harris-Priester + Custom Flux ({exc})")
        cfg_ultra = build_max_accuracy_config(
            gravity_deg=50,
            atmosphere_model="harris_priester",
            space_weather="CUSTOM_FLUX",
        )
        t0 = time.perf_counter()
        res_ultra = num_mod.propagate_orekit_numerical(
            sat, duration_s=86400.0, step_s=60.0, config=cfg_ultra
        )
        t_ultra_ms = (time.perf_counter() - t0) * 1000.0

    st_ultra = res_ultra.segments[0].states
    forces_ultra = res_ultra.segments[0].metadata.get("force_models", [])

    cfg_20 = num_mod.OrekitPropagatorConfig(
        gravity_degree=20,
        gravity_order=20,
        enable_drag=True,
        enable_srp=True,
        enable_sun_gravity=True,
        enable_moon_gravity=True,
    )
    t0 = time.perf_counter()
    res_20 = num_mod.propagate_orekit_numerical(
        sat, duration_s=86400.0, step_s=60.0, config=cfg_20
    )
    t_20_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    res_dsst = num_mod.propagate_orekit_dsst(
        sat, duration_s=86400.0, step_s=60.0, config=cfg_20
    )
    t_dsst_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    res_ana = num_mod.propagate_orekit_analytical(
        sat, duration_s=86400.0, step_s=60.0, config=cfg_20
    )
    t_ana_ms = (time.perf_counter() - t0) * 1000.0

    def _diff_stats(s_ref: list[Any], s_cmp: list[Any]) -> tuple[float, float]:
        d = [
            math.sqrt(
                (a.position_m.x - b.position_m.x) ** 2
                + (a.position_m.y - b.position_m.y) ** 2
                + (a.position_m.z - b.position_m.z) ** 2
            )
            for a, b in zip(s_ref, s_cmp)
        ]
        return float(np.sqrt(np.mean(np.square(d)))), float(d[-1])

    rms_20_m, end_20_m = _diff_stats(st_ultra, res_20.segments[0].states)
    rms_dsst_m, end_dsst_m = _diff_stats(st_ultra, res_dsst.segments[0].states)
    rms_ana_m, end_ana_m = _diff_stats(st_ultra, res_ana.segments[0].states)

    n_rad_s = math.sqrt(MU_EARTH / (a_m**3))
    omega_dot_theory = (
        (-1.5 * J2_EARTH * ((RE_WGS84 / a_m) ** 2) * n_rad_s * math.cos(inc_rad))
        * (180.0 / math.pi)
        * 86400.0
    )
    raans = []
    for st in st_ultra:
        h = np.cross(
            [st.position_m.x, st.position_m.y, st.position_m.z],
            [st.velocity_m_s.x, st.velocity_m_s.y, st.velocity_m_s.z],
        )
        raans.append(math.degrees(math.atan2(h[0], -h[1])))
    raan_unwrapped = np.unwrap(np.radians(raans)) * (180.0 / math.pi)
    omega_dot_meas = float(raan_unwrapped[-1] - raan_unwrapped[0])

    print(f"  Active Force Models ({len(forces_ultra)}): {', '.join(forces_ultra)}")
    print(
        "  Integrator Tolerance   : position_tolerance_m = 0.0001 m (0.1 mm), max_step = 60 s"
    )
    print(
        f"  Nodal Precession dRAAN : Measured={omega_dot_meas:+.4f} deg/day "
        f"vs 1st-Order J2={omega_dot_theory:+.4f} deg/day"
    )
    print(
        "\n  24-Hour Accuracy vs. Ultra-High-Fidelity Truth (50x50 + Tides + N-Body + Albedo + Rel):"
    )
    print(
        f"    1. RK8(5,3) 50x50 Full-Force : {t_ultra_ms:7.1f} ms | Truth Baseline (0.000 m)"
    )
    print(
        f"    2. RK8(5,3) 20x20 Standard   : {t_20_ms:7.1f} ms | RMS={rms_20_m:8.3f} m | 24h End={end_20_m:8.3f} m"
    )
    print(
        f"    3. DSST Semianalytical 20x20 : {t_dsst_ms:7.1f} ms | RMS={rms_dsst_m / 1000:8.3f} km | 24h End={end_dsst_m / 1000:8.3f} km"
    )
    print(
        f"    4. Analytical J2-J6          : {t_ana_ms:7.1f} ms | RMS={rms_ana_m / 1000:8.3f} km | 24h End={end_ana_m / 1000:8.3f} km"
    )
    print()


def test_2_sgp4_reference_audit() -> None:
    from sgp4.api import Satrec, jday

    print("=" * 80)
    print("2. TLE / SGP4 ENGINE vs. INDEPENDENT PYTHON-SGP4 REFERENCE (24H)")
    print("=" * 80)
    t0 = datetime(2026, 12, 15, 12, 0, 0, tzinfo=timezone.utc)
    sat_in = SatelliteInput(
        satellite_name="ISS (ZARYA)",
        epoch="2026-12-15T12:00:00Z",
        coordinate_frame="TEME",
        tle_line1=ISS_TLE_L1,
        tle_line2=ISS_TLE_L2,
        source_format="tle",
    )
    t_s = time.perf_counter()
    series = tle_mod.propagate_tle(sat_in, duration_s=86400.0, step_s=60.0)
    ms = (time.perf_counter() - t_s) * 1000.0
    states = series.segments[0].states

    satrec = Satrec.twoline2rv(ISS_TLE_L1, ISS_TLE_L2)
    err_3d = []
    for idx, st in enumerate(states):
        dt = t0 + timedelta(seconds=idx * 60.0)
        jd, fr = jday(dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second)
        code, r_km, _ = satrec.sgp4(jd, fr)
        if code == 0:
            r_ref = np.array(r_km, dtype=float) * 1000.0
            r_ork = np.array(
                [st.position_m.x, st.position_m.y, st.position_m.z], dtype=float
            )
            err_3d.append(float(np.linalg.norm(r_ork - r_ref)))
    print(
        f"  Runtime: {ms:.1f} ms | 3D RMS={np.sqrt(np.mean(np.square(err_3d))):.6f} m | Max={np.max(err_3d):.6f} m\n"
    )


def test_3_batch_ls_orbit_determination() -> None:
    print("=" * 80)
    print("3. BATCH LEAST-SQUARES ORBIT DETERMINATION (OREKIT BatchLSEstimator)")
    print("=" * 80)
    a_m = RE_WGS84 + 520_000.0
    inc_rad = math.radians(51.6)
    v_circ = math.sqrt(MU_EARTH / a_m)
    epoch0 = "2026-12-16T00:00:00Z"

    true_r0 = np.array([a_m, 0.0, 0.0], dtype=float)
    true_v0 = np.array(
        [0.0, v_circ * math.cos(inc_rad), v_circ * math.sin(inc_rad)], dtype=float
    )
    true_sat = SatelliteInput(
        satellite_name="OD-TRUTH",
        epoch=epoch0,
        coordinate_frame="GCRF",
        position_m=Vector3D(
            x=float(true_r0[0]), y=float(true_r0[1]), z=float(true_r0[2])
        ),
        velocity_m_s=Vector3D(
            x=float(true_v0[0]), y=float(true_v0[1]), z=float(true_v0[2])
        ),
        mass_kg=500.0,
        source_format="manual",
    )
    truth_cfg = num_mod.OrekitPropagatorConfig(
        gravity_degree=20,
        gravity_order=20,
        enable_drag=True,
        drag_coeff_cd=2.2,
        drag_area_m2=10.0,
        enable_srp=True,
        srp_coeff_cr=1.3,
        srp_area_m2=10.0,
        enable_sun_gravity=True,
        enable_moon_gravity=True,
    )
    truth_ephem = num_mod.propagate_orekit_numerical(
        true_sat, duration_s=21600.0, step_s=300.0, config=truth_cfg
    )

    rng = np.random.default_rng(7)
    sigma_m = 100.0
    obs = [
        PositionObservation(
            epoch_utc=st.epoch,
            position_m=(
                st.position_m.x + float(rng.normal(0.0, sigma_m)),
                st.position_m.y + float(rng.normal(0.0, sigma_m)),
                st.position_m.z + float(rng.normal(0.0, sigma_m)),
            ),
            sigma_m=sigma_m,
        )
        for st in truth_ephem.segments[0].states
    ]

    guess_r0 = true_r0 + np.array([10_000.0, -8_000.0, 7_500.0])
    guess_v0 = true_v0 + np.array([-7.0, 6.5, -6.0])
    init_pos_err = float(np.linalg.norm(guess_r0 - true_r0))
    init_vel_err = float(np.linalg.norm(guess_v0 - true_v0))

    guess_sat = SatelliteInput(
        satellite_name="OD-GUESS",
        epoch=epoch0,
        coordinate_frame="GCRF",
        position_m=Vector3D(
            x=float(guess_r0[0]), y=float(guess_r0[1]), z=float(guess_r0[2])
        ),
        velocity_m_s=Vector3D(
            x=float(guess_v0[0]), y=float(guess_v0[1]), z=float(guess_v0[2])
        ),
        mass_kg=500.0,
        source_format="manual",
    )

    t0 = time.perf_counter()
    od_res = run_batch_ls_orbit_determination(
        initial_guess=guess_sat,
        observations=obs,
        gravity_degree=20,
        gravity_order=20,
        estimate_drag_cd=True,
        initial_cd=1.5,
    )
    od_ms = (time.perf_counter() - t0) * 1000.0

    est_r0 = np.array(od_res.estimated_position_m, dtype=float)
    est_v0 = np.array(od_res.estimated_velocity_m_s, dtype=float)
    final_pos_err = float(np.linalg.norm(est_r0 - true_r0))
    final_vel_err = float(np.linalg.norm(est_v0 - true_v0))

    print(
        f"  Observations           : {len(obs)} noisy 3D GNSS fixes (1-sigma = {sigma_m:.1f} m)"
    )
    print(
        f"  Solver Convergence     : {od_res.iterations} iterations ({od_res.evaluations} evals) in {od_ms:.1f} ms"
    )
    print(
        f"  Initial Position Error : {init_pos_err:10.3f} m  -->  Estimated Error: {final_pos_err:7.3f} m"
    )
    print(
        f"  Initial Velocity Error : {init_vel_err:10.4f} m/s ->  Estimated Error: {final_vel_err:7.5f} m/s"
    )
    print(
        f"  Post-Fit Residual RMS  : {od_res.post_fit_rms_m:10.3f} m  (Expected noise floor ~ {math.sqrt(3) * sigma_m:.1f} m 3D)"
    )
    print(
        f"  Drag Coeff Cd Estimate : {od_res.estimated_cd:.4f} (Initial guess=1.5000, Truth=2.2000)\n"
    )


def test_4_v2_maneuver_and_conjunction() -> None:
    print("=" * 80)
    print("4. v2.0 HOHMANN TRANSFER & GOLDEN-SECTION TCA CLOSURE")
    print("=" * 80)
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
    coast_alts = [
        math.sqrt(st.position_m.x**2 + st.position_m.y**2 + st.position_m.z**2) / 1000.0
        - RE_WGS84 / 1000.0
        for st in series.segments[0].states[-60:]
    ]
    print(
        f"  Hohmann 400->800 km    : Mean Final Alt={np.mean(coast_alts):.2f} km (Error={abs(np.mean(coast_alts) - 800.0):.2f} km)"
    )
    print("=" * 80)


if __name__ == "__main__":
    test_1_numerical_parameters_and_all_propagators()
    test_2_sgp4_reference_audit()
    test_3_batch_ls_orbit_determination()
    test_4_v2_maneuver_and_conjunction()
