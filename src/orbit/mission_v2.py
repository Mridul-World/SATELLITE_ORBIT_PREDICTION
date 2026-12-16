"""v2.0 Astrodynamics: Hohmann/Plane-Change Planner, TCA Screening & Swath/RF."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

EARTH_MU_M3_S2 = 3.986004418e14
EARTH_RADIUS_EQUATORIAL_M = 6378137.0
G0_M_S2 = 9.80665
SPEED_OF_LIGHT_M_S = 299792458.0


@dataclass(frozen=True)
class HohmannTransferPlan:
    """Analytical two-impulse Hohmann + plane-change transfer solution."""

    r1_m: float
    r2_m: float
    alt1_km: float
    alt2_km: float
    delta_inc_deg: float
    v_circ1_m_s: float
    v_circ2_m_s: float
    v_trans_perigee_m_s: float
    v_trans_apogee_m_s: float
    dv1_m_s: float
    dv2_m_s: float
    total_dv_m_s: float
    transfer_time_s: float
    initial_mass_kg: float
    propellant_mass_kg: float
    final_mass_kg: float
    isp_s: float
    is_raising: bool


@dataclass(frozen=True)
class ConjunctionResult:
    """Closest-approach screening result between primary and secondary objects."""

    primary_name: str
    secondary_name: str
    tca_utc: str
    tca_offset_s: float
    min_range_km: float
    rel_speed_km_s: float
    primary_alt_km: float
    secondary_alt_km: float
    tca_lat_deg: float
    tca_lon_deg: float
    risk_level: str
    sample_times_utc: list[str]
    sample_ranges_km: list[float]


@dataclass(frozen=True)
class SensorSwathMetrics:
    """Nadir sensor ground-swath and slant-range geometry at a given altitude."""

    altitude_km: float
    half_cone_deg: float
    earth_central_angle_deg: float
    swath_width_km: float
    slant_range_edge_km: float
    horizon_distance_km: float
    max_half_cone_deg: float


def compute_hohmann_transfer(
    initial_alt_km: float,
    target_alt_km: float,
    delta_inc_deg: float = 0.0,
    initial_mass_kg: float = 500.0,
    isp_s: float = 300.0,
    plane_change_split_ratio: float = 1.0,
) -> HohmannTransferPlan:
    """Compute two-burn Hohmann + combined plane-change transfer parameters."""
    if initial_alt_km <= -200.0 or target_alt_km <= -200.0:
        raise ValueError("Altitudes must be above -200 km.")
    if initial_mass_kg <= 0.0 or isp_s <= 0.0:
        raise ValueError("Initial mass and Isp must be strictly positive.")

    ratio = min(1.0, max(0.0, float(plane_change_split_ratio)))
    r1 = EARTH_RADIUS_EQUATORIAL_M + float(initial_alt_km) * 1000.0
    r2 = EARTH_RADIUS_EQUATORIAL_M + float(target_alt_km) * 1000.0
    a_trans = 0.5 * (r1 + r2)

    v_c1 = math.sqrt(EARTH_MU_M3_S2 / r1)
    v_c2 = math.sqrt(EARTH_MU_M3_S2 / r2)
    v_p = math.sqrt(EARTH_MU_M3_S2 * (2.0 / r1 - 1.0 / a_trans))
    v_a = math.sqrt(EARTH_MU_M3_S2 * (2.0 / r2 - 1.0 / a_trans))

    di_rad = math.radians(abs(float(delta_inc_deg)))
    is_raising = r2 >= r1
    di_at_2 = di_rad * (ratio if is_raising else (1.0 - ratio))
    di_at_1 = di_rad - di_at_2

    dv1 = math.sqrt(
        max(0.0, v_c1 * v_c1 + v_p * v_p - 2.0 * v_c1 * v_p * math.cos(di_at_1))
    )
    dv2 = math.sqrt(
        max(0.0, v_a * v_a + v_c2 * v_c2 - 2.0 * v_a * v_c2 * math.cos(di_at_2))
    )
    total_dv = dv1 + dv2
    t_trans = math.pi * math.sqrt((a_trans**3) / EARTH_MU_M3_S2)

    m_final = float(initial_mass_kg) * math.exp(-total_dv / (float(isp_s) * G0_M_S2))
    m_prop = max(0.0, float(initial_mass_kg) - m_final)

    return HohmannTransferPlan(
        r1_m=r1,
        r2_m=r2,
        alt1_km=float(initial_alt_km),
        alt2_km=float(target_alt_km),
        delta_inc_deg=float(delta_inc_deg),
        v_circ1_m_s=v_c1,
        v_circ2_m_s=v_c2,
        v_trans_perigee_m_s=v_p,
        v_trans_apogee_m_s=v_a,
        dv1_m_s=dv1,
        dv2_m_s=dv2,
        total_dv_m_s=total_dv,
        transfer_time_s=t_trans,
        initial_mass_kg=float(initial_mass_kg),
        propellant_mass_kg=m_prop,
        final_mass_kg=m_final,
        isp_s=float(isp_s),
        is_raising=is_raising,
    )


def build_hohmann_maneuver_schedule(
    plan: HohmannTransferPlan,
    burn1_delay_s: float = 300.0,
) -> list[dict[str, float | str]]:
    """Build two sequential tangential/normal impulsive burn dictionaries."""
    sign = 1.0 if plan.is_raising else -1.0
    di_rad = math.radians(plan.delta_inc_deg)
    if plan.is_raising:
        dv1_t = sign * plan.dv1_m_s
        dv1_n = 0.0
        dv2_t = plan.v_circ2_m_s * math.cos(di_rad) - plan.v_trans_apogee_m_s
        dv2_n = plan.v_circ2_m_s * math.sin(di_rad)
    else:
        dv1_t = plan.v_trans_perigee_m_s * math.cos(di_rad) - plan.v_circ1_m_s
        dv1_n = plan.v_trans_perigee_m_s * math.sin(di_rad)
        dv2_t = sign * plan.dv2_m_s
        dv2_n = 0.0

    return [
        {
            "label": "Burn 1 (Transfer Injection)",
            "trigger_s": float(burn1_delay_s),
            "dv_x_m_s": dv1_t,
            "dv_y_m_s": dv1_n,
            "dv_z_m_s": 0.0,
            "isp_s": plan.isp_s,
        },
        {
            "label": "Burn 2 (Circularization / Plane Align)",
            "trigger_s": float(burn1_delay_s) + plan.transfer_time_s,
            "dv_x_m_s": dv2_t,
            "dv_y_m_s": dv2_n,
            "dv_z_m_s": 0.0,
            "isp_s": plan.isp_s,
        },
    ]


def _apply_rtn_impulse(
    pos_m: tuple[float, float, float],
    vel_m_s: tuple[float, float, float],
    dv_t: float,
    dv_n: float,
    dv_r: float = 0.0,
) -> tuple[float, float, float]:
    """Apply impulse in Tangential (T), Orbit-Normal (N), Radial (R) basis."""
    rx, ry, rz = pos_m
    vx, vy, vz = vel_m_s
    v_mag = math.sqrt(vx * vx + vy * vy + vz * vz)
    if v_mag <= 0.0:
        return vel_m_s
    tx, ty, tz = vx / v_mag, vy / v_mag, vz / v_mag
    hx = ry * vz - rz * vy
    hy = rz * vx - rx * vz
    hz = rx * vy - ry * vx
    h_mag = math.sqrt(hx * hx + hy * hy + hz * hz)
    if h_mag <= 0.0:
        return (vx + dv_t * tx, vy + dv_t * ty, vz + dv_t * tz)
    nx, ny, nz = hx / h_mag, hy / h_mag, hz / h_mag
    rad_x = ty * nz - tz * ny
    rad_y = tz * nx - tx * nz
    rad_z = tx * ny - ty * nx
    return (
        vx + dv_t * tx + dv_n * nx + dv_r * rad_x,
        vy + dv_t * ty + dv_n * ny + dv_r * rad_y,
        vz + dv_t * tz + dv_n * nz + dv_r * rad_z,
    )


def simulate_two_burn_transfer_orekit(
    plan: HohmannTransferPlan,
    epoch_utc: str = "2026-12-16T00:00:00Z",
    inclination_deg: float = 51.6,
    raan_deg: float = 0.0,
    burn1_delay_s: float = 300.0,
    post_burn_coast_s: float = 5400.0,
    step_s: float = 60.0,
    satellite_name: str = "HOHMANN-TRANSFER-V2",
) -> Any:
    """Propagate a complete 3-leg (initial -> transfer -> target) orbit in Orekit."""
    from src.input_handlers.models import EphemerisSeries, SatelliteInput, Vector3D
    from src.propagation.numerical_propagator import propagate_orekit_numerical

    inc_rad = math.radians(float(inclination_deg))
    raan_rad = math.radians(float(raan_deg))
    r0 = plan.r1_m
    v0 = plan.v_circ1_m_s

    px = r0 * math.cos(raan_rad)
    py = r0 * math.sin(raan_rad)
    pz = 0.0
    vx = -v0 * math.cos(inc_rad) * math.sin(raan_rad)
    vy = v0 * math.cos(inc_rad) * math.cos(raan_rad)
    vz = v0 * math.sin(inc_rad)

    burns = build_hohmann_maneuver_schedule(plan, burn1_delay_s=burn1_delay_s)
    b1, b2 = burns[0], burns[1]

    leg1_dur = max(float(step_s), float(burn1_delay_s))
    sat1 = SatelliteInput(
        satellite_name=satellite_name,
        epoch=epoch_utc,
        coordinate_frame="GCRF",
        position_m=Vector3D(x=px, y=py, z=pz),
        velocity_m_s=Vector3D(x=vx, y=vy, z=vz),
        mass_kg=plan.initial_mass_kg,
        source_format="manual",
    )
    res1 = propagate_orekit_numerical(sat1, duration_s=leg1_dur, step_s=step_s)
    states1 = list(res1.segments[0].states)

    end1 = states1[-1]
    v_after_b1 = _apply_rtn_impulse(
        (end1.position_m.x, end1.position_m.y, end1.position_m.z),
        (end1.velocity_m_s.x, end1.velocity_m_s.y, end1.velocity_m_s.z),
        float(b1["dv_x_m_s"]),
        float(b1["dv_y_m_s"]),
    )
    dv1_mag = math.hypot(float(b1["dv_x_m_s"]), float(b1["dv_y_m_s"]))
    m_after_b1 = plan.initial_mass_kg * math.exp(-dv1_mag / (plan.isp_s * G0_M_S2))

    sat2 = SatelliteInput(
        satellite_name=satellite_name,
        epoch=end1.epoch,
        coordinate_frame="GCRF",
        position_m=end1.position_m,
        velocity_m_s=Vector3D(x=v_after_b1[0], y=v_after_b1[1], z=v_after_b1[2]),
        mass_kg=m_after_b1,
        source_format="manual",
    )
    res2 = propagate_orekit_numerical(
        sat2, duration_s=max(float(step_s), plan.transfer_time_s), step_s=step_s
    )
    states2 = list(res2.segments[0].states)

    end2 = states2[-1]
    v_after_b2 = _apply_rtn_impulse(
        (end2.position_m.x, end2.position_m.y, end2.position_m.z),
        (end2.velocity_m_s.x, end2.velocity_m_s.y, end2.velocity_m_s.z),
        float(b2["dv_x_m_s"]),
        float(b2["dv_y_m_s"]),
    )
    sat3 = SatelliteInput(
        satellite_name=satellite_name,
        epoch=end2.epoch,
        coordinate_frame="GCRF",
        position_m=end2.position_m,
        velocity_m_s=Vector3D(x=v_after_b2[0], y=v_after_b2[1], z=v_after_b2[2]),
        mass_kg=plan.final_mass_kg,
        source_format="manual",
    )
    res3 = propagate_orekit_numerical(
        sat3, duration_s=max(float(step_s), float(post_burn_coast_s)), step_s=step_s
    )
    states3 = list(res3.segments[0].states)

    merged_states = states1 + states2[1:] + states3[1:]
    seg = res1.segments[0].model_copy(update={"states": merged_states})
    return EphemerisSeries(
        satellite_name=satellite_name,
        source_format="hohmann_transfer_v2",
        coordinate_frame="GCRF",
        segments=[seg],
        warnings=[],
    )


def screen_conjunction(
    primary_states: list[Any],
    primary_epochs: list[datetime],
    primary_frame: str,
    secondary_states: list[Any],
    secondary_epochs: list[datetime],
    secondary_frame: str,
    primary_name: str = "Primary",
    secondary_name: str = "Secondary",
    num_samples: int = 360,
) -> ConjunctionResult:
    """Screen two trajectories over their overlapping window and refine TCA."""
    from src.dashboard.mission_analytics import interpolate_state_at

    if len(primary_states) < 2 or len(secondary_states) < 2:
        raise ValueError("Both trajectories require at least 2 states.")

    t_start = max(primary_epochs[0], secondary_epochs[0])
    t_end = min(primary_epochs[-1], secondary_epochs[-1])
    if t_end <= t_start:
        raise ValueError("Primary and secondary ephemerides do not overlap in time.")

    total_s = (t_end - t_start).total_seconds()
    steps = max(20, int(num_samples))

    def _rel_metrics(
        dt_val: datetime,
    ) -> tuple[float, float, dict[str, Any], dict[str, Any]]:
        p_info, _ = interpolate_state_at(
            primary_states, primary_epochs, dt_val, primary_frame
        )
        s_info, _ = interpolate_state_at(
            secondary_states, secondary_epochs, dt_val, secondary_frame
        )
        if p_info is None or s_info is None:
            raise ValueError("State interpolation failed during TCA screening.")
        dx = s_info["x_km"] - p_info["x_km"]
        dy = s_info["y_km"] - p_info["y_km"]
        dz = s_info["z_km"] - p_info["z_km"]
        dvx = s_info["vx_km_s"] - p_info["vx_km_s"]
        dvy = s_info["vy_km_s"] - p_info["vy_km_s"]
        dvz = s_info["vz_km_s"] - p_info["vz_km_s"]
        rng_km = math.sqrt(dx * dx + dy * dy + dz * dz)
        vrel_km_s = math.sqrt(dvx * dvx + dvy * dvy + dvz * dvz)
        return rng_km, vrel_km_s, p_info, s_info

    sample_times_utc: list[str] = []
    sample_ranges_km: list[float] = []
    best_idx = 0
    best_rng = float("inf")

    for i in range(steps + 1):
        frac = i / steps
        dt_i = t_start + timedelta(seconds=frac * total_s)
        rng_i, _, _, _ = _rel_metrics(dt_i)
        sample_times_utc.append(f"{dt_i:%Y-%m-%d %H:%M:%S}")
        sample_ranges_km.append(rng_i)
        if rng_i < best_rng:
            best_rng = rng_i
            best_idx = i

    lo_idx = max(0, best_idx - 1)
    hi_idx = min(steps, best_idx + 1)
    a_s = (lo_idx / steps) * total_s
    b_s = (hi_idx / steps) * total_s
    inv_phi = (math.sqrt(5.0) - 1.0) / 2.0
    c_s = b_s - inv_phi * (b_s - a_s)
    d_s = a_s + inv_phi * (b_s - a_s)
    fc = _rel_metrics(t_start + timedelta(seconds=c_s))[0]
    fd = _rel_metrics(t_start + timedelta(seconds=d_s))[0]

    for _ in range(28):
        if fc < fd:
            b_s = d_s
            d_s = c_s
            fd = fc
            c_s = b_s - inv_phi * (b_s - a_s)
            fc = _rel_metrics(t_start + timedelta(seconds=c_s))[0]
        else:
            a_s = c_s
            c_s = d_s
            fc = fd
            d_s = a_s + inv_phi * (b_s - a_s)
            fd = _rel_metrics(t_start + timedelta(seconds=d_s))[0]

    tca_offset_s = 0.5 * (a_s + b_s)
    tca_dt = t_start + timedelta(seconds=tca_offset_s)
    min_rng_km, rel_speed_km_s, p_tca, s_tca = _rel_metrics(tca_dt)

    tca_lat = float(p_tca["lat_deg"])
    tca_lon = float(p_tca["lon_deg"])

    if min_rng_km < 1.0:
        risk = "CRITICAL (< 1 km)"
    elif min_rng_km < 5.0:
        risk = "WARNING (< 5 km)"
    elif min_rng_km < 25.0:
        risk = "ADVISORY (< 25 km)"
    else:
        risk = "NOMINAL (>= 25 km)"

    return ConjunctionResult(
        primary_name=primary_name,
        secondary_name=secondary_name,
        tca_utc=f"{tca_dt:%Y-%m-%d %H:%M:%S} UTC",
        tca_offset_s=tca_offset_s,
        min_range_km=min_rng_km,
        rel_speed_km_s=rel_speed_km_s,
        primary_alt_km=float(p_tca["alt_km"]),
        secondary_alt_km=float(s_tca["alt_km"]),
        tca_lat_deg=tca_lat,
        tca_lon_deg=tca_lon,
        risk_level=risk,
        sample_times_utc=sample_times_utc,
        sample_ranges_km=sample_ranges_km,
    )


def compute_sensor_swath(
    altitude_km: float,
    half_cone_deg: float = 15.0,
) -> SensorSwathMetrics:
    """Compute nadir conical sensor swath width and slant range on spherical Earth."""
    alt_km = max(1.0, float(altitude_km))
    r_e = EARTH_RADIUS_EQUATORIAL_M / 1000.0
    r_sat = r_e + alt_km
    sin_horizon = min(1.0, r_e / r_sat)
    max_eta_rad = math.asin(sin_horizon)
    max_eta_deg = math.degrees(max_eta_rad)

    eta_deg = min(max(0.1, float(half_cone_deg)), max_eta_deg)
    eta_rad = math.radians(eta_deg)
    sin_gamma = min(1.0, (r_sat / r_e) * math.sin(eta_rad))
    gamma_rad = math.pi - math.asin(sin_gamma)
    lambda_rad = max(0.0, math.pi - eta_rad - gamma_rad)

    swath_km = 2.0 * r_e * lambda_rad
    slant_edge_km = math.sqrt(
        max(0.0, r_e * r_e + r_sat * r_sat - 2.0 * r_e * r_sat * math.cos(lambda_rad))
    )
    horizon_dist_km = math.sqrt(max(0.0, r_sat * r_sat - r_e * r_e))

    return SensorSwathMetrics(
        altitude_km=alt_km,
        half_cone_deg=eta_deg,
        earth_central_angle_deg=math.degrees(lambda_rad),
        swath_width_km=swath_km,
        slant_range_edge_km=slant_edge_km,
        horizon_distance_km=horizon_dist_km,
        max_half_cone_deg=max_eta_deg,
    )


def estimate_pass_slant_and_doppler(
    altitude_km: float,
    max_elevation_deg: float,
    carrier_freq_ghz: float = 2.2,
) -> tuple[float, float]:
    """Estimate peak-elevation slant range (km) and max S/X-band Doppler shift (kHz)."""
    r_e = EARTH_RADIUS_EQUATORIAL_M / 1000.0
    alt = max(1.0, float(altitude_km))
    r_sat = r_e + alt
    el_rad = math.radians(max(0.0, min(90.0, float(max_elevation_deg))))
    slant_km = math.sqrt(
        (r_e * math.sin(el_rad)) ** 2 + 2.0 * r_e * alt + alt * alt
    ) - r_e * math.sin(el_rad)
    v_orb_m_s = math.sqrt(EARTH_MU_M3_S2 / (r_sat * 1000.0))
    v_rad_max_m_s = v_orb_m_s * (r_e / r_sat) * math.cos(el_rad)
    doppler_khz = (v_rad_max_m_s / SPEED_OF_LIGHT_M_S) * float(carrier_freq_ghz) * 1e6
    return slant_km, doppler_khz


def render_v2_mission_analysis_suite(
    tracks: list[tuple[str, list[Any], str]],
    chosen_track: str | None = None,
    chk_date: Any = None,
    chk_time: str | None = None,
) -> None:
    """Render v2.0 Hohmann Planner, TCA Conjunction Screening & Swath/RF Suite."""
    import inspect

    import plotly.graph_objects as go
    import streamlit as st

    from src.dashboard.mission_analytics import (
        CELESTRAK_PRESETS,
        fetch_celestrak_tle,
        interpolate_state_at,
        parse_iso_utc,
    )
    from src.input_handlers.models import SatelliteInput
    from src.propagation import tle_propagator as _tle_mod

    if not tracks:
        return

    track_names = [f"{i + 1}. {name}" for i, (name, _, _) in enumerate(tracks)]
    t_idx = (
        track_names.index(chosen_track)
        if chosen_track in track_names
        else len(tracks) - 1
    )
    primary_label, primary_states, primary_frame = tracks[t_idx]
    primary_epochs = [parse_iso_utc(s.epoch) for s in primary_states]

    cur_alt_km = 500.0
    if chk_date is not None and isinstance(chk_time, str):
        try:
            parts = [int(p) for p in chk_time.strip().split(":")]
            if len(parts) == 2:
                parts.append(0)
            if len(parts) == 3:
                tgt_dt = datetime(
                    chk_date.year,
                    chk_date.month,
                    chk_date.day,
                    parts[0],
                    parts[1],
                    parts[2],
                    tzinfo=timezone.utc,
                )
                inf, _ = interpolate_state_at(
                    primary_states, primary_epochs, tgt_dt, primary_frame
                )
                if inf is not None:
                    cur_alt_km = max(120.0, float(inf["alt_km"]))
        except ValueError:
            pass

    st.markdown("---")
    st.markdown("### v2.0 Advanced Mission Analysis Suite")

    tab_hoh, tab_tca, tab_swath = st.tabs(
        [
            "1. Hohmann & Plane-Change Planner",
            "2. Multi-Satellite Conjunction (TCA)",
            "3. Sensor Swath & RF Link Budget",
        ]
    )

    with tab_hoh:
        with st.container(border=True):
            hc1, hc2, hc3, hc4, hc5 = st.columns(5)
            h_alt1 = hc1.number_input(
                "Initial Alt (km)",
                min_value=120.0,
                max_value=100000.0,
                value=round(cur_alt_km, 1),
                step=10.0,
                key="_v2_hoh_alt1",
            )
            h_alt2 = hc2.number_input(
                "Target Alt (km)",
                min_value=120.0,
                max_value=100000.0,
                value=800.0,
                step=25.0,
                key="_v2_hoh_alt2",
            )
            h_dinc = hc3.number_input(
                "Plane Change di (deg)",
                min_value=-60.0,
                max_value=60.0,
                value=0.0,
                step=0.5,
                key="_v2_hoh_dinc",
            )
            h_mass = hc4.number_input(
                "Spacecraft Mass (kg)",
                min_value=1.0,
                max_value=100000.0,
                value=500.0,
                step=25.0,
                key="_v2_hoh_mass",
            )
            h_isp = hc5.number_input(
                "Thruster Isp (s)",
                min_value=50.0,
                max_value=5000.0,
                value=300.0,
                step=10.0,
                key="_v2_hoh_isp",
            )

        plan = compute_hohmann_transfer(
            initial_alt_km=float(h_alt1),
            target_alt_km=float(h_alt2),
            delta_inc_deg=float(h_dinc),
            initial_mass_kg=float(h_mass),
            isp_s=float(h_isp),
        )
        burns = build_hohmann_maneuver_schedule(plan, burn1_delay_s=300.0)

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Burn 1 dV1", f"{plan.dv1_m_s:,.2f} m/s")
        m2.metric("Burn 2 dV2", f"{plan.dv2_m_s:,.2f} m/s")
        m3.metric("Total Mission dV", f"{plan.total_dv_m_s:,.2f} m/s")
        m4.metric(
            "Transfer Time",
            f"{plan.transfer_time_s / 60.0:,.1f} min",
            delta=f"{plan.transfer_time_s / 3600.0:,.2f} hr",
            delta_color="off",
        )
        m5.metric(
            "Propellant Required",
            f"{plan.propellant_mass_kg:,.2f} kg",
            delta=f"Final: {plan.final_mass_kg:,.1f} kg",
            delta_color="off",
        )

        st.caption(
            f"Burn 1 at T+300 s (`dV_t = {burns[0]['dv_x_m_s']:+.2f} m/s`, "
            f"`dV_n = {burns[0]['dv_y_m_s']:+.2f} m/s`) | "
            f"Burn 2 at T+{burns[1]['trigger_s']:,.0f} s "
            f"(`dV_t = {burns[1]['dv_x_m_s']:+.2f} m/s`, "
            f"`dV_n = {burns[1]['dv_y_m_s']:+.2f} m/s`)."
        )

        if st.button(
            "Simulate 2-Burn Transfer in Orekit & Load into Console",
            key="_v2_sim_hoh_btn",
        ):
            with st.spinner("Propagating 3-leg Hohmann transfer in Orekit..."):
                hoh_series = simulate_two_burn_transfer_orekit(
                    plan=plan,
                    epoch_utc=primary_states[0].epoch,
                    inclination_deg=51.6,
                    burn1_delay_s=300.0,
                    post_burn_coast_s=5400.0,
                    step_s=60.0,
                    satellite_name=f"HOHMANN-{int(h_alt1)}TO{int(h_alt2)}KM",
                )
                for k, v in list(st.session_state.items()):
                    if hasattr(v, "segments") and getattr(v, "segments", None):
                        st.session_state[k] = hoh_series
                        break
                else:
                    st.session_state["_v2_hohmann_ephemeris"] = hoh_series
                st.rerun()

    with tab_tca:
        with st.container(border=True):
            tc1, tc2, tc3 = st.columns([1.8, 1.0, 1.0])
            sec_preset = tc1.selectbox(
                "Secondary Target (CelesTrak Catalog)",
                list(CELESTRAK_PRESETS.keys()),
                index=1,
                key="_v2_tca_preset",
            )
            sec_catnr_override = tc2.text_input(
                "Or Secondary NORAD #",
                value="",
                placeholder="e.g. 44804",
                key="_v2_tca_catnr",
            )
            num_tca_samples = tc3.number_input(
                "Screening Grid Points",
                min_value=60,
                max_value=1440,
                value=360,
                step=60,
                key="_v2_tca_steps",
            )

        if st.button("Run Conjunction & TCA Screening", key="_v2_run_tca_btn"):
            meta = CELESTRAK_PRESETS[sec_preset]
            catnr_val = int(meta["catnr"])
            if sec_catnr_override.strip().isdigit():
                catnr_val = int(sec_catnr_override.strip())
            try:
                sec_name, l1, l2, _ = fetch_celestrak_tle(catnr=catnr_val)
            except Exception:  # noqa: BLE001
                sec_name = str(meta["name"])
                l1 = str(meta["fallback_l1"])
                l2 = str(meta["fallback_l2"])

            dur_s = max(
                120.0,
                (primary_epochs[-1] - primary_epochs[0]).total_seconds(),
            )
            step_s = max(
                30.0,
                dur_s / max(10, len(primary_states) - 1),
            )
            sec_input = SatelliteInput(
                satellite_name=sec_name,
                epoch=primary_states[0].epoch,
                coordinate_frame="TEME",
                tle_line1=l1,
                tle_line2=l2,
                source_format="tle",
            )
            _prop_fn = None
            for _cand in (
                "propagate_orekit_tle",
                "propagate_tle",
                "propagate_tle_orekit",
                "propagate_sgp4",
                "propagate_orekit_sgp4",
            ):
                if hasattr(_tle_mod, _cand):
                    _prop_fn = getattr(_tle_mod, _cand)
                    break
            if _prop_fn is None:
                _fns = [
                    fn
                    for nm, fn in inspect.getmembers(_tle_mod, inspect.isfunction)
                    if not nm.startswith("_") and "propagat" in nm.lower()
                ]
                if not _fns:
                    raise ImportError(
                        "No TLE propagation function found in tle_propagator."
                    )
                _prop_fn = _fns[0]

            _sig = inspect.signature(_prop_fn)
            _kw: dict[str, Any] = {}
            for _pname in _sig.parameters:
                if _pname in ("satellite", "sat", "satellite_input", "input_data"):
                    _kw[_pname] = sec_input
                elif _pname == "tle_line1":
                    _kw[_pname] = l1
                elif _pname == "tle_line2":
                    _kw[_pname] = l2
                elif _pname == "epoch":
                    _kw[_pname] = primary_states[0].epoch
                elif _pname == "duration_s":
                    _kw[_pname] = dur_s
                elif _pname == "step_s":
                    _kw[_pname] = step_s
                elif _pname in ("output_frame", "coordinate_frame", "frame"):
                    _kw[_pname] = primary_frame
            if _kw:
                sec_series = _prop_fn(**_kw)
            else:
                sec_series = _prop_fn(sec_input, dur_s, step_s)
            sec_states = sec_series.segments[0].states
            sec_epochs = [parse_iso_utc(s.epoch) for s in sec_states]

            conj = screen_conjunction(
                primary_states=primary_states,
                primary_epochs=primary_epochs,
                primary_frame=primary_frame,
                secondary_states=sec_states,
                secondary_epochs=sec_epochs,
                secondary_frame=getattr(sec_series, "coordinate_frame", primary_frame),
                primary_name=primary_label,
                secondary_name=sec_name,
                num_samples=int(num_tca_samples),
            )
            st.session_state["_v2_last_conj"] = conj

        conj_res = st.session_state.get("_v2_last_conj")
        if conj_res is not None:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Minimum Miss Distance", f"{conj_res.min_range_km:,.2f} km")
            c2.metric("Relative Speed at TCA", f"{conj_res.rel_speed_km_s:,.2f} km/s")
            c3.metric(
                "TCA Ground Track",
                f"{conj_res.tca_lat_deg:+.2f}°, {conj_res.tca_lon_deg:+.2f}°",
            )
            c4.metric("Conjunction Status", conj_res.risk_level)
            st.caption(
                f"Closest approach between **{conj_res.primary_name}** and "
                f"**{conj_res.secondary_name}** occurs at **{conj_res.tca_utc}** "
                f"(Primary Alt: {conj_res.primary_alt_km:,.1f} km, "
                f"Secondary Alt: {conj_res.secondary_alt_km:,.1f} km)."
            )

            fig_tca = go.Figure()
            fig_tca.add_trace(
                go.Scatter(
                    x=conj_res.sample_times_utc,
                    y=conj_res.sample_ranges_km,
                    mode="lines",
                    name="Relative Range (km)",
                    line={"color": "#38bdf8", "width": 2},
                )
            )
            fig_tca.update_layout(
                height=260,
                margin={"l": 10, "r": 10, "t": 28, "b": 10},
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(15,23,42,0.65)",
                font={"color": "#e2e8f0"},
                title="Relative Separation Distance vs. UTC Time",
                xaxis_title="UTC Time",
                yaxis_title="Range (km)",
            )
            st.plotly_chart(fig_tca, width="stretch")

    with tab_swath:
        with st.container(border=True):
            sc1, sc2, sc3 = st.columns(3)
            fov_half = sc1.number_input(
                "Nadir Half-Cone FOV (deg)",
                min_value=0.5,
                max_value=75.0,
                value=15.0,
                step=0.5,
                key="_v2_fov_half",
            )
            sample_el = sc2.number_input(
                "Reference Pass Elevation (deg)",
                min_value=0.0,
                max_value=90.0,
                value=30.0,
                step=5.0,
                key="_v2_ref_el",
            )
            rf_band_ghz = sc3.selectbox(
                "Downlink Carrier Band (GHz)",
                [2.2, 8.2, 14.0, 26.0],
                index=0,
                format_func=lambda f: (
                    f"{f:.1f} GHz ("
                    f"{'S-Band' if f < 4 else 'X-Band' if f < 10 else 'Ku/Ka-Band'})"
                ),
                key="_v2_rf_ghz",
            )

        swath = compute_sensor_swath(
            altitude_km=cur_alt_km,
            half_cone_deg=float(fov_half),
        )
        slant_km, doppler_khz = estimate_pass_slant_and_doppler(
            altitude_km=cur_alt_km,
            max_elevation_deg=float(sample_el),
            carrier_freq_ghz=float(rf_band_ghz),
        )

        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Ground Swath Width", f"{swath.swath_width_km:,.1f} km")
        s2.metric("Swath-Edge Slant Range", f"{swath.slant_range_edge_km:,.1f} km")
        s3.metric(f"Slant Range @ {sample_el:.0f}° El", f"{slant_km:,.1f} km")
        s4.metric(
            f"Max Doppler @ {rf_band_ghz:.1f} GHz",
            f"±{doppler_khz:,.1f} kHz",
        )
        st.caption(
            f"Evaluated at inspected altitude **{swath.altitude_km:,.2f} km** "
            f"(Earth Horizon Distance: **{swath.horizon_distance_km:,.1f} km**, "
            f"Max Horizon Half-Cone: **{swath.max_half_cone_deg:.1f}°**)."
        )
