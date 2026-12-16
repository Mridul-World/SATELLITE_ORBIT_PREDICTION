"""Classical Keplerian orbital element and energy diagnostics from Cartesian states."""

from __future__ import annotations

import math

from src.input_handlers.models import EphemerisState, OrbitalElements

WGS84_EARTH_MU_M3_S2 = 3.986004418e14
WGS84_EARTH_EQUATORIAL_RADIUS_M = 6_378_137.0


def cartesian_to_orbital_metrics(
    state: EphemerisState,
    mu: float = WGS84_EARTH_MU_M3_S2,
    earth_radius_m: float = WGS84_EARTH_EQUATORIAL_RADIUS_M,
) -> dict[str, float]:
    """Compute osculating Keplerian elements and orbital metrics from a state vector."""
    rx, ry, rz = state.position_m.x, state.position_m.y, state.position_m.z
    vx, vy, vz = state.velocity_m_s.x, state.velocity_m_s.y, state.velocity_m_s.z

    r_mag = math.sqrt(rx * rx + ry * ry + rz * rz)
    v_mag = math.sqrt(vx * vx + vy * vy + vz * vz)
    if r_mag <= 0.0:
        raise ValueError("Position magnitude must be positive.")

    hx = ry * vz - rz * vy
    hy = rz * vx - rx * vz
    hz = rx * vy - ry * vx
    h_mag = math.sqrt(hx * hx + hy * hy + hz * hz)

    nx, ny = -hy, hx
    n_mag = math.sqrt(nx * nx + ny * ny)

    r_dot_v = rx * vx + ry * vy + rz * vz
    coeff_r = v_mag * v_mag - mu / r_mag
    ex = (coeff_r * rx - r_dot_v * vx) / mu
    ey = (coeff_r * ry - r_dot_v * vy) / mu
    ez = (coeff_r * rz - r_dot_v * vz) / mu
    ecc = math.sqrt(ex * ex + ey * ey + ez * ez)

    specific_energy = 0.5 * v_mag * v_mag - mu / r_mag
    sma_m = (
        -mu / (2.0 * specific_energy) if abs(specific_energy) > 1e-12 else float("inf")
    )

    inc_rad = math.acos(max(-1.0, min(1.0, hz / h_mag))) if h_mag > 0 else 0.0

    if n_mag > 1e-12:
        raan_rad = math.acos(max(-1.0, min(1.0, nx / n_mag)))
        if ny < 0.0:
            raan_rad = 2.0 * math.pi - raan_rad
    else:
        raan_rad = 0.0

    if n_mag > 1e-12 and ecc > 1e-10:
        aop_rad = math.acos(max(-1.0, min(1.0, (nx * ex + ny * ey) / (n_mag * ecc))))
        if ez < 0.0:
            aop_rad = 2.0 * math.pi - aop_rad
    else:
        aop_rad = 0.0

    if ecc > 1e-10:
        ta_rad = math.acos(
            max(-1.0, min(1.0, (ex * rx + ey * ry + ez * rz) / (ecc * r_mag)))
        )
        if r_dot_v < 0.0:
            ta_rad = 2.0 * math.pi - ta_rad
    else:
        ta_rad = 0.0

    if sma_m > 0 and ecc < 1.0:
        period_min = (2.0 * math.pi * math.sqrt((sma_m**3) / mu)) / 60.0
        perigee_alt_km = (sma_m * (1.0 - ecc) - earth_radius_m) / 1000.0
        apogee_alt_km = (sma_m * (1.0 + ecc) - earth_radius_m) / 1000.0
    else:
        period_min = float("nan")
        perigee_alt_km = float("nan")
        apogee_alt_km = float("nan")

    return {
        "radius_km": r_mag / 1000.0,
        "altitude_km": (r_mag - earth_radius_m) / 1000.0,
        "speed_km_s": v_mag / 1000.0,
        "semi_major_axis_km": sma_m / 1000.0,
        "eccentricity": ecc,
        "inclination_deg": math.degrees(inc_rad),
        "raan_deg": math.degrees(raan_rad),
        "arg_perigee_deg": math.degrees(aop_rad),
        "true_anomaly_deg": math.degrees(ta_rad),
        "period_min": period_min,
        "perigee_altitude_km": perigee_alt_km,
        "apogee_altitude_km": apogee_alt_km,
    }


def keplerian_to_cartesian_m(
    elements: OrbitalElements,
    mu: float = WGS84_EARTH_MU_M3_S2,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Convert Keplerian orbital elements into Cartesian position (m) and velocity (m/s)."""
    if elements.semi_major_axis_m is None or elements.semi_major_axis_m <= 0:
        raise ValueError("semi_major_axis_m must be positive.")
    if elements.eccentricity is None or not (0.0 <= elements.eccentricity < 1.0):
        raise ValueError("eccentricity must satisfy 0 <= e < 1.")

    a = float(elements.semi_major_axis_m)
    e = float(elements.eccentricity)
    inc = math.radians(elements.inclination_deg or 0.0)
    raan = math.radians(elements.raan_deg or 0.0)
    aop = math.radians(elements.argument_of_perigee_deg or 0.0)

    if elements.true_anomaly_deg is not None:
        nu = math.radians(elements.true_anomaly_deg)
    elif elements.mean_anomaly_deg is not None:
        m_rad = math.radians(elements.mean_anomaly_deg) % (2.0 * math.pi)
        ecc_anom = m_rad
        for _ in range(50):
            delta = (ecc_anom - e * math.sin(ecc_anom) - m_rad) / (
                1.0 - e * math.cos(ecc_anom)
            )
            ecc_anom -= delta
            if abs(delta) < 1e-13:
                break
        nu = 2.0 * math.atan2(
            math.sqrt(1.0 + e) * math.sin(0.5 * ecc_anom),
            math.sqrt(1.0 - e) * math.cos(0.5 * ecc_anom),
        )
    else:
        nu = 0.0

    p = a * (1.0 - e * e)
    r_pf = p / (1.0 + e * math.cos(nu))
    x_pf, y_pf = r_pf * math.cos(nu), r_pf * math.sin(nu)
    v_fac = math.sqrt(mu / p)
    vx_pf, vy_pf = -v_fac * math.sin(nu), v_fac * (e + math.cos(nu))

    co, so = math.cos(raan), math.sin(raan)
    ci, si = math.cos(inc), math.sin(inc)
    cw, sw = math.cos(aop), math.sin(aop)

    r11, r12 = co * cw - so * sw * ci, -co * sw - so * cw * ci
    r21, r22 = so * cw + co * sw * ci, -so * sw + co * cw * ci
    r31, r32 = sw * si, cw * si

    return (
        (r11 * x_pf + r12 * y_pf, r21 * x_pf + r22 * y_pf, r31 * x_pf + r32 * y_pf),
        (
            r11 * vx_pf + r12 * vy_pf,
            r21 * vx_pf + r22 * vy_pf,
            r31 * vx_pf + r32 * vy_pf,
        ),
    )
