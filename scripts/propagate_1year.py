"""1-Year (365.25-Day) Long-Term Orbit Propagation & Space-Weather Reentry Forecast."""

from __future__ import annotations

import math
import time

import numpy as np

from src.input_handlers.models import SatelliteInput, Vector3D
from src.propagation.numerical_propagator import (
    OrekitPropagatorConfig,
    propagate_orekit_analytical,
    propagate_orekit_dsst,
)

MU_EARTH = 3.986004418e14
RE_WGS84 = 6378137.0
YEAR_SECONDS = 365.25 * 86400.0


def _summarize(
    states: list[object], step_hours: float
) -> tuple[float, float, float, float]:
    """Compute initial/final mean semi-major axis altitude (km), RAAN shift (deg), and days."""
    mean_alts_km = []
    raans = []
    for st in states:
        r = np.array([st.position_m.x, st.position_m.y, st.position_m.z], dtype=float)
        v = np.array(
            [st.velocity_m_s.x, st.velocity_m_s.y, st.velocity_m_s.z], dtype=float
        )
        r_norm = float(np.linalg.norm(r))
        v_sq = float(np.dot(v, v))
        a_m = 1.0 / ((2.0 / r_norm) - (v_sq / MU_EARTH))
        mean_alts_km.append((a_m - RE_WGS84) / 1000.0)

        h = np.cross(r, v)
        raans.append(math.degrees(math.atan2(h[0], -h[1])))

    raan_unwrapped = np.unwrap(np.radians(raans)) * (180.0 / math.pi)
    total_draan = float(raan_unwrapped[-1] - raan_unwrapped[0])
    days = (len(states) - 1) * step_hours / 24.0
    return mean_alts_km[0], mean_alts_km[-1], total_draan, days


def run_one_year_forecast(
    alt_km: float = 500.0,
    inc_deg: float = 97.4,
    drag_area_m2: float = 10.0,
    mass_kg: float = 1000.0,
    step_hours: float = 12.0,
) -> None:
    """Propagate a 500 km Sun-Synchronous satellite for 1 year with reentry detection."""
    a_m = RE_WGS84 + alt_km * 1000.0
    inc_rad = math.radians(inc_deg)
    v_circ = math.sqrt(MU_EARTH / a_m)

    sat = SatelliteInput(
        satellite_name=f"LEO-{int(alt_km)}KM-1YR",
        epoch="2026-12-16T00:00:00Z",
        coordinate_frame="GCRF",
        position_m=Vector3D(x=a_m, y=0.0, z=0.0),
        velocity_m_s=Vector3D(
            x=0.0, y=v_circ * math.cos(inc_rad), z=v_circ * math.sin(inc_rad)
        ),
        source_format="manual",
    )

    print("=" * 80, flush=True)
    print(
        f"1-YEAR (365.25-DAY) ORBITAL EVOLUTION | Alt={alt_km:.1f} km, Inc={inc_deg:.1f} deg, "
        f"Area={drag_area_m2:.1f} m2, Mass={mass_kg:.0f} kg",
        flush=True,
    )
    print("=" * 80, flush=True)

    t0 = time.perf_counter()
    ana_ephem = propagate_orekit_analytical(
        sat,
        duration_s=YEAR_SECONDS,
        step_s=step_hours * 3600.0,
        config=OrekitPropagatorConfig(gravity_degree=6, gravity_order=0),
    )
    ana_s = time.perf_counter() - t0
    a0, a1, draan, days = _summarize(ana_ephem.segments[0].states, step_hours)
    print(
        f"\n  [1] Analytical J2-J6 (No Drag) : {ana_s:.2f} s ({days:.1f} days)",
        flush=True,
    )
    print(
        f"      Mean Alt: {a0:.2f} -> {a1:.2f} km | "
        f"RAAN Shift: {draan:+.2f} deg (Sun-Sync Target = +360.00 deg)",
        flush=True,
    )

    for label, f107, ap in [
        ("Solar Minimum   (F10.7=75,  Ap=5)", 75.0, 5.0),
        ("Moderate Solar  (F10.7=140, Ap=15)", 140.0, 15.0),
        ("Solar Maximum   (F10.7=220, Ap=35)", 220.0, 35.0),
    ]:
        cfg = OrekitPropagatorConfig(
            min_step_s=600.0,
            max_step_s=43200.0,
            position_tolerance_m=10.0,
            mass_kg=mass_kg,
            gravity_degree=6,
            gravity_order=0,
            enable_drag=True,
            atmosphere_model="nrlmsise00",
            space_weather_source="CUSTOM_FLUX",
            solar_f107_daily=f107,
            solar_f107_mean=f107,
            geomagnetic_ap=ap,
            drag_coeff_cd=2.2,
            drag_area_m2=drag_area_m2,
            enable_srp=True,
            enable_sun_gravity=True,
            enable_moon_gravity=True,
            dsst_propagation_type="MEAN",
            dsst_initial_state_type="OSCULATING",
        )
        t0 = time.perf_counter()
        try:
            ephem = propagate_orekit_dsst(
                sat, duration_s=YEAR_SECONDS, step_s=step_hours * 3600.0, config=cfg
            )
            elapsed_s = time.perf_counter() - t0
            a0, a1, draan, days = _summarize(ephem.segments[0].states, step_hours)
            print(
                f"\n  [2] DSST NRLMSISE-00 {label} : {elapsed_s:.2f} s ({days:.1f} days)",
                flush=True,
            )
            print(
                f"      Mean Alt: {a0:.2f} -> {a1:.2f} km (Net Decay: {a1 - a0:+.2f} km) | "
                f"RAAN Shift: {draan:+.2f} deg",
                flush=True,
            )
        except Exception as exc:
            elapsed_s = time.perf_counter() - t0
            if "inside ellipsoid" in str(exc).lower() or "reentry" in str(exc).lower():
                print(
                    f"\n  [2] DSST NRLMSISE-00 {label} : {elapsed_s:.2f} s", flush=True
                )
                print(
                    "      STATUS: ATMOSPHERIC RE-ENTRY (< 365 days) — Drag decayed orbit to Earth's surface!",
                    flush=True,
                )
            else:
                raise
    print("=" * 80, flush=True)


if __name__ == "__main__":
    run_one_year_forecast(alt_km=500.0, inc_deg=97.4, drag_area_m2=10.0, mass_kg=1000.0)
    print()
    run_one_year_forecast(alt_km=500.0, inc_deg=97.4, drag_area_m2=2.5, mass_kg=1000.0)
