"""Unit tests for the SGP4 + J2 live 2D & 3D satellite tracker."""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone

import numpy as np

from src.ui.live_tracker_panel import (
    J2_WGS84,
    OMEGA_EARTH_RAD_S,
    RE_KM,
    coe_to_rv,
    datetime_to_jd_fr,
    ecef_to_latlonalt,
    footprint_latlon,
    gmst_rad,
    j2_secular_rates_deg_day,
    march_state_arc,
    observer_look_angles,
    orbital_period_s,
    parse_tle_elements,
    propagate_descriptor_at,
    propagate_j2_secular_elements,
    propagate_state_rk4,
    propagate_two_body,
    rv_to_coe,
    split_antimeridian,
    state_from_latlon,
)


def _ang_diff_deg(a_rad: float, b_rad: float) -> float:
    return ((math.degrees(a_rad - b_rad) + 180.0) % 360.0) - 180.0


def test_latlon_state_roundtrip_and_inclination() -> None:
    r0, v0 = state_from_latlon(12.79, 80.22, 417.0, 51.64, ascending=True)
    lat0, lon0, alt0 = ecef_to_latlonalt(r0)
    assert math.isclose(lat0, 12.79, abs_tol=1e-4)
    assert math.isclose(lon0, 80.22, abs_tol=1e-4)
    assert math.isclose(alt0, 417.0, abs_tol=1e-3)
    h_vec = np.cross(r0, v0)
    inc = math.degrees(math.acos(float(h_vec[2]) / float(np.linalg.norm(h_vec))))
    assert math.isclose(inc, 51.64, abs_tol=1e-3)
    assert abs(float(np.dot(r0, v0))) < 1e-6


def test_one_period_ground_track_westward_drift() -> None:
    r0, v0 = state_from_latlon(12.79, 80.22, 417.0, 51.64, ascending=True)
    period = orbital_period_s(r0, v0)
    assert 5500.0 < period < 5650.0
    _, _, r1_ecef = propagate_two_body(r0, v0, period, enable_j2=False)
    lat1, lon1, alt1 = ecef_to_latlonalt(r1_ecef)
    assert math.isclose(lat1, 12.79, abs_tol=0.05)
    assert math.isclose(alt1, 417.0, abs_tol=0.5)
    dlon_west = (80.22 - lon1 + 360.0) % 360.0
    expected = math.degrees(OMEGA_EARTH_RAD_S * period)
    assert math.isclose(dlon_west, expected, abs_tol=0.1)


def test_observer_zenith_and_antimeridian_split() -> None:
    r0, _ = state_from_latlon(12.79, 80.22, 417.0, 51.64, ascending=True)
    _az, el, rng = observer_look_angles(r0, 12.79, 80.22)
    assert math.isclose(el, 90.0, abs_tol=1e-2)
    assert math.isclose(rng, 417.0, abs_tol=1e-2)

    fp_la, fp_lo, half_deg = footprint_latlon(0.0, 179.0, 417.0, n_pts=72)
    assert 19.0 < half_deg < 22.0
    s_la, s_lo = split_antimeridian(fp_la, fp_lo)
    assert any(x is None for x in s_lo)
    assert len(s_la) == len(s_lo)


def test_wgs84_j2_rates_and_rk4_nodal_precession() -> None:
    assert math.isclose(J2_WGS84, 1.08262617e-3, abs_tol=1e-7)
    d_raan_iss, d_argp_iss = j2_secular_rates_deg_day(RE_KM + 417.0, 0.0005, 51.64)
    assert -5.05 < d_raan_iss < -4.85
    assert 3.5 < d_argp_iss < 3.9

    d_raan_sso, _ = j2_secular_rates_deg_day(RE_KM + 742.0, 0.001, 98.36)
    assert math.isclose(d_raan_sso, 0.9856, abs_tol=0.02)

    r0, v0 = state_from_latlon(12.79, 80.22, 417.0, 51.64, ascending=True)
    a0, e0, i0, o0, w0, m0 = rv_to_coe(r0, v0)
    r_rt, _ = coe_to_rv(a0, e0, i0, o0, w0, m0)
    assert float(np.linalg.norm(r_rt - r0)) < 1e-8

    r_2b, v_2b, _ = propagate_state_rk4(r0, v0, 21600.0, enable_j2=False)
    r_j2, v_j2, _ = propagate_state_rk4(r0, v0, 21600.0, enable_j2=True)
    _, _, _, o_2b, _, _ = rv_to_coe(r_2b, v_2b)
    _, _, _, o_j2, _, _ = rv_to_coe(r_j2, v_j2)
    assert abs(_ang_diff_deg(o_2b, o0)) < 1e-3
    assert -1.40 < _ang_diff_deg(o_j2, o0) < -1.10

    r_sec, _v_sec = propagate_j2_secular_elements(
        a0, e0, i0, o0, w0, m0, 86400.0, enable_j2=True
    )
    _, _, _, o_sec, _, _ = rv_to_coe(r_sec, _v_sec)
    assert math.isclose(_ang_diff_deg(o_sec, o0), d_raan_iss, abs_tol=0.01)
    assert float(np.linalg.norm(r_sec)) > RE_KM + 300.0


def test_gmst_j2000_and_tle_descriptor_propagation() -> None:
    dt_j2000 = datetime(2000, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    jd, fr = datetime_to_jd_fr(dt_j2000)
    assert math.isclose(jd + fr, 2451545.0, abs_tol=1e-9)
    assert math.isclose(math.degrees(gmst_rad(dt_j2000)), 280.460618, abs_tol=1e-4)

    l1 = "1 25544U 98067A   26350.50000000  .00010000  00000-0  18000-3 0  9999"
    l2 = "2 25544  51.6400 100.0000 0005000  90.0000 270.0000 15.50000000123456"
    tle = parse_tle_elements(l1, l2, name="ISS (ZARYA)")
    assert tle is not None
    assert tle["epoch_utc"].year == 2026
    desc = {"source_type": "tle", "name": tle["name"], "tle": tle}
    res = propagate_descriptor_at(
        desc,
        tle["epoch_utc"] + timedelta(minutes=30),
        1800.0,
        "Auto (SGP4 for TLE/OMM, J2 for State)",
        satrec=None,
    )
    assert res["model_label"] in {"SGP4 (WGS72)", "J2 Secular (TLE fallback)"}
    lat, lon, alt = ecef_to_latlonalt(res["r_ecef"])
    assert -60.0 <= lat <= 60.0 and -180.0 <= lon <= 180.0 and 350.0 < alt < 480.0
    _ = json.dumps({"ok": True})


def test_march_state_arc_matches_rk4() -> None:
    r0, v0 = state_from_latlon(12.79, 80.22, 417.0, 51.64, ascending=True)
    ts = np.linspace(0.0, 1800.0, 31)
    r_eci_arr, r_ecef_arr = march_state_arc(
        r0, v0, 0.0, ts, enable_j2=True, max_step_s=25.0
    )
    r_ref, _v_ref, r_ref_ecef = propagate_state_rk4(
        r0, v0, 1800.0, enable_j2=True, max_step_s=25.0
    )
    assert float(np.linalg.norm(r_eci_arr[-1] - r_ref)) < 1e-4
    assert float(np.linalg.norm(r_ecef_arr[-1] - r_ref_ecef)) < 1e-4
