"""Unit tests for the zero-flicker real-time 2D & 3D satellite tracker."""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np

from src.ui.live_tracker_panel import (
    J2_WGS84,
    RE_KM,
    build_live_tracker_html,
    coe_to_rv,
    datetime_to_jd_fr,
    ecef_to_geodetic_wgs84,
    eval_oem_at,
    extract_ephem_trajectory,
    gmst_rad,
    j2_secular_rates_deg_day,
    parse_oem_ephemeris,
    parse_tle_elements,
    propagate_j2_secular_elements,
    propagate_state_rk4,
    rv_to_coe,
    sample_live_trajectory,
    state_from_latlon,
)


def _ang_diff_deg(a_rad: float, b_rad: float) -> float:
    return ((math.degrees(a_rad - b_rad) + 180.0) % 360.0) - 180.0


def test_wgs84_geodetic_roundtrip() -> None:
    r_eq = np.array([RE_KM + 416.18, 0.0, 0.0])
    lat, lon, alt = ecef_to_geodetic_wgs84(r_eq)
    assert math.isclose(lat, 0.0, abs_tol=1e-6)
    assert math.isclose(lon, 0.0, abs_tol=1e-6)
    assert math.isclose(alt, 416.18, abs_tol=1e-4)

    r_pole = np.array([0.0, 0.0, 6356.7523142 + 500.0])
    lat_p, _lon_p, alt_p = ecef_to_geodetic_wgs84(r_pole)
    assert math.isclose(lat_p, 90.0, abs_tol=1e-6)
    assert math.isclose(alt_p, 500.0, abs_tol=1e-3)


def test_wgs84_j2_rates_and_rk4_precession() -> None:
    assert math.isclose(J2_WGS84, 1.08262617e-3, abs_tol=1e-7)
    d_raan, d_argp = j2_secular_rates_deg_day(RE_KM + 417.0, 0.0005, 51.64)
    assert -5.05 < d_raan < -4.85 and 3.5 < d_argp < 3.9

    r0, v0 = state_from_latlon(12.79, 80.22, 417.0, 51.64, ascending=True)
    a0, e0, i0, o0, w0, m0 = rv_to_coe(r0, v0)
    r_rt, _ = coe_to_rv(a0, e0, i0, o0, w0, m0)
    assert float(np.linalg.norm(r_rt - r0)) < 1e-8

    r_j2, v_j2, _ = propagate_state_rk4(r0, v0, 21600.0, enable_j2=True)
    _, _, _, o_j2, _, _ = rv_to_coe(r_j2, v_j2)
    assert -1.40 < _ang_diff_deg(o_j2, o0) < -1.10

    r_sec, v_sec = propagate_j2_secular_elements(
        a0, e0, i0, o0, w0, m0, 86400.0, enable_j2=True
    )
    _, _, _, o_sec, _, _ = rv_to_coe(r_sec, v_sec)
    assert math.isclose(_ang_diff_deg(o_sec, o0), d_raan, abs_tol=0.01)


def test_gmst_j2000_and_oem_interpolation() -> None:
    dt_j2000 = datetime(2000, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    jd, fr = datetime_to_jd_fr(dt_j2000)
    assert math.isclose(jd + fr, 2451545.0, abs_tol=1e-9)
    assert math.isclose(math.degrees(gmst_rad(dt_j2000)), 280.460618, abs_tol=1e-4)

    raw_oem = (
        "CCSDS_OEM_VERS = 2.0\n"
        "META_START\n"
        "OBJECT_NAME = ISS\n"
        "META_STOP\n"
        "2026-12-17T11:30:00Z 4000.0 4000.0 3700.0 -5.0 5.0 2.0\n"
        "2026-12-17T11:34:00Z 2800.0 5200.0 4180.0 -5.0 5.0 2.0\n"
    )
    oem = parse_oem_ephemeris(raw_oem)
    assert oem is not None and oem["name"] == "ISS" and len(oem["rows"]) == 2
    r_mid, _v_mid, lbl = eval_oem_at(
        oem, datetime(2026, 12, 17, 11, 32, 0, tzinfo=timezone.utc)
    )
    assert lbl == "OEM Ephemeris"
    assert math.isclose(float(r_mid[0]), 3400.0, abs_tol=1e-3)


def test_extract_ephem_trajectory_and_auto_sync() -> None:
    st1 = SimpleNamespace(
        epoch="2026-12-17T11:30:00Z",
        position_m=SimpleNamespace(x=16063875.0, y=6654598.0, z=20038827.0),
        velocity_m_s=SimpleNamespace(x=-2579.0, y=2635.0, z=1202.0),
    )
    st2 = SimpleNamespace(
        epoch="2026-12-17T11:34:00Z",
        position_m=SimpleNamespace(x=15444915.0, y=7286998.0, z=20327307.0),
        velocity_m_s=SimpleNamespace(x=-2579.0, y=2635.0, z=1202.0),
    )
    seg = SimpleNamespace(
        satellite_name="G01",
        object_id="G01",
        coordinate_frame="GCRF",
        states=[st1, st2],
    )
    ephem = SimpleNamespace(segments=[seg])
    parsed = extract_ephem_trajectory(ephem)
    assert parsed is not None
    assert parsed["name"] == "G01"
    assert parsed["is_ecef"] is False
    assert math.isclose(float(parsed["rows"][0][1][0]), 16063.875, abs_tol=1e-3)

    traj = sample_live_trajectory(
        {"source_type": "oem", "name": "G01", "oem": parsed},
        datetime(2026, 12, 17, 11, 32, 0, tzinfo=timezone.utc),
        past_s=60.0,
        future_s=60.0,
        step_s=20.0,
    )
    assert traj["max_r_re"] > 4.0


def test_sample_trajectory_and_html_bundle() -> None:
    l1 = "1 25544U 98067A   26350.50000000  .00010000  00000-0  18000-3 0  9999"
    l2 = "2 25544  51.6400 100.0000 0005000  90.0000 270.0000 15.50000000123456"
    tle = parse_tle_elements(l1, l2, name="ISS (ZARYA)")
    assert tle is not None
    desc = {"source_type": "tle", "name": tle["name"], "tle": tle}
    center = tle["epoch_utc"] + timedelta(hours=1)
    traj = sample_live_trajectory(
        desc, center, past_s=60.0, future_s=120.0, step_s=20.0
    )
    assert traj["name"] == "ISS (ZARYA)" and len(traj["pts"]) == 10
    assert traj["max_r_re"] > 1.0
    html = build_live_tracker_html(traj, "data:image/jpeg;base64,AAAA")
    assert (
        "gl3d" in html and "cv2d" in html and "sampleAt" in html and "baseScale" in html
    )
    assert json.dumps(traj["name"]) in html
