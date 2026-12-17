"""Unit tests for the real-time 2D & 3D live satellite tracker math."""

from __future__ import annotations

import math

import numpy as np

from src.ui.live_tracker_panel import (
    OMEGA_EARTH_RAD_S,
    ecef_to_latlonalt,
    footprint_latlon,
    observer_look_angles,
    orbital_period_s,
    propagate_two_body,
    split_antimeridian,
    state_from_latlon,
)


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
    _, _, r1_ecef = propagate_two_body(r0, v0, period)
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
