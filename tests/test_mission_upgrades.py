from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from src.dashboard.mission_analytics import (
    build_ground_track_figure,
    geodetic_to_ecef_m,
    interpolate_state_at,
    predict_ground_station_passes,
    split_antimeridian_track,
    xyz_to_geodetic_lat_lon_alt,
)
from src.input_handlers.models import SatelliteInput, Vector3D
from src.propagation.numerical_propagator import (
    _sample_bounded_ephemeris,
    propagate_orekit_numerical,
)


class _FakeDate:
    def __init__(self, sec: float) -> None:
        self.sec = float(sec)

    def shiftedBy(self, dt_s: float) -> _FakeDate:
        return _FakeDate(self.sec + float(dt_s))

    def durationFrom(self, other: _FakeDate) -> float:
        return self.sec - other.sec

    def compareTo(self, other: _FakeDate) -> int:
        if self.sec < other.sec:
            return -1
        if self.sec > other.sec:
            return 1
        return 0


class _FakeVec:
    def __init__(self, x: float, y: float, z: float) -> None:
        self._x, self._y, self._z = x, y, z

    def getX(self) -> float:
        return self._x

    def getY(self) -> float:
        return self._y

    def getZ(self) -> float:
        return self._z


class _FakePV:
    def __init__(self, pos: _FakeVec, vel: _FakeVec) -> None:
        self._pos = pos
        self._vel = vel

    def getPosition(self) -> _FakeVec:
        return self._pos

    def getVelocity(self) -> _FakeVec:
        return self._vel


class _FakeState:
    def __init__(self, date: _FakeDate, x: float = 6978137.0) -> None:
        self._date = date
        self._pv = _FakePV(_FakeVec(x, 0.0, 0.0), _FakeVec(0.0, 7550.0, 0.0))

    def getDate(self) -> _FakeDate:
        return self._date

    def getPVCoordinates(self, _frame: object) -> _FakePV:
        return self._pv


class _FakeBoundedEphemeris:
    def __init__(self, min_s: float, max_s: float) -> None:
        self._min = _FakeDate(min_s)
        self._max = _FakeDate(max_s)

    def getMinDate(self) -> _FakeDate:
        return self._min

    def getMaxDate(self) -> _FakeDate:
        return self._max

    def propagate(self, target: _FakeDate) -> _FakeState:
        if target.compareTo(self._min) < 0 or target.compareTo(self._max) > 0:
            raise ValueError("out of range date for ephemerides")
        return _FakeState(target, x=6978137.0 + target.sec)


def test_sample_bounded_ephemeris_clamps_out_of_range_dates() -> None:
    """Clamps pre-min_date and post-max_date requests without raising errors."""
    t0 = _FakeDate(0.0)
    # Bounded ephemeris starts at +1200s and ends at +3000s
    eph = _FakeBoundedEphemeris(min_s=1200.0, max_s=3000.0)
    init_state = _FakeState(t0)
    epoch = datetime(2026, 12, 15, 0, 0, 0, tzinfo=timezone.utc)

    states = _sample_bounded_ephemeris(
        bounded_ephemeris=eph,
        initial_state=init_state,
        initial_date=t0,
        epoch=epoch,
        effective_duration_s=3600.0,
        step_s=300.0,
        output_frame=None,
    )
    assert len(states) == 11
    assert states[0].epoch.startswith("2026-12-15T00:00:00")
    assert states[-1].epoch.startswith("2026-12-15T00:50:00")


def test_geodetic_lat_lon_alt_itrf_and_gcrf() -> None:
    """Verify WGS84 geodetic conversion for equator, round-trip, and GCRF."""
    dt = datetime(2026, 12, 15, 0, 0, 0, tzinfo=timezone.utc)

    lat_eq, lon_eq, alt_eq = xyz_to_geodetic_lat_lon_alt(
        6978137.0, 0.0, 0.0, dt, "ITRF"
    )
    assert lat_eq == pytest.approx(0.0, abs=1e-6)
    assert lon_eq == pytest.approx(0.0, abs=1e-6)
    assert alt_eq == pytest.approx(600.0, abs=1e-3)

    xe, ye, ze = geodetic_to_ecef_m(12.7830, 80.2200, 550_000.0)
    lat_rt, lon_rt, alt_rt = xyz_to_geodetic_lat_lon_alt(xe, ye, ze, dt, "ITRF")
    assert lat_rt == pytest.approx(12.7830, abs=1e-5)
    assert lon_rt == pytest.approx(80.2200, abs=1e-5)
    assert alt_rt == pytest.approx(550.0, abs=1e-3)

    lat_g, lon_g, alt_g = xyz_to_geodetic_lat_lon_alt(6978137.0, 0.0, 0.0, dt, "GCRF")
    assert lat_g == pytest.approx(0.0, abs=1e-6)
    assert -180.0 <= lon_g <= 180.0
    assert alt_g == pytest.approx(600.0, abs=1e-3)


def test_interpolate_state_at_exact_mid_and_bounds() -> None:
    """Verify exact sample lookup, midpoint interpolation, and bounds warnings."""
    t0 = datetime(2026, 12, 15, 0, 0, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(minutes=10)
    states = [
        SimpleNamespace(
            epoch=t0.isoformat().replace("+00:00", "Z"),
            position_m=SimpleNamespace(x=6978137.0, y=0.0, z=0.0),
            velocity_m_s=SimpleNamespace(x=0.0, y=7550.0, z=0.0),
        ),
        SimpleNamespace(
            epoch=t1.isoformat().replace("+00:00", "Z"),
            position_m=SimpleNamespace(x=6978137.0, y=200000.0, z=0.0),
            velocity_m_s=SimpleNamespace(x=0.0, y=7550.0, z=0.0),
        ),
    ]
    epochs = [t0, t1]

    exact, mode0 = interpolate_state_at(states, epochs, t0, "ITRF")
    assert exact is not None and mode0 == "Exact sample"
    assert exact["y_km"] == pytest.approx(0.0)

    mid, mode_mid = interpolate_state_at(
        states, epochs, t0 + timedelta(minutes=5), "ITRF"
    )
    assert mid is not None and mode_mid == "Interpolated"
    assert mid["y_km"] == pytest.approx(100.0, abs=1e-6)

    before, msg_b = interpolate_state_at(
        states, epochs, t0 - timedelta(hours=1), "ITRF"
    )
    assert before is None and "BEFORE start" in msg_b

    after, msg_a = interpolate_state_at(states, epochs, t1 + timedelta(hours=1), "ITRF")
    assert after is None and "AFTER end" in msg_a


def test_ground_track_and_station_pass_prediction() -> None:
    """Verify antimeridian split, 2D Geo figure, and overhead Chennai pass."""
    lats_s, lons_s = split_antimeridian_track([0.0, 5.0, 10.0], [178.0, -179.0, -170.0])
    assert lats_s == [0.0, None, 5.0, 10.0]
    assert lons_s == [178.0, None, -179.0, -170.0]

    t0 = datetime(2026, 12, 15, 0, 0, 0, tzinfo=timezone.utc)
    states = []
    epochs = []
    for m in range(61):
        dt_v = t0 + timedelta(minutes=m)
        x, y, z = geodetic_to_ecef_m(-30.0 + m * 1.5, 80.2200, 600_000.0)
        states.append(
            SimpleNamespace(
                epoch=dt_v.isoformat().replace("+00:00", "Z"),
                position_m=SimpleNamespace(x=x, y=y, z=z),
                velocity_m_s=SimpleNamespace(x=0.0, y=0.0, z=7500.0),
            )
        )
        epochs.append(dt_v)

    passes = predict_ground_station_passes(
        states=states,
        epochs_dt=epochs,
        frame_name="ITRF",
        station_name="Chennai / Thaiyur",
        station_lat_deg=12.7830,
        station_lon_deg=80.2200,
        station_alt_m=20.0,
        min_elevation_deg=10.0,
        prefer_orekit=False,
    )
    assert len(passes) == 1
    assert passes[0].max_elevation_deg > 80.0
    assert passes[0].duration_s > 200.0

    t_info, _ = interpolate_state_at(states, epochs, t0 + timedelta(minutes=28), "ITRF")
    fig = build_ground_track_figure(
        states=states,
        epochs_dt=epochs,
        frame_name="ITRF",
        track_name="TEST-LEO",
        target_info=t_info,
        station={"name": "Chennai", "lat_deg": 12.7830, "lon_deg": 80.2200},
    )
    assert len(fig.data) == 4


def test_orekit_elevation_detector_passes_on_leo_orbit() -> None:
    """Verify Orekit ElevationDetector runs cleanly on a propagated 24h LEO orbit."""
    sat = SatelliteInput(
        satellite_name="CHENNAI-PASS-LEO",
        epoch="2026-12-15T00:00:00Z",
        coordinate_frame="GCRF",
        position_m=Vector3D(x=6978137.0, y=0.0, z=0.0),
        velocity_m_s=Vector3D(x=0.0, y=-1028.15, z=7488.35),
        source_format="manual",
    )
    res = propagate_orekit_numerical(sat, duration_s=86400.0, step_s=120.0)
    states = res.segments[0].states
    epochs = [
        datetime.fromisoformat(s.epoch.replace("Z", "+00:00")).astimezone(timezone.utc)
        for s in states
    ]
    passes = predict_ground_station_passes(
        states=states,
        epochs_dt=epochs,
        frame_name="GCRF",
        station_name="Chennai / Thaiyur",
        station_lat_deg=12.7830,
        station_lon_deg=80.2200,
        station_alt_m=20.0,
        min_elevation_deg=5.0,
        prefer_orekit=True,
    )
    assert len(passes) >= 1
    assert passes[0].max_elevation_deg >= 5.0
    assert passes[0].duration_s > 0.0


# [NASA_V11_TESTS_START]
def test_fetch_celestrak_tle_parses_3le_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify CelesTrak 3LE parsing without requiring live internet access."""
    import io
    import urllib.request

    from src.dashboard.mission_analytics import fetch_celestrak_tle

    sample_3le = (
        "ISS (ZARYA)\n"
        "1 25544U 98067A   26349.50000000  .00016717  00000-0  10270-3 0  9990\n"
        "2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.72125391563537\n"
    )

    class _FakeResp:
        def __init__(self, body: str) -> None:
            self._buf = io.BytesIO(body.encode("utf-8"))

        def read(self) -> bytes:
            return self._buf.read()

        def __enter__(self) -> object:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

    monkeypatch.setattr(
        urllib.request, "urlopen", lambda *_a, **_kw: _FakeResp(sample_3le)
    )
    name, l1, l2, status = fetch_celestrak_tle(catnr=25544)
    assert name == "ISS (ZARYA)"
    assert l1.startswith("1 25544U")
    assert l2.startswith("2 25544")
    assert "CelesTrak" in status


def test_eclipse_detector_and_power_budget_summary() -> None:
    """Verify Orekit EclipseDetector & power-budget summary on a 24h LEO orbit."""
    from src.dashboard.mission_analytics import predict_eclipse_windows

    sat = SatelliteInput(
        satellite_name="ECLIPSE-TEST-LEO",
        epoch="2026-12-15T00:00:00Z",
        coordinate_frame="GCRF",
        position_m=Vector3D(x=6978137.0, y=0.0, z=0.0),
        velocity_m_s=Vector3D(x=0.0, y=7550.0, z=0.0),
        source_format="manual",
    )
    res = propagate_orekit_numerical(sat, duration_s=86400.0, step_s=120.0)
    states = res.segments[0].states
    epochs = [
        datetime.fromisoformat(s.epoch.replace("Z", "+00:00")).astimezone(timezone.utc)
        for s in states
    ]

    summary = predict_eclipse_windows(
        states=states,
        epochs_dt=epochs,
        frame_name="GCRF",
        prefer_orekit=True,
    )
    assert summary.total_window_s == pytest.approx(86400.0, abs=1.0)
    assert 0.0 <= summary.sunlight_fraction_pct <= 100.0
    assert len(summary.windows) >= 1
    assert summary.umbra_total_s > 0.0


# [NASA_V11_TESTS_END]


# [NASA_BOOTSTRAP_TEST_START]
def test_ensure_orekit_data_downloads_and_caches(
    tmp_path: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    import urllib.request
    from pathlib import Path as _Path

    from src.propagation.orekit_runtime import ensure_orekit_data

    target = _Path(str(tmp_path)) / "orekit-data"
    monkeypatch.setenv("OREKIT_AUTO_DOWNLOAD", "0")
    with pytest.raises(FileNotFoundError):
        ensure_orekit_data(data_dir=target)

    monkeypatch.setenv("OREKIT_AUTO_DOWNLOAD", "1")
    payload = b"PK" + bytes(2048)

    class _Resp:
        def read(self) -> bytes:
            return payload

        def __enter__(self) -> object:
            return self

        def __exit__(self, *_a: object) -> None:
            return None

    calls = 0

    def _mock_open(*_a: object, **_kw: object) -> _Resp:
        nonlocal calls
        calls += 1
        return _Resp()

    monkeypatch.setattr(urllib.request, "urlopen", _mock_open)
    saved = ensure_orekit_data(data_dir=target)
    assert saved == target / "orekit-data.zip"
    assert saved.stat().st_size == len(payload)
    assert ensure_orekit_data(data_dir=target) == saved
    assert calls == 1


# [NASA_BOOTSTRAP_TEST_END]
