import pytest

from src.input_handlers.models import EphemerisSeries
from src.input_handlers.oem_reader import read_oem


@pytest.fixture
def sample_oem(tmp_path):
    content = """CCSDS_OEM_VERS = 2.0
CREATION_DATE = 2026-12-15T00:00:00
ORIGINATOR = TEST

META_START
OBJECT_NAME = TEST_SATELLITE
OBJECT_ID = 2026-001A
CENTER_NAME = EARTH
REF_FRAME = EME2000
TIME_SYSTEM = UTC
META_STOP

2026-12-15T00:00:00.000 7000 0 0 0 7.5 1
2026-12-15T00:01:00.000 6990 450 60 -0.5 7.4 1
"""

    file_path = tmp_path / "sample.oem"
    file_path.write_text(content, encoding="utf-8")
    return file_path


def test_oem_reader_returns_ephemeris_series(sample_oem):
    result = read_oem(str(sample_oem))

    assert isinstance(result, EphemerisSeries)
    assert result.source_format == "oem"
    assert len(result.segments) == 1


def test_oem_metadata(sample_oem):
    result = read_oem(str(sample_oem))
    segment = result.segments[0]

    assert segment.satellite_name == "TEST_SATELLITE"
    assert segment.object_id == "2026-001A"
    assert segment.center_name == "EARTH"
    assert segment.coordinate_frame == "EME2000"
    assert segment.time_system == "UTC"


def test_oem_state_count(sample_oem):
    result = read_oem(str(sample_oem))

    assert len(result.segments[0].states) == 2


def test_oem_unit_conversion(sample_oem):
    result = read_oem(str(sample_oem))
    state = result.segments[0].states[0]

    assert state.position_m.x == pytest.approx(7_000_000)
    assert state.position_m.y == pytest.approx(0)
    assert state.velocity_m_s.y == pytest.approx(7_500)
    assert state.velocity_m_s.z == pytest.approx(1_000)


def test_oem_missing_file():
    with pytest.raises(FileNotFoundError):
        read_oem("missing_file.oem")
