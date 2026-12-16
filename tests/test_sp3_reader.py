from pathlib import Path

import pytest

from src.input_handlers.models import EphemerisSeries
from src.input_handlers.sp3_reader import read_sp3


def create_sp3_file(tmp_path: Path, content: str) -> Path:
    file_path = tmp_path / "sample.sp3"
    file_path.write_text(content, encoding="utf-8")
    return file_path


def test_sp3_reader_returns_ephemeris_series(tmp_path):
    content = """#cP2026 01 01 00 00 00.00000000      2 ORBIT IGS20 HLM
* 2026 01 01 00 00 00.00000000
PG01  7000.000000  0.000000  0.000000  0.000000
VG01  0.000000  750.000000  0.000000  0.000000
* 2026 01 01 00 15 00.00000000
PG01  6990.000000  100.000000  0.000000  0.000000
VG01  -10.000000  749.000000  0.000000  0.000000
EOF
"""
    file_path = create_sp3_file(tmp_path, content)

    result = read_sp3(file_path)

    assert isinstance(result, EphemerisSeries)
    assert result.source_format == "sp3"
    assert len(result.segments) == 1
    assert len(result.segments[0].states) == 2


def test_sp3_position_and_velocity_conversion(tmp_path):
    content = """* 2026 01 01 00 00 00.00000000
PG01  7000.000000  0.000000  0.000000  0.000000
VG01  0.000000  750.000000  0.000000  0.000000
EOF
"""
    file_path = create_sp3_file(tmp_path, content)

    result = read_sp3(file_path)
    state = result.segments[0].states[0]

    assert state.position_m.x == pytest.approx(7_000_000)
    assert state.velocity_m_s.y == pytest.approx(75)


def test_sp3_missing_velocity_adds_warning(tmp_path):
    content = """* 2026 01 01 00 00 00.00000000
PG01  7000.000000  0.000000  0.000000  0.000000
EOF
"""
    file_path = create_sp3_file(tmp_path, content)

    result = read_sp3(file_path)

    assert result.segments[0].states[0].velocity_m_s.x == 0
    assert any("Missing velocity" in warning for warning in result.warnings)


def test_sp3_missing_file():
    with pytest.raises(FileNotFoundError):
        read_sp3("missing_file.sp3")


def test_sp3_without_valid_records_raises_error(tmp_path):
    file_path = create_sp3_file(
        tmp_path,
        "#cP2026 01 01 00 00 00.00000000\nEOF\n",
    )

    with pytest.raises(ValueError, match="No valid SP3"):
        read_sp3(file_path)
