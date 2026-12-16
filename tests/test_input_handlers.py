import tempfile
from pathlib import Path

from src.input_handlers.detector import detect_format
from src.input_handlers.manual_input import create_manual_input
from src.input_handlers.normalizer import normalize_column_names
from src.input_handlers.readers import read_file


def test_format_detection():

    assert detect_format("orbit.csv") == "csv"
    assert detect_format("orbit.xlsx") == "excel"
    assert detect_format("orbit.tle") == "tle"


def test_csv_reader():

    content = "epoch,x,y,z\n2026-01-01T00:00:00,7000000,0,0\n"

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "test.csv"

        path.write_text(content, encoding="utf-8")

        result = read_file(str(path))

        assert len(result) == 1
        assert result.iloc[0]["x"] == 7000000


def test_json_reader():

    content = '{"satellite": "TEST", "x": 7000000}'

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "test.json"

        path.write_text(content, encoding="utf-8")

        result = read_file(str(path))

        assert result["satellite"] == "TEST"


def test_manual_input():

    result = create_manual_input(
        satellite_name="TEST SATELLITE",
        epoch="2026-01-01T00:00:00",
        coordinate_frame="GCRF",
        position={"x": 7000000, "y": 0, "z": 0},
        velocity={"x": 0, "y": 7500, "z": 0},
    )

    assert result.satellite_name == "TEST SATELLITE"
    assert result.position_m.x == 7000000
    assert result.velocity_m_s.y == 7500


def test_normalizer():

    result = normalize_column_names({"X_M": 7000000, "velocity_x": 0})

    assert result["x"] == 7000000
    assert result["vx"] == 0
