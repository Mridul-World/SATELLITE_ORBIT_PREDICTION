import json
from pathlib import Path
from typing import Any

import pandas as pd
import xmltodict

from .detector import detect_format
from .models import SatelliteInput
from .oem_reader import read_oem
from .opm_reader import read_opm
from .sp3_reader import read_sp3


def read_csv(file_path: str) -> pd.DataFrame:
    """Read a CSV file."""
    return pd.read_csv(file_path)


def read_excel(file_path: str) -> pd.DataFrame:
    """Read an Excel file."""
    return pd.read_excel(file_path)


def read_json(file_path: str) -> dict[str, Any]:
    """Read a JSON file."""
    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def read_xml(file_path: str) -> dict[str, Any]:
    """Read an XML file."""
    with open(file_path, "r", encoding="utf-8") as file:
        return xmltodict.parse(file.read())


def read_text(file_path: str) -> str:
    """Read a plain text file."""
    return Path(file_path).read_text(
        encoding="utf-8",
        errors="replace",
    )


def read_tle(file_path: str) -> SatelliteInput:
    """Read a Two-Line Element (TLE) file."""
    lines = [line.strip() for line in read_text(file_path).splitlines() if line.strip()]

    line1_index = next(
        (i for i, line in enumerate(lines) if line.startswith("1 ")),
        None,
    )

    if line1_index is None:
        raise ValueError("TLE line 1 not found.")

    if line1_index + 1 >= len(lines):
        raise ValueError("TLE line 2 not found.")

    line1 = lines[line1_index]
    line2 = lines[line1_index + 1]

    if not line2.startswith("2 "):
        raise ValueError("Invalid TLE line 2.")

    if len(line1) < 69 or len(line2) < 69:
        raise ValueError("TLE lines are incomplete.")

    if line1[2:7] != line2[2:7]:
        raise ValueError("TLE satellite numbers do not match.")

    satellite_name = lines[line1_index - 1] if line1_index > 0 else None

    return SatelliteInput(
        satellite_name=satellite_name,
        source_format="tle",
        source_file=Path(file_path).name,
        tle_line1=line1,
        tle_line2=line2,
        metadata={
            "catalog_number": line1[2:7],
        },
    )


def read_file(file_path: str) -> Any:
    """
    Detect the input file format and call its corresponding reader.

    Supported formats:
    CSV, Excel, JSON, XML, TXT, TLE, OEM, OPM and SP3.
    """
    file_format = detect_format(file_path)

    readers = {
        "csv": read_csv,
        "excel": read_excel,
        "json": read_json,
        "xml": read_xml,
        "text": read_text,
        "tle": read_tle,
        "oem": read_oem,
        "opm": read_opm,
        "sp3": read_sp3,
    }

    reader = readers.get(file_format)

    if reader is None:
        raise NotImplementedError(
            f"The {file_format.upper()} reader has not been implemented yet."
        )

    return reader(file_path)
