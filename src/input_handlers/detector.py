from pathlib import Path

SUPPORTED_FORMATS = {
    ".csv": "csv",
    ".xlsx": "excel",
    ".xls": "excel",
    ".json": "json",
    ".xml": "xml",
    ".tle": "tle",
    ".txt": "text",
    ".oem": "oem",
    ".opm": "opm",
    ".sp3": "sp3",
    ".pdf": "pdf",
    ".docx": "docx",
}


def detect_format(file_name: str) -> str:
    """
    Detect the file format using its extension.
    """

    extension = Path(file_name).suffix.lower()

    if extension not in SUPPORTED_FORMATS:
        raise ValueError(f"Unsupported file extension: {extension}")

    return SUPPORTED_FORMATS[extension]
