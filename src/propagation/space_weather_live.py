"""Live CelesTrak SW-Last5Years.txt downloader & Orekit CSSI atmosphere helper."""

from __future__ import annotations

import pathlib
import urllib.request
from typing import Any

SW_URL = "https://celestrak.org/SpaceData/SW-Last5Years.txt"
EOP_URL = "https://celestrak.org/SpaceData/EOP-Last5Years.txt"
DEFAULT_DIR = pathlib.Path("data/space_weather")


def download_space_weather_files(
    target_dir: pathlib.Path = DEFAULT_DIR,
    timeout_s: int = 20,
    force: bool = False,
) -> dict[str, pathlib.Path]:
    """Download lightweight 5-year CelesTrak SW and EOP files (no login required)."""
    target_dir.mkdir(parents=True, exist_ok=True)
    files = {"sw": SW_URL, "eop": EOP_URL}
    names = {"sw": "SW-Last5Years.txt", "eop": "EOP-Last5Years.txt"}
    out: dict[str, pathlib.Path] = {}
    for key, url in files.items():
        dest = target_dir / names[key]
        if force or not dest.exists() or dest.stat().st_size == 0:
            req = urllib.request.Request(
                url, headers={"User-Agent": "OrbitConsole/1.0"}
            )
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                dest.write_bytes(resp.read())
        out[key] = dest
    return out


def build_orekit_nrlmsise00_cssi(
    sun_provider: Any,
    earth_shape: Any,
    sw_path: pathlib.Path = DEFAULT_DIR / "SW-Last5Years.txt",
) -> Any:
    """Create Orekit NRLMSISE00 backed by SW-Last5Years.txt with 3-hr Ap history."""
    if not sw_path.exists() or sw_path.stat().st_size == 0:
        download_space_weather_files(sw_path.parent, force=True)

    from org.orekit.models.earth.atmosphere import NRLMSISE00
    from org.orekit.models.earth.atmosphere.data import CssiSpaceWeatherData

    try:
        from java.io import File
        from org.orekit.data import DataSource

        cssi_data = CssiSpaceWeatherData(DataSource(File(str(sw_path.resolve()))))
    except (ImportError, TypeError, RuntimeError):
        cssi_data = CssiSpaceWeatherData(str(sw_path.resolve()))

    atm = NRLMSISE00(cssi_data, sun_provider, earth_shape)
    if hasattr(atm, "withSwitch"):
        try:
            atm = atm.withSwitch(9, -1)
        except (TypeError, RuntimeError):
            pass
    return atm
