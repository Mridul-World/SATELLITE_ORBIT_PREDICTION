"""Orekit JVM and environmental data initialization helpers."""

from __future__ import annotations

from pathlib import Path

import jpype

# [NASA_OREKIT_BOOTSTRAP_START]
import logging as _bl
import os as _bo
import urllib.error as _bue
import urllib.request as _bur
from pathlib import Path as _BP

_BLOG = _bl.getLogger(__name__)
DEFAULT_OREKIT_DATA_URLS: tuple[str, ...] = (
    "https://gitlab.orekit.org/orekit/orekit-data/-/archive/main/orekit-data-main.zip",
    "https://gitlab.orekit.org/orekit/orekit-data/-/archive/master/orekit-data-master.zip",
)


def _has_valid_orekit_data(target_dir: _BP) -> _BP | None:
    if not target_dir.exists():
        return None
    for n in ("orekit-data.zip", "orekit-data-main.zip", "orekit-data-master.zip"):
        c = target_dir / n
        if c.is_file() and c.stat().st_size > 1024:
            return c
    for ch in target_dir.iterdir():
        if ch.suffix == ".zip" and ch.is_file() and ch.stat().st_size > 1024:
            return ch
        if ch.is_dir() and any(ch.iterdir()):
            return target_dir
    return None


def ensure_orekit_data(
    data_dir: _BP | str | None = None, timeout_s: float = 45.0
) -> _BP:
    root = _BP(__file__).resolve().parents[2]
    tdir = _BP(data_dir) if data_dir is not None else root / "data" / "orekit-data"
    ex = _has_valid_orekit_data(tdir)
    if ex is not None:
        return ex
    rz = root / "orekit-data.zip"
    if rz.is_file() and rz.stat().st_size > 1024:
        return rz
    if _bo.getenv("OREKIT_AUTO_DOWNLOAD", "1").strip() == "0":
        raise FileNotFoundError(
            f"Orekit data missing in {tdir} (OREKIT_AUTO_DOWNLOAD=0)."
        )
    tdir.mkdir(parents=True, exist_ok=True)
    dz, tz = tdir / "orekit-data.zip", tdir / ".orekit-data.zip.tmp"
    cu = _bo.getenv("OREKIT_DATA_URL", "").strip()
    urls = (cu,) if cu else DEFAULT_OREKIT_DATA_URLS
    err: Exception | None = None
    for u in urls:
        try:
            _BLOG.info("Downloading orekit-data from %s ...", u)
            req = _bur.Request(u, headers={"User-Agent": "SatelliteOrbitConsole/1.1"})
            with _bur.urlopen(req, timeout=timeout_s) as r:
                b = r.read()
            if len(b) <= 1024:
                raise ValueError("Downloaded orekit-data too small")
            tz.write_bytes(b)
            tz.replace(dz)
            return dz
        except (_bue.URLError, OSError, ValueError) as e:
            err = e
            tz.unlink(missing_ok=True)
    raise RuntimeError(f"Unable to download orekit-data.zip into {tdir}: {err}")


# [NASA_OREKIT_BOOTSTRAP_END]

_initialized = False


def ensure_orekit_initialized(custom_data_path: str | Path | None = None) -> None:
    """Start the JVM if needed and configure Orekit environmental data."""
    ensure_orekit_data()
    global _initialized

    if _initialized:
        return

    import orekit_jpype as orekit

    if not jpype.isJVMStarted():
        orekit.initVM()

    from java.io import File
    from org.orekit.data import DataContext, DirectoryCrawler, ZipJarCrawler

    manager = DataContext.getDefault().getDataProvidersManager()
    loaded = False

    if custom_data_path is not None:
        candidate = Path(custom_data_path)
        if candidate.is_dir():
            manager.addProvider(DirectoryCrawler(File(str(candidate))))
            loaded = True
        elif candidate.is_file() and candidate.suffix.lower() == ".zip":
            manager.addProvider(ZipJarCrawler(File(str(candidate))))
            loaded = True

    if not loaded:
        project_root = Path(__file__).resolve().parents[2]
        for candidate in (
            project_root / "data" / "orekit-data",
            project_root / "data" / "orekit-data.zip",
            project_root / "orekit-data",
            project_root / "orekit-data.zip",
        ):
            if candidate.is_dir() and any(candidate.iterdir()):
                manager.addProvider(DirectoryCrawler(File(str(candidate))))
                loaded = True
                break
            if candidate.is_file() and candidate.suffix.lower() == ".zip":
                manager.addProvider(ZipJarCrawler(File(str(candidate))))
                loaded = True
                break

    if not loaded:
        from orekit_jpype.pyhelpers import setup_orekit_data

        setup_orekit_data()

    _initialized = True
