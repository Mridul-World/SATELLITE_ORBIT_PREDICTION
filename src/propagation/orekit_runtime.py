"""Orekit JVM and environmental data initialization helpers."""

from __future__ import annotations

from pathlib import Path

import jpype

_initialized = False


def ensure_orekit_initialized(custom_data_path: str | Path | None = None) -> None:
    """Start the JVM if needed and configure Orekit environmental data."""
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
