"""Orekit JVM and data initialization helpers."""

from __future__ import annotations

import jpype

_initialized = False


def ensure_orekit_initialized() -> None:
    """Start the JVM if needed and load the installed Orekit data package."""
    global _initialized

    if _initialized:
        return

    import orekit_jpype as orekit

    if not jpype.isJVMStarted():
        orekit.initVM()

    # Import this only after the JVM has started.
    from orekit_jpype.pyhelpers import setup_orekit_data

    setup_orekit_data()
    _initialized = True
