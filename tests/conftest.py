"""Pytest configuration for clean JVM shutdown with JPype/Orekit."""

from __future__ import annotations

import os
import sys

import pytest


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Exit cleanly after tests pass to avoid JPype JVM teardown segfaults."""
    if exitstatus == 0:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
