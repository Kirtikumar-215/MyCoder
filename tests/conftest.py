"""Pytest session configuration enforcing offline-safe default tiers and opt-in live tests."""

from __future__ import annotations

import os
import pytest


_LIVE_MARKERS = {"windows_integration", "live_chatgpt", "live_ollama"}


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Assign default tier markers cleanly and skip live tests unless MYCODER_RUN_LIVE_INTEGRATION=1."""
    live_enabled = os.environ.get("MYCODER_RUN_LIVE_INTEGRATION", "").strip() == "1"
    for item in items:
        existing_markers = {m.name for m in item.iter_markers()}

        if not existing_markers & (_LIVE_MARKERS | {"unit", "simulated", "gui"}):
            node = item.nodeid.lower()
            if "simulated" in node or "regression" in node or "orchestrator" in node:
                item.add_marker(pytest.mark.simulated)
            else:
                item.add_marker(pytest.mark.unit)

        if not live_enabled and (existing_markers & _LIVE_MARKERS):
            item.add_marker(
                pytest.mark.skip(
                    reason="Live integration test requires MYCODER_RUN_LIVE_INTEGRATION=1."
                )
            )
