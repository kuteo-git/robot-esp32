"""r1_watchdog is now just a nightly reboot: it fires once in the configured hour each day, and it
never force-stops anything (the active-recovery logic that could was removed).

Run: services/.venv-xiaozhi/bin/python -m pytest services/tests/test_r1_watchdog.py
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import r1_watchdog as wd  # noqa: E402


def test_due_for_reboot_fires_once_in_the_hour():
    # In the reboot hour, not yet done today -> due.
    assert wd.due_for_reboot(4, "2026-12-02", 4, "") is True
    assert wd.due_for_reboot(4, "2026-12-02", 4, "2026-12-01") is True
    # Already rebooted today -> not again, even still in the hour.
    assert wd.due_for_reboot(4, "2026-12-02", 4, "2026-12-02") is False
    # Wrong hour -> not due.
    assert wd.due_for_reboot(3, "2026-12-02", 4, "") is False
    assert wd.due_for_reboot(5, "2026-12-02", 4, "") is False
    # Disabled.
    assert wd.due_for_reboot(4, "2026-12-02", -1, "") is False


def test_module_never_force_stops():
    # No active recovery remains, so nothing may force-stop the persistent player (that killed it).
    code = open(os.path.join(os.path.dirname(__file__), "..", "r1_watchdog.py")).read()
    assert "force-stop" not in code


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-v"]))
