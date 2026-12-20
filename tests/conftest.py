"""
tests/conftest.py — Test-wide safety net.

Tests exercise production code that notifies (RiskManager's circuit breaker and
kill switch, the scheduler's scan summaries, UniverseManager's approvals). With
real keys in .env those alerts used to go to the real Telegram chat and the real
S3 activity feed, where a fake kill switch is indistinguishable from a real one.

Two layers stop that here:
  1. src.notifications.suppression_reason() already returns "test run" whenever
     pytest is in the process, so nothing is sent even without this file.
  2. The autouse fixtures below patch the senders anyway and FAIL a test that
     tries to reach the network or write the shared feed, so a future change
     that removes layer 1 is caught by the suite rather than by a phone buzz.

Nothing here mocks business logic — only outbound side effects.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


@pytest.fixture(autouse=True, scope="session")
def _notifications_off_for_the_whole_session():
    """Belt and braces: mark the process as notification-free."""
    previous = os.environ.get("STOCKAI_NOTIFY")
    os.environ["STOCKAI_NOTIFY"] = "0"
    yield
    if previous is None:
        os.environ.pop("STOCKAI_NOTIFY", None)
    else:
        os.environ["STOCKAI_NOTIFY"] = previous


@pytest.fixture(autouse=True)
def no_outbound_notifications(monkeypatch, request):
    """
    Fail any test that tries to send a Telegram message or sync a notification
    to S3, instead of letting it reach a real channel.

    A test that deliberately exercises the sender can opt out with
    @pytest.mark.allow_outbound_notifications — it still cannot reach the
    network, because suppression_reason() blocks test runs regardless.
    """
    if request.node.get_closest_marker("allow_outbound_notifications"):
        return

    def _blocked_telegram(*_args, **_kwargs):
        raise AssertionError(
            "A test tried to send a Telegram message. Outbound notifications are "
            "blocked in tests — patch notify() in the test, or mark it with "
            "@pytest.mark.allow_outbound_notifications if the send itself is "
            "what is under test."
        )

    def _blocked_feed(*_args, **_kwargs):
        raise AssertionError(
            "A test tried to write the shared notification feed. That feed syncs "
            "to S3 and feeds the live dashboard — tests must not add rows to it."
        )

    import src.notifications as notifications

    monkeypatch.setattr(notifications.Notifier, "_send_telegram", _blocked_telegram)
    monkeypatch.setattr(notifications.Notifier, "_log_to_parquet", _blocked_feed)

    # Reset the module-level singleton so each test builds a patched Notifier.
    monkeypatch.setattr(notifications, "_notifier", None, raising=False)


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "allow_outbound_notifications: let this test call the notification "
        "senders directly (they are still blocked from the network)",
    )
