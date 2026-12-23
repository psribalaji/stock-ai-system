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


@pytest.fixture(autouse=True)
def no_s3_from_tests(monkeypatch, request):
    """
    Stop any test from reaching the shared S3 bucket.

    Some tests build a real ParquetStore against the repo's own data/ directory
    with sync_to_s3 on, so a save inside a test can upload over an object the
    live bot shares — data/audit/take_profits.json and trailing_stops.json are
    written by three tests in test_phase1/test_phase2 this way. Nothing in the
    suite needs S3 to be real: the tests that exercise the S3 paths inject their
    own fake client.

    Uploads become no-ops (the local write still happens, so the assertions that
    depend on it still hold) and building a client fails loudly.
    """
    if request.node.get_closest_marker("allow_s3"):
        return

    from src.ingestion.storage import ParquetStore

    def _skipped_upload(self, _path):
        """Do nothing — the real method's only effect is the upload."""
        return None

    def _no_client(self):
        raise AssertionError(
            "A test tried to build an S3 client. Tests must not reach the "
            "shared bucket — inject a fake client, or pass sync_to_s3=False."
        )

    monkeypatch.setattr(ParquetStore, "_s3_upload", _skipped_upload)
    monkeypatch.setattr(ParquetStore, "_get_s3", _no_client)


@pytest.fixture(autouse=True)
def _no_near_miss_writes_into_the_repo(monkeypatch, request):
    """
    Keep the near-miss log out of the repo's own data/ directory.

    It is on by default in config, and the scheduler records a watchlist row on
    every scoring cycle — so a scheduler test built against the real config
    wrote data/analysis/near_miss/YYYY-MM.parquet into the working tree. The
    log is disabled here; a test that wants it passes base_path and
    enabled=True explicitly, which bypasses this.
    """
    if "allow_near_miss_log" in request.keywords:
        return

    from src.monitoring.near_miss_log import NearMissLog

    real_init = NearMissLog.__init__

    def _disabled_init(self, *args, **kwargs):
        real_init(self, *args, **kwargs)
        if kwargs.get("enabled") is None and kwargs.get("base_path") is None:
            self._enabled = False

    monkeypatch.setattr(NearMissLog, "__init__", _disabled_init)


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "allow_outbound_notifications: let this test call the notification "
        "senders directly (they are still blocked from the network)",
    )
    config.addinivalue_line(
        "markers",
        "allow_near_miss_log: let this test build a NearMissLog from config "
        "(it writes under the configured data path — give it a tmp_path)",
    )
    config.addinivalue_line(
        "markers",
        "allow_s3: let this test call ParquetStore's real S3 methods (there is "
        "no reason to — inject a fake client instead)",
    )
    config.addinivalue_line(
        "markers",
        "smoke: dashboard smoke tests — run in their own process in CI",
    )
