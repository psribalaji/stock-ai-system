"""
tests/test_notifications.py — Outbound notifications must never fire from a
test run or a dev machine.

Tests exercise production code that notifies (circuit breaker, kill switch,
discovery approvals). Those alerts share a channel with the live bot's real
ones, where a fake kill switch is indistinguishable from a real one. These
tests pin the guard that stops it.
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

_ROOT = Path(__file__).parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


class TestSuppressionReason:

    def test_a_test_run_is_always_suppressed(self):
        """pytest in the process is enough on its own — no env var needed."""
        from src.notifications import suppression_reason

        with patch.dict("os.environ", {}, clear=False):
            assert suppression_reason() == "test run"

    def test_pytest_env_marker_alone_suppresses(self):
        """PYTEST_CURRENT_TEST suppresses even if pytest is not in sys.modules."""
        from src.notifications import suppression_reason

        with patch.dict(sys.modules, {"pytest": None}):
            with patch.dict("os.environ", {"PYTEST_CURRENT_TEST": "x"}, clear=False):
                assert suppression_reason() == "test run"

    @pytest.mark.parametrize("value", ["0", "off", "false", "no", "OFF", "False"])
    def test_env_flag_switches_notifications_off(self, value):
        """A dev machine opts out with STOCKAI_NOTIFY=0, case-insensitively."""
        import src.notifications as notifications

        with patch.object(notifications, "_running_under_pytest", return_value=False):
            with patch.dict("os.environ", {"STOCKAI_NOTIFY": value}, clear=False):
                assert notifications.suppression_reason() == "STOCKAI_NOTIFY is off"

    def test_unset_flag_outside_tests_still_sends(self):
        """The live server needs no new env var — unset means send, as before."""
        import src.notifications as notifications

        env = {k: v for k, v in __import__("os").environ.items() if k != "STOCKAI_NOTIFY"}
        with patch.object(notifications, "_running_under_pytest", return_value=False):
            with patch.dict("os.environ", env, clear=True):
                assert notifications.suppression_reason() is None

    @pytest.mark.parametrize("value", ["1", "on", "true", ""])
    def test_other_values_send(self, value):
        """Only explicit off values suppress; anything else is treated as on."""
        import src.notifications as notifications

        with patch.object(notifications, "_running_under_pytest", return_value=False):
            with patch.dict("os.environ", {"STOCKAI_NOTIFY": value}, clear=False):
                assert notifications.suppression_reason() is None


class TestNotifySendsNothingInTests:

    def _notifier(self):
        import src.notifications as notifications
        n = notifications.Notifier.__new__(notifications.Notifier)
        n.config = MagicMock()
        n._telegram_enabled = True
        n._log_path = Path("/tmp/does-not-matter")
        return n

    @pytest.mark.allow_outbound_notifications
    def test_notify_makes_no_http_call(self):
        """The headline guarantee: no Telegram request leaves a test run."""
        with patch("httpx.post") as post:
            self._notifier().notify("KILL SWITCH: drawdown — all positions closed",
                                    level="critical")
            post.assert_not_called()

    @pytest.mark.allow_outbound_notifications
    def test_notify_does_not_touch_the_shared_feed(self):
        """A test must not add rows to the feed that syncs to S3."""
        n = self._notifier()
        with patch.object(type(n), "_log_to_parquet") as log:
            n.notify("Circuit breaker — trading paused", level="critical")
            log.assert_not_called()

    @pytest.mark.allow_outbound_notifications
    def test_direct_sender_call_is_also_blocked(self):
        """Even calling _send_telegram directly reaches no network."""
        with patch("httpx.post") as post:
            self._notifier()._send_telegram("hello")
            post.assert_not_called()

    @pytest.mark.allow_outbound_notifications
    def test_sends_when_not_suppressed(self):
        """The guard is the only thing holding it back — wiring still works."""
        import src.notifications as notifications

        n = self._notifier()
        with patch.object(notifications, "suppression_reason", return_value=None):
            with patch.object(type(n), "_log_to_parquet") as log:
                with patch.object(type(n), "_send_telegram") as send:
                    n.notify("NVDA BUY placed", level="trade", ticker="NVDA")
                    log.assert_called_once()
                    send.assert_called_once()


class TestTelegramBotIsAlsoGuarded:

    def _bot(self):
        from src.notifications.telegram_bot import TelegramBot
        bot = TelegramBot.__new__(TelegramBot)
        bot._token = "token"
        bot._chat_id = "chat"
        bot._running = False
        bot._offset = 0
        return bot

    def test_reply_sends_nothing_in_a_test_run(self):
        """The interactive bot cannot answer in the live chat from a test."""
        with patch("httpx.post") as post:
            self._bot()._send("answer")
            post.assert_not_called()

    def test_polling_does_not_start_in_a_test_run(self):
        """A test must not pick up and act on real chat commands."""
        with patch("threading.Thread") as thread:
            self._bot().start_background()
            thread.assert_not_called()


class TestProductionCodeStaysQuietInTests:

    def test_risk_manager_circuit_breaker_sends_nothing(self):
        """The alerts that caused the confusion are covered end to end."""
        from src.notifications import notify

        with patch("httpx.post") as post:
            notify("Circuit breaker: daily loss limit — trading paused", level="critical")
            notify("KILL SWITCH: drawdown — all positions should be closed",
                   level="critical")
            post.assert_not_called()

    def test_discovery_approval_sends_nothing(self, tmp_path: Path):
        """UniverseManager approvals — the LIVE/BOTH/FREE/QUIET class of alert."""
        from src.discovery.universe_manager import UniverseManager
        sys.path.insert(0, str(Path(__file__).parent))
        from test_discovery import _make_screened

        manager = UniverseManager(base_path=str(tmp_path), sync_to_s3=False,
                                  auto_approve=True, auto_approve_min_score=0.0)
        with patch("httpx.post") as post:
            manager.add_candidates([_make_screened("FAKE", mention_spike=20.0)])
            post.assert_not_called()
