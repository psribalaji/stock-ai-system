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


# ── Shared-feed merge ─────────────────────────────────────────────
#
# The notification feed is ONE object in S3 written by more than one machine
# (the live server, and anything run by hand). Each writer used to append to its
# own local file and then upload over the top, so whichever wrote last replaced
# every row the others had added. These tests pin the merge that fixes it.


class _FakeStore:
    """Stands in for ParquetStore — records uploads, never touches S3."""

    def __init__(self, remote: "pd.DataFrame | None" = None, status: str = "ok"):
        import pandas as pd
        self.remote = pd.DataFrame() if remote is None else remote
        self.status = status
        self.uploaded: list = []
        self.reads = 0

    def s3_read_parquet(self, path):
        self.reads += 1
        return self.remote.copy(), self.status

    def _s3_upload(self, path):
        self.uploaded.append(Path(path))


def _feed_row(ts: str, message: str, level: str = "info", ticker: str = ""):
    import pandas as pd
    return {
        "timestamp": pd.Timestamp(ts, tz="UTC"),
        "level": level,
        "icon": "📊",
        "message": message,
        "ticker": ticker,
        "data": "",
    }


class TestFeedMerge:

    def _notifier(self, tmp_path: Path, store):
        """A Notifier writing to tmp_path, with the S3 store replaced."""
        import src.notifications as notifications
        n = notifications.Notifier.__new__(notifications.Notifier)
        n.config = MagicMock()
        n._telegram_enabled = False
        n._log_path = tmp_path
        n._store = lambda: store
        return n

    def _write(self, notifier, ts: str, message: str, level: str = "info",
               ticker: str = ""):
        """Call the feed writer with the suppression guard lifted."""
        import pandas as pd
        import src.notifications as notifications
        with patch.object(notifications, "suppression_reason", return_value=None):
            notifier._log_to_parquet(
                pd.Timestamp(ts, tz="UTC").to_pydatetime(),
                level, "📊", message, ticker, None,
            )

    def _read(self, tmp_path: Path, month: str = "2026-12"):
        import pandas as pd
        return pd.read_parquet(tmp_path / f"{month}.parquet")

    @pytest.mark.allow_outbound_notifications
    def test_rows_only_in_s3_survive_a_local_write(self, tmp_path: Path):
        """The bug: a writer with a short local file used to wipe the rest."""
        import pandas as pd
        remote = pd.DataFrame([
            _feed_row("2026-12-01T10:00:00", "server alert one", "critical"),
            _feed_row("2026-12-02T10:00:00", "server alert two", "warning"),
        ])
        store = _FakeStore(remote=remote)
        n = self._notifier(tmp_path, store)

        self._write(n, "2026-12-03T10:00:00", "new local event", "trade", "NVDA")

        messages = self._read(tmp_path)["message"].tolist()
        assert messages == ["server alert one", "server alert two", "new local event"]

    @pytest.mark.allow_outbound_notifications
    def test_local_only_rows_are_kept_too(self, tmp_path: Path):
        """A local row S3 has not seen yet is merged in, not dropped."""
        import pandas as pd
        pd.DataFrame([_feed_row("2026-12-01T09:00:00", "local only")]).to_parquet(
            tmp_path / "2026-12.parquet", index=False)
        store = _FakeStore(remote=pd.DataFrame([
            _feed_row("2026-12-01T10:00:00", "remote only")]))
        n = self._notifier(tmp_path, store)

        self._write(n, "2026-12-01T11:00:00", "newest")

        assert self._read(tmp_path)["message"].tolist() == [
            "local only", "remote only", "newest"]

    @pytest.mark.allow_outbound_notifications
    def test_rows_in_both_copies_are_not_duplicated(self, tmp_path: Path):
        """Merging runs on every write — it must not grow the feed each time."""
        import pandas as pd
        shared = _feed_row("2026-12-01T10:00:00", "same event", "critical")
        pd.DataFrame([shared]).to_parquet(tmp_path / "2026-12.parquet", index=False)
        store = _FakeStore(remote=pd.DataFrame([shared]))
        n = self._notifier(tmp_path, store)

        self._write(n, "2026-12-01T11:00:00", "newest")

        df = self._read(tmp_path)
        assert len(df) == 2
        assert (df["message"] == "same event").sum() == 1

    @pytest.mark.allow_outbound_notifications
    def test_repeated_writes_stay_stable(self, tmp_path: Path):
        """Writing the same event twice adds one row, not two."""
        store = _FakeStore()
        n = self._notifier(tmp_path, store)

        self._write(n, "2026-12-01T10:00:00", "repeat me", "trade", "NVDA")
        # The second write sees its own row back from "S3".
        store.remote = self._read(tmp_path)
        self._write(n, "2026-12-01T10:00:00", "repeat me", "trade", "NVDA")

        assert len(self._read(tmp_path)) == 1

    @pytest.mark.allow_outbound_notifications
    def test_feed_is_sorted_oldest_first(self, tmp_path: Path):
        import pandas as pd
        store = _FakeStore(remote=pd.DataFrame([
            _feed_row("2026-12-05T10:00:00", "later"),
            _feed_row("2026-12-01T10:00:00", "earlier"),
        ]))
        n = self._notifier(tmp_path, store)

        self._write(n, "2026-12-03T10:00:00", "middle")

        assert self._read(tmp_path)["message"].tolist() == [
            "earlier", "middle", "later"]

    @pytest.mark.allow_outbound_notifications
    def test_s3_is_read_before_it_is_written(self, tmp_path: Path):
        store = _FakeStore()
        n = self._notifier(tmp_path, store)

        self._write(n, "2026-12-01T10:00:00", "event")

        assert store.reads == 1
        assert len(store.uploaded) == 1

    @pytest.mark.allow_outbound_notifications
    def test_unreadable_s3_copy_is_not_overwritten(self, tmp_path: Path):
        """If the shared object cannot be read, uploading would drop its rows."""
        store = _FakeStore(status="error")
        n = self._notifier(tmp_path, store)

        self._write(n, "2026-12-01T10:00:00", "event")

        assert store.uploaded == []                      # nothing overwritten
        assert self._read(tmp_path)["message"].tolist() == ["event"]  # kept locally

    @pytest.mark.allow_outbound_notifications
    def test_first_ever_write_uploads(self, tmp_path: Path):
        """status 'missing' means there is nothing to lose — upload."""
        store = _FakeStore(status="missing")
        n = self._notifier(tmp_path, store)

        self._write(n, "2026-12-01T10:00:00", "first event")

        assert len(store.uploaded) == 1

    @pytest.mark.allow_outbound_notifications
    def test_corrupt_local_file_does_not_lose_s3_rows(self, tmp_path: Path):
        import pandas as pd
        (tmp_path / "2026-12.parquet").write_bytes(b"not a parquet file")
        store = _FakeStore(remote=pd.DataFrame([
            _feed_row("2026-12-01T10:00:00", "server alert")]))
        n = self._notifier(tmp_path, store)

        self._write(n, "2026-12-01T11:00:00", "event")

        assert self._read(tmp_path)["message"].tolist() == ["server alert", "event"]

    @pytest.mark.allow_outbound_notifications
    def test_suppressed_process_writes_nothing_at_all(self, tmp_path: Path):
        """A dev machine or test must not write the file or reach S3, even when
        _log_to_parquet is called directly."""
        import pandas as pd
        store = _FakeStore()
        n = self._notifier(tmp_path, store)

        n._log_to_parquet(pd.Timestamp("2026-12-01T10:00:00", tz="UTC").to_pydatetime(),
                          "critical", "☠️", "KILL SWITCH (fake)", "", None)

        assert not (tmp_path / "2026-12.parquet").exists()
        assert store.reads == 0
        assert store.uploaded == []

    @pytest.mark.allow_outbound_notifications
    def test_no_store_still_writes_locally(self, tmp_path: Path):
        """If ParquetStore cannot be built, the local feed still records."""
        n = self._notifier(tmp_path, None)

        self._write(n, "2026-12-01T10:00:00", "event")

        assert self._read(tmp_path)["message"].tolist() == ["event"]


class TestS3ReadParquetStatus:
    """ParquetStore.s3_read_parquet — no network, no live config."""

    def _store(self, sync: bool):
        from src.ingestion.storage import ParquetStore
        s = ParquetStore.__new__(ParquetStore)
        s.base = Path("/tmp/does-not-matter")
        s._sync = sync
        s._bucket = "test-bucket"
        s._prefix = "market-data"
        s._s3 = None
        return s

    def test_sync_disabled_reads_nothing(self):
        df, status = self._store(sync=False).s3_read_parquet(
            Path("/tmp/does-not-matter/notifications/2026-12.parquet"))
        assert status == "disabled"
        assert df.empty

    def test_missing_object_is_not_an_error(self):
        store = self._store(sync=True)
        err = Exception("nope")
        err.response = {"Error": {"Code": "NoSuchKey"}}
        client = MagicMock()
        client.get_object.side_effect = err
        with patch.object(type(store), "_get_s3", return_value=client):
            df, status = store.s3_read_parquet(
                Path("/tmp/does-not-matter/notifications/2026-12.parquet"))
        assert status == "missing"

    def test_unreachable_s3_reports_error(self):
        store = self._store(sync=True)
        client = MagicMock()
        client.get_object.side_effect = Exception("connection reset")
        with patch.object(type(store), "_get_s3", return_value=client):
            df, status = store.s3_read_parquet(
                Path("/tmp/does-not-matter/notifications/2026-12.parquet"))
        assert status == "error"

    def test_object_is_parsed(self):
        import io
        import pandas as pd
        buf = io.BytesIO()
        pd.DataFrame([_feed_row("2026-12-01T10:00:00", "from s3")]).to_parquet(buf, index=False)
        store = self._store(sync=True)
        client = MagicMock()
        client.get_object.return_value = {"Body": MagicMock(read=lambda: buf.getvalue())}
        with patch.object(type(store), "_get_s3", return_value=client):
            df, status = store.s3_read_parquet(
                Path("/tmp/does-not-matter/notifications/2026-12.parquet"))
        assert status == "ok"
        assert df["message"].tolist() == ["from s3"]
