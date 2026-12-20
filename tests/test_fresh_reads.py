"""
tests/test_fresh_reads.py — The dashboard reads what the bot actually wrote.

The dashboard runs on Streamlit Cloud, the bot on the server, and they share the
S3 objects. Downloading only what is missing locally meant a container served the
first snapshot it ever fetched for its whole life: today's signals, this month's
audit and feed, the watchlist, and the stop state the bot never uploaded at all.

Every test here drives a fake S3 client. Nothing touches live config, the network
or notifications.
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

_ROOT = Path(__file__).parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _store(tmp_path: Path, sync: bool = True, refresh: bool = True):
    """A ParquetStore built without touching live config."""
    from src.ingestion.storage import ParquetStore
    s = ParquetStore.__new__(ParquetStore)
    s.base = tmp_path
    s._sync = sync
    s._bucket = "test-bucket"
    s._prefix = "market-data"
    s._s3 = None
    s._refresh_reads = refresh
    return s


@pytest.fixture(autouse=True)
def _clear_check_cache():
    """Each test starts with no recorded S3 checks."""
    from src.ingestion.storage import invalidate_refresh_cache
    invalidate_refresh_cache()
    yield
    invalidate_refresh_cache()


def _write(path: Path, text: str = "local", age_s: float = 0.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    if age_s:
        import os
        old = time.time() - age_s
        os.utime(path, (old, old))


def _client(etag: str = "abc", last_modified: datetime | None = None,
            writes: str = "remote"):
    """A fake S3 client whose download writes known content."""
    client = MagicMock()
    client.head_object.return_value = {
        "ETag": f'"{etag}"',
        "LastModified": last_modified or datetime.now(timezone.utc),
    }

    def _download(bucket, key, dest):
        Path(dest).parent.mkdir(parents=True, exist_ok=True)
        Path(dest).write_text(writes)

    client.download_file.side_effect = _download
    return client


# ── s3_refresh ────────────────────────────────────────────────────


class TestS3Refresh:

    def test_newer_remote_replaces_the_local_copy(self, tmp_path: Path):
        """The bug: a stale local file was kept forever once it existed."""
        store = _store(tmp_path)
        path = tmp_path / "signals" / "2026-12-21.parquet"
        _write(path, "stale", age_s=600)
        client = _client(last_modified=datetime.now(timezone.utc))

        with patch.object(type(store), "_get_s3", return_value=client):
            replaced = store.s3_refresh(path)

        assert replaced is True
        assert path.read_text() == "remote"

    def test_older_remote_does_not_clobber_a_local_write(self, tmp_path: Path):
        """On the writer's own machine the local file is the newer one."""
        store = _store(tmp_path)
        path = tmp_path / "audit" / "trailing_stops.json"
        _write(path, "just written")
        client = _client(last_modified=datetime.now(timezone.utc) - timedelta(hours=1))

        with patch.object(type(store), "_get_s3", return_value=client):
            replaced = store.s3_refresh(path)

        assert replaced is False
        assert path.read_text() == "just written"
        client.download_file.assert_not_called()

    def test_missing_local_file_is_downloaded(self, tmp_path: Path):
        store = _store(tmp_path)
        path = tmp_path / "signals" / "2026-12-21.parquet"
        client = _client()

        with patch.object(type(store), "_get_s3", return_value=client):
            assert store.s3_refresh(path) is True
        assert path.read_text() == "remote"

    def test_a_second_check_inside_the_window_costs_nothing(self, tmp_path: Path):
        """At most one HEAD per object per minute."""
        store = _store(tmp_path)
        path = tmp_path / "signals" / "2026-12-21.parquet"
        _write(path, "stale", age_s=600)
        client = _client()

        with patch.object(type(store), "_get_s3", return_value=client):
            store.s3_refresh(path)
            store.s3_refresh(path)
            store.s3_refresh(path)

        assert client.head_object.call_count == 1

    def test_force_checks_again(self, tmp_path: Path):
        """What the Refresh button needs."""
        store = _store(tmp_path)
        path = tmp_path / "signals" / "2026-12-21.parquet"
        _write(path, "stale", age_s=600)
        client = _client()

        with patch.object(type(store), "_get_s3", return_value=client):
            store.s3_refresh(path)
            store.s3_refresh(path, force=True)

        assert client.head_object.call_count == 2

    def test_unchanged_etag_skips_the_download(self, tmp_path: Path):
        store = _store(tmp_path)
        path = tmp_path / "signals" / "2026-12-21.parquet"
        _write(path, "stale", age_s=600)
        client = _client(etag="same")

        with patch.object(type(store), "_get_s3", return_value=client):
            store.s3_refresh(path)                      # downloads
            client.download_file.reset_mock()
            store.s3_refresh(path, max_age_s=0)         # same ETag → nothing
        client.download_file.assert_not_called()

    def test_changed_etag_downloads_again(self, tmp_path: Path):
        store = _store(tmp_path)
        path = tmp_path / "signals" / "2026-12-21.parquet"
        _write(path, "stale", age_s=600)
        client = _client(etag="first")

        with patch.object(type(store), "_get_s3", return_value=client):
            store.s3_refresh(path)
            client.head_object.return_value = {
                "ETag": '"second"',
                "LastModified": datetime.now(timezone.utc) + timedelta(seconds=30),
            }
            client.download_file.reset_mock()
            store.s3_refresh(path, max_age_s=0)
        client.download_file.assert_called_once()

    def test_sync_disabled_does_nothing(self, tmp_path: Path):
        store = _store(tmp_path, sync=False)
        path = tmp_path / "signals" / "2026-12-21.parquet"
        with patch.object(type(store), "_get_s3") as get_s3:
            assert store.s3_refresh(path) is False
            get_s3.assert_not_called()

    def test_unreachable_s3_leaves_the_local_file_alone(self, tmp_path: Path):
        store = _store(tmp_path)
        path = tmp_path / "signals" / "2026-12-21.parquet"
        _write(path, "local copy")
        client = MagicMock()
        client.head_object.side_effect = Exception("connection reset")

        with patch.object(type(store), "_get_s3", return_value=client):
            assert store.s3_refresh(path) is False
        assert path.read_text() == "local copy"

    def test_invalidate_cache_forces_the_next_check(self, tmp_path: Path):
        from src.ingestion.storage import invalidate_refresh_cache
        store = _store(tmp_path)
        path = tmp_path / "signals" / "2026-12-21.parquet"
        _write(path, "stale", age_s=600)
        client = _client()

        with patch.object(type(store), "_get_s3", return_value=client):
            store.s3_refresh(path)
            invalidate_refresh_cache()
            store.s3_refresh(path)

        assert client.head_object.call_count == 2


class TestDownloadRespectsReaderMode:

    def test_reader_rechecks_an_existing_file(self, tmp_path: Path):
        store = _store(tmp_path, refresh=True)
        path = tmp_path / "raw" / "NVDA.parquet"
        _write(path, "stale", age_s=600)
        client = _client()

        with patch.object(type(store), "_get_s3", return_value=client):
            store._s3_download(path)
        assert path.read_text() == "remote"

    def test_writer_keeps_its_own_file(self, tmp_path: Path):
        """The bot must not pay for a HEAD on every read it already has."""
        store = _store(tmp_path, refresh=False)
        path = tmp_path / "raw" / "NVDA.parquet"
        _write(path, "mine")
        client = _client()

        with patch.object(type(store), "_get_s3", return_value=client):
            store._s3_download(path)
        client.head_object.assert_not_called()
        assert path.read_text() == "mine"

    def test_env_var_sets_the_default(self):
        """The dashboard switches the whole process into reader mode."""
        from src.ingestion.storage import _env_refresh_reads
        with patch.dict("os.environ", {"STOCKAI_S3_REFRESH_READS": "1"}):
            assert _env_refresh_reads() is True
        with patch.dict("os.environ", {"STOCKAI_S3_REFRESH_READS": "0"}):
            assert _env_refresh_reads() is False


# ── Directory reads (signals, audit) ──────────────────────────────


def _page(*objects):
    return [{"Contents": list(objects)}]


class TestSyncDirRefresh:

    def _paginated(self, objects):
        client = _client()
        paginator = MagicMock()
        paginator.paginate.return_value = _page(*objects)
        client.get_paginator.return_value = paginator
        return client

    def test_changed_remote_file_is_re_downloaded(self, tmp_path: Path):
        """Today's signals file changes all day — the old code fetched it once."""
        store = _store(tmp_path, refresh=True)
        local = tmp_path / "signals" / "2026-12-21.parquet"
        _write(local, "morning", age_s=600)
        client = self._paginated([{
            "Key": "market-data/signals/2026-12-21.parquet",
            "ETag": '"newer"',
            "LastModified": datetime.now(timezone.utc),
        }])

        with patch.object(type(store), "_get_s3", return_value=client):
            store._s3_sync_dir("signals")

        assert local.read_text() == "remote"

    def test_unchanged_remote_file_is_left_alone(self, tmp_path: Path):
        store = _store(tmp_path, refresh=True)
        local = tmp_path / "audit" / "2026-12.parquet"
        _write(local, "mine")
        client = self._paginated([{
            "Key": "market-data/audit/2026-12.parquet",
            "ETag": '"x"',
            "LastModified": datetime.now(timezone.utc) - timedelta(hours=2),
        }])

        with patch.object(type(store), "_get_s3", return_value=client):
            store._s3_sync_dir("audit")

        assert local.read_text() == "mine"
        client.download_file.assert_not_called()

    def test_listing_is_throttled(self, tmp_path: Path):
        store = _store(tmp_path, refresh=True)
        client = self._paginated([])

        with patch.object(type(store), "_get_s3", return_value=client):
            store._s3_sync_dir("signals")
            store._s3_sync_dir("signals")
            store._s3_sync_dir("signals")

        assert client.get_paginator.call_count == 1

    def test_writer_mode_only_fetches_missing_files(self, tmp_path: Path):
        store = _store(tmp_path, refresh=False)
        local = tmp_path / "signals" / "2026-12-21.parquet"
        _write(local, "mine")
        client = self._paginated([{
            "Key": "market-data/signals/2026-12-21.parquet",
            "ETag": '"newer"',
            "LastModified": datetime.now(timezone.utc),
        }])

        with patch.object(type(store), "_get_s3", return_value=client):
            store._s3_sync_dir("signals")

        assert local.read_text() == "mine"


class TestLatestModified:

    def test_returns_the_newest_timestamp(self, tmp_path: Path):
        store = _store(tmp_path)
        older = datetime(2026, 12, 21, 14, 0, tzinfo=timezone.utc)
        newer = datetime(2026, 12, 21, 16, 30, tzinfo=timezone.utc)
        client = MagicMock()
        paginator = MagicMock()
        paginator.paginate.return_value = _page(
            {"Key": "market-data/signals/a.parquet", "LastModified": older},
            {"Key": "market-data/audit/b.parquet", "LastModified": newer},
        )
        client.get_paginator.return_value = paginator

        with patch.object(type(store), "_get_s3", return_value=client):
            assert store.s3_latest_modified(["signals", "audit"]) == newer

    def test_sync_off_returns_none(self, tmp_path: Path):
        store = _store(tmp_path, sync=False)
        assert store.s3_latest_modified(["signals"]) is None

    def test_unreachable_s3_returns_none(self, tmp_path: Path):
        store = _store(tmp_path)
        client = MagicMock()
        client.get_paginator.side_effect = Exception("no network")
        with patch.object(type(store), "_get_s3", return_value=client):
            assert store.s3_latest_modified(["signals"]) is None


# ── Activity feed read ────────────────────────────────────────────


class TestFeedReadsS3:

    def _notifier(self, tmp_path: Path, store):
        import src.notifications as notifications
        n = notifications.Notifier.__new__(notifications.Notifier)
        n.config = MagicMock()
        n._telegram_enabled = False
        n._log_path = tmp_path
        n._store = lambda: store
        return n

    def _feed_rows(self, *messages):
        return pd.DataFrame([
            {
                "timestamp": pd.Timestamp("2026-12-21T10:0%d:00" % i, tz="UTC"),
                "level": "info", "icon": "📊", "message": m, "ticker": "", "data": "",
            }
            for i, m in enumerate(messages)
        ])

    def test_feed_shows_rows_only_present_in_s3(self, tmp_path: Path):
        """The dashboard writes no feed rows, so locally there is nothing."""
        month = datetime.now(timezone.utc).strftime("%Y-%m")
        remote = self._feed_rows("bot alert one", "bot alert two")
        store = MagicMock()
        store.s3_read_parquet.return_value = (remote, "ok")
        n = self._notifier(tmp_path, store)

        feed = n.get_feed(limit=50)

        assert sorted(feed["message"]) == ["bot alert one", "bot alert two"]
        asked = {Path(c[0][0]).stem for c in store.s3_read_parquet.call_args_list}
        assert month in asked          # this month is always checked in S3

    def test_local_and_remote_rows_are_merged_without_duplicates(self, tmp_path: Path):
        month = datetime.now(timezone.utc).strftime("%Y-%m")
        shared = self._feed_rows("shared row")
        remote = pd.concat([shared, self._feed_rows("remote only")], ignore_index=True)
        shared.to_parquet(tmp_path / f"{month}.parquet", index=False)
        store = MagicMock()
        store.s3_read_parquet.return_value = (remote, "ok")
        n = self._notifier(tmp_path, store)

        feed = n.get_feed(limit=50)

        assert len(feed) == 2
        assert (feed["message"] == "shared row").sum() == 1

    def test_newest_first_and_limited(self, tmp_path: Path):
        remote = self._feed_rows("a", "b", "c", "d")
        store = MagicMock()
        store.s3_read_parquet.return_value = (remote, "ok")
        n = self._notifier(tmp_path, store)

        feed = n.get_feed(limit=2)

        assert len(feed) == 2
        assert feed["message"].tolist() == ["d", "c"]

    def test_unreadable_s3_falls_back_to_local(self, tmp_path: Path):
        month = datetime.now(timezone.utc).strftime("%Y-%m")
        self._feed_rows("local row").to_parquet(tmp_path / f"{month}.parquet", index=False)
        store = MagicMock()
        store.s3_read_parquet.return_value = (pd.DataFrame(), "error")
        n = self._notifier(tmp_path, store)

        assert n.get_feed()["message"].tolist() == ["local row"]

    def test_nothing_anywhere_is_an_empty_frame(self, tmp_path: Path):
        store = MagicMock()
        store.s3_read_parquet.return_value = (pd.DataFrame(), "missing")
        assert self._notifier(tmp_path, store).get_feed().empty


# ── Stop / take-profit state files ────────────────────────────────


class TestStopStateSync:
    """trailing_stops.json and take_profits.json were never uploaded at all."""

    def _executor(self, tmp_path: Path, store):
        from src.execution.order_executor import OrderExecutor
        ex = OrderExecutor.__new__(OrderExecutor)
        ex.config = SimpleNamespace(
            data=SimpleNamespace(storage_path=str(tmp_path)),
            trading=SimpleNamespace(mode="paper"),
        )
        ex.store = store
        ex._trailing_stops = {}
        ex._take_profits = {}
        return ex

    def test_saving_trailing_stops_uploads_them(self, tmp_path: Path):
        store = MagicMock()
        ex = self._executor(tmp_path, store)
        ex._trailing_stops = {"NVDA": {"stop_price": 1.0, "high_water": 2.0, "atr": 0.5}}

        ex._save_trailing_stops()

        uploaded = Path(store._s3_upload.call_args[0][0])
        assert uploaded.name == "trailing_stops.json"
        assert json.loads(uploaded.read_text())["NVDA"]["high_water"] == 2.0

    def test_saving_take_profits_uploads_them(self, tmp_path: Path):
        store = MagicMock()
        ex = self._executor(tmp_path, store)
        ex._take_profits = {"NVDA": 3.0}

        ex._save_take_profits()

        assert Path(store._s3_upload.call_args[0][0]).name == "take_profits.json"

    def test_loading_pulls_from_s3_first(self, tmp_path: Path):
        store = MagicMock()
        ex = self._executor(tmp_path, store)

        ex._load_trailing_stops()
        ex._load_take_profits()

        pulled = {Path(c[0][0]).name for c in store._s3_download.call_args_list}
        assert pulled == {"trailing_stops.json", "take_profits.json"}

    def test_a_failing_upload_does_not_break_the_save(self, tmp_path: Path):
        store = MagicMock()
        store._s3_upload.side_effect = Exception("no credentials")
        ex = self._executor(tmp_path, store)
        ex._take_profits = {"NVDA": 3.0}

        ex._save_take_profits()  # must not raise

        assert (tmp_path / "audit" / "take_profits.json").exists()


# ── Watchlist merge ───────────────────────────────────────────────


class TestWatchlistMerge:
    """Approve / Ignore / Remove must not overwrite the bot's newer discoveries."""

    def _manager(self, tmp_path: Path, remote: pd.DataFrame, status: str = "ok"):
        from src.discovery.universe_manager import UniverseManager
        m = UniverseManager.__new__(UniverseManager)
        m.config = MagicMock()
        m.base = tmp_path
        m.watchlist_path = tmp_path / "discovery" / "watchlist.parquet"
        m.watchlist_path.parent.mkdir(parents=True, exist_ok=True)
        m._sync = True
        m._auto_approve = False
        m._auto_approve_min_score = 0.0
        m._shadow_log_enabled = False
        m._shadow_sources = set()
        store = MagicMock()
        store.s3_read_parquet.return_value = (remote, status)
        m._store = lambda: store
        m._fake_store = store
        return m

    def _rows(self, *specs):
        from src.discovery.universe_manager import _SCHEMA_COLS
        rows = []
        for ticker, status in specs:
            row = {col: None for col in _SCHEMA_COLS}
            row["ticker"] = ticker
            row["status"] = status
            rows.append(row)
        return pd.DataFrame(rows)[list(_SCHEMA_COLS)]

    def test_bot_discovery_survives_an_approval(self, tmp_path: Path):
        """The bug: the dashboard's stale frame replaced the whole object."""
        remote = self._rows(("OLD", "CANDIDATE"), ("NEWFIND", "CANDIDATE"))
        stale = self._rows(("OLD", "APPROVED"))          # dashboard's view + its edit
        m = self._manager(tmp_path, remote)

        m._save(stale, changed={"OLD"})

        saved = pd.read_parquet(m.watchlist_path)
        assert set(saved["ticker"]) == {"OLD", "NEWFIND"}
        assert saved.loc[saved["ticker"] == "OLD", "status"].iloc[0] == "APPROVED"
        m._fake_store._s3_upload.assert_called_once()

    def test_the_changed_row_wins_over_s3(self, tmp_path: Path):
        remote = self._rows(("ZS", "CANDIDATE"))
        mine = self._rows(("ZS", "IGNORED"))
        m = self._manager(tmp_path, remote)

        m._save(mine, changed={"ZS"})

        saved = pd.read_parquet(m.watchlist_path)
        assert saved.loc[saved["ticker"] == "ZS", "status"].iloc[0] == "IGNORED"
        assert len(saved) == 1

    def test_rows_new_on_this_side_are_kept(self, tmp_path: Path):
        remote = self._rows(("OLD", "CANDIDATE"))
        mine = self._rows(("OLD", "CANDIDATE"), ("FRESH", "CANDIDATE"))
        m = self._manager(tmp_path, remote)

        m._save(mine, changed={"FRESH"})

        assert set(pd.read_parquet(m.watchlist_path)["ticker"]) == {"OLD", "FRESH"}

    def test_unreadable_s3_is_not_overwritten(self, tmp_path: Path):
        m = self._manager(tmp_path, pd.DataFrame(), status="error")
        mine = self._rows(("ZS", "APPROVED"))

        m._save(mine, changed={"ZS"})

        m._fake_store._s3_upload.assert_not_called()      # nothing replaced
        assert pd.read_parquet(m.watchlist_path)["ticker"].tolist() == ["ZS"]

    def test_first_write_with_nothing_in_s3_uploads(self, tmp_path: Path):
        m = self._manager(tmp_path, pd.DataFrame(), status="missing")
        m._save(self._rows(("ZS", "CANDIDATE")), changed={"ZS"})
        m._fake_store._s3_upload.assert_called_once()

    def test_no_changed_set_writes_the_frame_as_is(self, tmp_path: Path):
        """Callers that pass no changed set do not pay for an S3 read."""
        m = self._manager(tmp_path, self._rows(("OLD", "CANDIDATE")))
        m._save(self._rows(("ZS", "CANDIDATE")))
        m._fake_store.s3_read_parquet.assert_not_called()


# ── Shadow-run picks ──────────────────────────────────────────────


class TestShadowLogReadsS3:
    """The bot records the picks; the dashboard scores them from elsewhere."""

    def _log(self, tmp_path: Path, sync: bool = True):
        from src.discovery.shadow_log import ShadowLog
        log = ShadowLog.__new__(ShadowLog)
        log.config = MagicMock()
        log.base = tmp_path
        log.dir = tmp_path / "discovery" / "shadow"
        log._sync = sync
        return log

    def test_load_all_pulls_the_months_first(self, tmp_path: Path):
        log = self._log(tmp_path)
        with patch("src.ingestion.storage.ParquetStore") as store_cls:
            log.load_all()
        store_cls.return_value._s3_sync_dir.assert_called_once_with("discovery/shadow")

    def test_sync_disabled_makes_no_call(self, tmp_path: Path):
        log = self._log(tmp_path, sync=False)
        with patch("src.ingestion.storage.ParquetStore") as store_cls:
            log.load_all()
        store_cls.assert_not_called()

    def test_a_failing_pull_still_returns_a_frame(self, tmp_path: Path):
        log = self._log(tmp_path)
        with patch("src.ingestion.storage.ParquetStore", side_effect=Exception("no net")):
            assert log.load_all().empty
