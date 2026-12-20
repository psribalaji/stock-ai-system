"""
src/notifications/notifier.py — Notification service with activity log + Telegram.

Usage:
    notifier = Notifier()
    notifier.notify("NVDA BUY placed @ $139.50", level="trade", ticker="NVDA")
    notifier.notify("MRVL discovered (3.2x spike)", level="discovery")
    notifier.notify("Kill switch activated!", level="critical")

Activity log is stored in Parquet for the dashboard feed.
Telegram messages are sent via bot API (optional, needs config).
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import pandas as pd
from loguru import logger

from src.config import get_config


# Env var that switches outbound notifications off for a whole process.
# Set STOCKAI_NOTIFY=0 on a development machine so local runs can never put a
# fake alert in the same channel as the live bot's real ones.
_OFF_VALUES = {"0", "off", "false", "no"}


def _running_under_pytest() -> bool:
    """True when the current process is a test run."""
    return "PYTEST_CURRENT_TEST" in os.environ or "pytest" in sys.modules


def suppression_reason() -> Optional[str]:
    """
    Return why outbound notifications are suppressed, or None when they are live.

    Tests are suppressed unconditionally: a test must never be able to send a
    fake kill-switch alert to the same place the real one arrives. A dev machine
    opts out with STOCKAI_NOTIFY=0.

    Returns:
        Short reason string, or None if notifications may go out.
    """
    if _running_under_pytest():
        return "test run"
    value = os.environ.get("STOCKAI_NOTIFY", "").strip().lower()
    if value in _OFF_VALUES:
        return "STOCKAI_NOTIFY is off"
    return None


# Notification levels with emoji
_ICONS = {
    "trade":     "🟢",
    "sell":      "🔴",
    "stop":      "🛑",
    "tp":        "🎯",
    "discovery": "🔔",
    "approval":  "⏳",
    "warning":   "⚠️",
    "critical":  "☠️",
    "info":      "📊",
}


class Notifier:
    """
    Sends notifications to activity log (Parquet) and optionally Telegram.
    """

    def __init__(self) -> None:
        self.config = get_config()
        self._log_path = Path(self.config.data.storage_path) / "notifications"
        self._log_path.mkdir(parents=True, exist_ok=True)
        self._telegram_enabled = bool(
            getattr(self.config, "notifications", None)
            and getattr(self.config.notifications, "telegram_enabled", False)
        )

    def notify(
        self,
        message: str,
        level: str = "info",
        ticker: str = "",
        data: Optional[dict] = None,
    ) -> None:
        """
        Send a notification to all enabled channels.

        Args:
            message: Human-readable notification text
            level:   One of: trade, sell, stop, tp, discovery, approval, warning, critical, info
            ticker:  Optional ticker symbol
            data:    Optional extra data dict
        """
        icon = _ICONS.get(level, "📌")
        timestamp = datetime.now(timezone.utc)

        # Suppressed: log locally and stop. Nothing is sent to Telegram and
        # nothing is written to the shared activity feed, so a test or a local
        # run cannot be mistaken for the live bot.
        reason = suppression_reason()
        if reason is not None:
            logger.info(f"[Notifier] (not sent — {reason}) {icon} {message}")
            return

        # Always log to activity feed
        self._log_to_parquet(timestamp, level, icon, message, ticker, data)

        # Telegram (if enabled)
        if self._telegram_enabled:
            self._send_telegram(f"{icon} {message}")

        logger.info(f"[Notifier] {icon} {message}")

    def get_feed(self, limit: int = 50) -> pd.DataFrame:
        """
        Load recent activity feed entries, newest first.

        Reads the S3 copy as well as the local files. The dashboard runs on a
        different machine from the bot, so its local copy of the current month
        holds only what that machine wrote — which, with notifications
        suppressed off-server, is nothing. The merge is the same read-merge-
        dedupe used when writing a row.

        Args:
            limit: Maximum number of entries to return.

        Returns:
            DataFrame of feed rows, or an empty one when there are none.
        """
        files = sorted(self._log_path.glob("*.parquet"))
        months = [f.stem for f in files[-2:]]
        for month in self._recent_months():
            if month not in months:
                months.append(month)

        store = self._store()
        frames: list[pd.DataFrame] = []
        for month in months:
            path = self._log_path / f"{month}.parquet"
            if store is not None:
                try:
                    remote, status = store.s3_read_parquet(path)
                    if status == "ok" and not remote.empty:
                        frames.append(remote)
                except Exception as e:
                    logger.debug(f"[Notifier] Feed read from S3 failed for {month}: {e}")
            local = self._read_local(path)
            if not local.empty:
                frames.append(local)

        if not frames:
            return pd.DataFrame()

        df = self._merge_rows(frames)
        if df.empty:
            return df
        df = df.sort_values("timestamp", ascending=False)
        return df.head(limit).reset_index(drop=True)

    @staticmethod
    def _recent_months() -> list[str]:
        """This month and last month, as YYYY-MM."""
        today = datetime.now(timezone.utc)
        previous = (today.replace(day=1) - timedelta(days=1))
        return [today.strftime("%Y-%m"), previous.strftime("%Y-%m")]

    # ── Activity log ──────────────────────────────────────────────

    def _store(self):
        """
        Return a ParquetStore for the S3 sync, or None if it cannot be built.

        Split out so tests can replace it without importing boto3 or reaching
        the network.
        """
        try:
            from src.ingestion.storage import ParquetStore
            return ParquetStore(self.config.data.storage_path)
        except Exception as e:  # pragma: no cover — config/import failure only
            logger.warning(f"[Notifier] No store for feed sync: {e}")
            return None

    def _log_to_parquet(
        self, timestamp, level, icon, message, ticker, data
    ) -> None:
        # Second line of defence. notify() already returns before this, but a
        # direct caller on a dev machine must not be able to write into the feed
        # the live bot shares — the same rule as _send_telegram.
        reason = suppression_reason()
        if reason is not None:
            logger.debug(f"[Notifier] Feed row not written — {reason}")
            return

        month = timestamp.strftime("%Y-%m")
        path = self._log_path / f"{month}.parquet"

        row = pd.DataFrame([{
            "timestamp": timestamp,
            "level": level,
            "icon": icon,
            "message": message,
            "ticker": ticker,
            "data": json.dumps(data) if data else "",
        }])

        store = self._store()

        # Read the shared S3 copy BEFORE writing. Several machines write this
        # one object (server, dashboard), and each used to append only to its
        # own local file and then upload over the top — so whichever wrote last
        # replaced every row the others had added.
        remote, status = (pd.DataFrame(), "disabled")
        if store is not None:
            try:
                remote, status = store.s3_read_parquet(path)
            except Exception as e:  # pragma: no cover — defensive
                logger.warning(f"[Notifier] Feed read from S3 failed: {e}")
                remote, status = pd.DataFrame(), "error"

        frames = [df for df in (remote, self._read_local(path)) if not df.empty]
        frames.append(row)
        merged = self._merge_rows(frames)

        merged.to_parquet(path, engine="pyarrow", compression="snappy", index=False)

        if store is None:
            return

        if status == "error":
            # The object exists but could not be read. Uploading now would drop
            # whatever rows are in it. Keep the row locally; the next write that
            # can read S3 merges and uploads it.
            logger.warning(
                "[Notifier] Skipping feed upload — S3 copy unreadable, "
                "not overwriting it. Row kept locally."
            )
            return

        try:
            store._s3_upload(path)
        except Exception as e:  # pragma: no cover — _s3_upload swallows its own
            logger.warning(f"[Notifier] Feed upload failed: {e}")

    @staticmethod
    def _read_local(path: Path) -> pd.DataFrame:
        """Read the local feed file, or an empty frame if it is missing/corrupt."""
        if not path.exists():
            return pd.DataFrame()
        try:
            return pd.read_parquet(path)
        except Exception as e:
            logger.warning(f"[Notifier] Local feed unreadable ({e}) — starting fresh")
            return pd.DataFrame()

    @staticmethod
    def _merge_rows(frames: list[pd.DataFrame]) -> pd.DataFrame:
        """
        Combine feed frames, drop duplicates and sort oldest-first.

        A row is identified by timestamp + level + message + ticker. Two
        notifications matching on all four in the same microsecond are the same
        event arriving twice, so keeping one loses nothing.
        """
        combined = pd.concat(frames, ignore_index=True, sort=False)
        if combined.empty:
            return combined

        if "timestamp" in combined.columns:
            combined["timestamp"] = pd.to_datetime(combined["timestamp"], utc=True)

        key = [c for c in ("timestamp", "level", "message", "ticker") if c in combined.columns]
        if key:
            combined = combined.drop_duplicates(subset=key, keep="first")
        if "timestamp" in combined.columns:
            combined = combined.sort_values("timestamp")
        return combined.reset_index(drop=True)

    # ── Telegram ──────────────────────────────────────────────────

    def _send_telegram(self, text: str) -> None:
        # Second line of defence: notify() already stops here, but a direct
        # caller must not be able to reach Telegram from a test or dev run.
        reason = suppression_reason()
        if reason is not None:
            logger.debug(f"[Telegram] Not sent — {reason}")
            return

        try:
            import httpx
            token = os.environ.get("TELEGRAM_BOT_TOKEN", "")
            chat_id = os.environ.get("TELEGRAM_CHAT_ID", "")
            if not token or not chat_id:
                logger.debug("[Telegram] Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID in env")
                return
            url = f"https://api.telegram.org/bot{token}/sendMessage"
            resp = httpx.post(url, json={
                "chat_id": chat_id,
                "text": text,
                "parse_mode": "HTML",
            }, timeout=10)
            if resp.status_code != 200:
                logger.warning(f"[Telegram] Send failed: {resp.text}")
        except Exception as e:
            logger.warning(f"[Telegram] Send failed: {e}")


# ── Convenience functions ─────────────────────────────────────────

_notifier: Optional[Notifier] = None


def get_notifier() -> Notifier:
    global _notifier
    if _notifier is None:
        _notifier = Notifier()
    return _notifier


def notify(message: str, level: str = "info", ticker: str = "", data: Optional[dict] = None) -> None:
    """Shortcut: notify("message", level="trade", ticker="NVDA")"""
    get_notifier().notify(message, level, ticker, data)
