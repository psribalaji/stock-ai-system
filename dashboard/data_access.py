"""
dashboard/data_access.py — Fresh data for a dashboard that runs off-box.

The dashboard runs on Streamlit Cloud; the bot runs on the server. They share
the S3 objects, and the container keeps its own local copies. ParquetStore used
to download only what was missing locally, so once a container had fetched
today's signals file, this month's audit file or the watchlist, it never looked
again: the page kept showing the first snapshot it ever saw for the life of the
container.

enable_fresh_reads() turns on refresh-on-read for every ParquetStore built in
this process — a HEAD per object at most once a minute, and a download only when
the remote copy is genuinely newer. It is a process-wide reader mode, set here
and nowhere else, so the bot's own reads are untouched.

Everything here reads. Nothing in this module writes or uploads.
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

_ROOT = Path(__file__).parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# How stale the bot's newest write may be, during market hours, before the
# sidebar says something is wrong. The signal pipeline runs every 30 minutes,
# so two hours is four missed runs — long past a blip.
STALE_AFTER = timedelta(hours=2)

# The variable that puts ParquetStore into reader mode. Spelled out here rather
# than imported from src: this runs at app import, and Streamlit Cloud has been
# seen holding an older src.ingestion.storage in memory after a release, so
# importing a symbol from it took the whole dashboard down with an ImportError.
# A plain string cannot fail. storage_module_mismatch() below checks the two
# spellings still agree and says so in the UI instead of crashing.
REFRESH_ENV_VAR = "STOCKAI_S3_REFRESH_READS"


def enable_fresh_reads() -> None:
    """Put this process into reader mode. Call once, at dashboard startup."""
    os.environ.setdefault(REFRESH_ENV_VAR, "1")


def storage_module_mismatch() -> Optional[str]:
    """
    Check that the loaded src.ingestion.storage agrees with this module.

    Catches a half-updated process — new dashboard code against an older src
    held in memory — which otherwise shows up as an ImportError or, worse, as a
    page that silently never refreshes.

    Returns:
        A short message to show the user, or None when the two agree.
    """
    try:
        import importlib
        # import_module reads sys.modules, so this sees the module the process
        # actually has loaded — which is the thing being checked.
        storage = importlib.import_module("src.ingestion.storage")
    except Exception as exc:  # ImportError and anything else at import time
        return f"Could not load the storage module ({exc}). Reboot the app."

    name = getattr(storage, "REFRESH_ENV_VAR", None) or getattr(
        storage, "_REFRESH_ENV_VAR", None
    )
    if name is None:
        return (
            "The loaded storage module is older than this dashboard "
            "(no refresh setting). Data may not refresh until the app is "
            "rebooted."
        )
    if name != REFRESH_ENV_VAR:
        return (
            "The dashboard and the storage module disagree about the refresh "
            "setting. Reboot the app to pick up the current code."
        )
    return None


def broker_module_mismatch() -> Optional[str]:
    """
    Check that the loaded AlpacaClient has the reads this dashboard makes.

    Same failure as storage_module_mismatch(), on the other side of the house: a
    container running new dashboard files against an older src.ingestion in
    memory still answers get_account() and get_positions(), because those are
    old — so the page shows a live account value while every newer read raises
    AttributeError and comes back empty. Caught here, that reads as "reboot the
    app"; uncaught, it reads as "the broker has no record of your deposits",
    which is a different thing entirely and sends the reader hunting at Alpaca.

    Returns:
        A short message to show the user, or None when the two agree.
    """
    try:
        import importlib
        module = importlib.import_module("src.ingestion.alpaca_client")
        client = getattr(module, "AlpacaClient")
    except Exception as exc:  # ImportError and anything else at import time
        return f"Could not load the market-data module ({exc}). Reboot the app."

    missing = [
        name for name in ("get_portfolio_history", "get_funding_history")
        if not hasattr(client, name)
    ]
    if missing:
        return (
            "The loaded market-data module is older than this dashboard "
            f"(no {', '.join(missing)}). Reboot the app to pick up the "
            "current code."
        )
    return None


def get_store():
    """A ParquetStore that re-checks S3 before each read."""
    from src.config import get_config
    from src.ingestion.storage import ParquetStore
    return ParquetStore(get_config().data.storage_path, refresh_reads=True)


def drop_cached_checks() -> None:
    """
    Forget every recorded S3 freshness check.

    Wired to the sidebar Refresh button, so a refresh really goes back to S3
    instead of waiting out the 60-second window. A Refresh must never be able to
    break the page, so an import failure here is swallowed.
    """
    try:
        from src.ingestion.storage import invalidate_refresh_cache
        invalidate_refresh_cache()
    except Exception as exc:
        print(f"[dashboard] Could not clear the S3 check cache: {exc}")


# ── Trailing stops and take-profits ───────────────────────────────
#
# These live in data/audit as JSON, not Parquet, and the dashboard used to read
# them straight off local disk — where, on another machine, they do not exist.
# Every position therefore read "Not tracked". Read them from S3 instead, once
# per page load rather than once per position.


def load_stop_state() -> tuple[dict, dict]:
    """
    Load the bot's trailing stops and take-profit targets.

    Returns:
        (trailing_stops, take_profits). Empty dicts when the files cannot be
        read — the caller shows "Not tracked", as before.
    """
    store = get_store()
    base = Path(store.base)
    trailing = _load_json(store, base / "audit" / "trailing_stops.json")
    take_profits = _load_json(store, base / "audit" / "take_profits.json")
    return (
        trailing if isinstance(trailing, dict) else {},
        take_profits if isinstance(take_profits, dict) else {},
    )


def _load_json(store, path: Path):
    """Pull a JSON state file from S3 if it is newer, then read it."""
    try:
        store._s3_download(path, refresh=True)
    except Exception:
        pass
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


# ── Market hours ──────────────────────────────────────────────────


def market_open(now: Optional[datetime] = None) -> bool:
    """
    Whether the US stock market is open right now (ET, weekdays 09:30–16:00).

    Holidays are not modelled — this drives a badge and the staleness warning,
    not a trading decision. app.py keeps its own copy of this check for the
    sidebar badge; pages read it from here.

    Args:
        now: Override for the current time (tests). Naive values are read as ET.

    Returns:
        True while the market is open, False otherwise and on any failure.
    """
    try:
        from zoneinfo import ZoneInfo
        et = ZoneInfo("America/New_York")
        moment = now.astimezone(et) if now is not None and now.tzinfo else (
            now or datetime.now(et)
        )
        if moment.weekday() >= 5:
            return False
        open_ = moment.replace(hour=9, minute=30, second=0, microsecond=0)
        close_ = moment.replace(hour=16, minute=0, second=0, microsecond=0)
        return open_ <= moment <= close_
    except Exception:
        return False


# ── When did the bot last write anything? ─────────────────────────


def last_bot_write() -> Optional[datetime]:
    """
    Newest LastModified across the signals and audit prefixes in S3.

    Returns:
        UTC timestamp of the bot's most recent write, or None when S3 is off or
        unreachable.
    """
    try:
        return get_store().s3_latest_modified(["signals", "audit"])
    except Exception:
        return None


def freshness(
    last_write: Optional[datetime],
    market_open: bool,
    now: Optional[datetime] = None,
) -> dict:
    """
    Describe how fresh the bot's data is, for the sidebar.

    Stale is only alarming while the market is open: overnight and at weekends
    the bot is meant to be quiet, so an old timestamp then is normal.

    Args:
        last_write:  Result of last_bot_write(), or None.
        market_open: Whether the US market is open right now.
        now:         Override for the current time (tests).

    Returns:
        Dict with:
          level — "unknown", "ok" or "stale"
          age   — timedelta since the last write, or None
          text  — short label for the sidebar
          help  — one line of explanation
    """
    moment = now or datetime.now(timezone.utc)

    if last_write is None:
        return {
            "level": "unknown",
            "age": None,
            "text": "Bot data: unknown",
            "help": "Could not reach S3 to check when the bot last wrote data.",
        }

    if last_write.tzinfo is None:
        last_write = last_write.replace(tzinfo=timezone.utc)
    age = moment - last_write
    label = f"Bot data: {_humanise(age)} old"

    if market_open and age > STALE_AFTER:
        return {
            "level": "stale",
            "age": age,
            "text": f"⚠️ {label}",
            "help": (
                "The market is open but the bot has written nothing for over "
                f"{int(STALE_AFTER.total_seconds() // 3600)} hours. Check that "
                "the service is running on the server."
            ),
        }

    return {
        "level": "ok",
        "age": age,
        "text": label,
        "help": "Newest signals or audit write in S3.",
    }


def _humanise(age: timedelta) -> str:
    """'4 min', '3 h', '2 d' — short enough for a sidebar caption."""
    seconds = max(int(age.total_seconds()), 0)
    if seconds < 90:
        return f"{seconds} s"
    minutes = seconds // 60
    if minutes < 90:
        return f"{minutes} min"
    hours = minutes // 60
    if hours < 48:
        return f"{hours} h"
    return f"{hours // 24} d"
