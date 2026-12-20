"""
dashboard/views/today.py — The home screen: what matters right now, on one page.

Positions and how far each is from its stop and its take-profit, how many
discovered names are waiting for approval, the latest alerts, whether the bot is
writing data, and where the shadow run has got to. All of it reads the S3-backed
helpers in dashboard.data_access, so a hosted container shows what the bot
actually wrote rather than the first snapshot it ever fetched.

Every section is wrapped: a missing file, an empty frame or an unreachable API
renders an empty state, never a stack trace. The page takes no actions at all,
so the read-only gate has nothing to hide here.

The shaping is done by the module-level helpers, which know nothing about
Streamlit and are what the tests drive.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

_ROOT = Path(__file__).parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from dashboard.data_access import (
    freshness,
    last_bot_write,
    load_stop_state,
    market_open,
)

# A position this close to its stop (in percent of current price) is called out.
NEAR_STOP_PCT = 2.0

# How many alerts and waiting names to show before pointing at the full page.
ALERT_LIMIT = 8
CANDIDATE_LIMIT = 5


# ── Shaping ───────────────────────────────────────────────────────


def _pct_gap(frm: float, to: float, base: float) -> Optional[float]:
    """Signed gap between two prices as a percentage of base."""
    try:
        base = float(base)
        if base <= 0:
            return None
        return (float(to) - float(frm)) / base * 100.0
    except (TypeError, ValueError):
        return None


def position_rows(
    positions: pd.DataFrame,
    trailing: Optional[dict] = None,
    take_profits: Optional[dict] = None,
) -> list[dict]:
    """
    One row per open position, with the distance to its stop and target.

    Args:
        positions:    DataFrame as AlpacaClient.get_positions() returns it.
        trailing:     Trailing-stop state, keyed by ticker.
        take_profits: Take-profit targets, keyed by ticker.

    Returns:
        List of dicts: ticker, qty, price, pnl_pct, stop, to_stop_pct, target,
        to_target_pct, near_stop, unprotected. Values that cannot be computed
        are None, never 0 — "no stop recorded" and "stop at zero" are different
        things.
    """
    if positions is None or not isinstance(positions, pd.DataFrame) or positions.empty:
        return []

    trailing = trailing or {}
    take_profits = take_profits or {}
    rows: list[dict] = []

    for _, position in positions.iterrows():
        ticker = str(position.get("ticker", "") or "")
        if not ticker:
            continue

        price = position.get("current_price")
        try:
            price = float(price)
        except (TypeError, ValueError):
            price = None

        state = trailing.get(ticker) or {}
        stop = state.get("stop_price") if isinstance(state, dict) else None
        target = take_profits.get(ticker)

        pnl_pct = position.get("unrealized_plpc")
        try:
            pnl_pct = float(pnl_pct) * 100.0
        except (TypeError, ValueError):
            pnl_pct = None

        to_stop = _pct_gap(stop, price, price) if (stop and price) else None
        to_target = _pct_gap(price, target, price) if (target and price) else None

        rows.append({
            "ticker":        ticker,
            "qty":           position.get("qty"),
            "price":         price,
            "pnl_pct":       pnl_pct,
            "stop":          float(stop) if stop else None,
            "to_stop_pct":   to_stop,
            "target":        float(target) if target else None,
            "to_target_pct": to_target,
            "near_stop":     to_stop is not None and to_stop <= NEAR_STOP_PCT,
            "unprotected":   stop is None,
        })

    rows.sort(key=lambda r: (
        r["to_stop_pct"] if r["to_stop_pct"] is not None else float("inf")
    ))
    return rows


def approval_summary(watchlist: Optional[pd.DataFrame]) -> dict:
    """
    How many discovered names are waiting for a human, and the strongest few.

    Args:
        watchlist: Watchlist rows already filtered to CANDIDATE status.

    Returns:
        Dict with count and top: a list of (ticker, score) pairs, best first.
    """
    if watchlist is None or not isinstance(watchlist, pd.DataFrame) or watchlist.empty:
        return {"count": 0, "top": []}

    df = watchlist.copy()
    if "discovery_score" in df.columns:
        df["discovery_score"] = pd.to_numeric(df["discovery_score"], errors="coerce")
        df = df.sort_values("discovery_score", ascending=False, na_position="last")

    top = []
    for _, row in df.head(CANDIDATE_LIMIT).iterrows():
        score = row.get("discovery_score")
        score = None if pd.isna(score) else float(score)
        top.append((str(row.get("ticker", "")), score))

    return {"count": int(len(df)), "top": top}


def shadow_headline(picks: Optional[pd.DataFrame]) -> Optional[str]:
    """
    One line on the shadow run, or None when it has recorded nothing.

    Deliberately cheap: it counts recorded picks and never scores them, because
    scoring fetches price history and this is the page that must load fast.

    Args:
        picks: Rows as ShadowLog.load_all() returns them.

    Returns:
        A sentence for the page, or None.
    """
    if picks is None or not isinstance(picks, pd.DataFrame) or picks.empty:
        return None

    total = len(picks)
    held = 0
    if "held_back" in picks.columns:
        held = int(picks["held_back"].fillna(False).astype(bool).sum())

    sources = []
    if "primary_source" in picks.columns:
        sources = sorted({str(s) for s in picks["primary_source"].dropna().unique()})

    parts = [f"{total} pick{'s' if total != 1 else ''} recorded"]
    if sources:
        parts.append(f"from {', '.join(sources)}")
    if held:
        parts.append(f"{held} held back")
    if "pick_date" in picks.columns and picks["pick_date"].notna().any():
        parts.append(f"latest {str(picks['pick_date'].max())[:10]}")
    return " · ".join(parts)


def alert_rows(feed: Optional[pd.DataFrame], limit: int = ALERT_LIMIT) -> list[dict]:
    """The most recent activity-feed entries, newest first."""
    if feed is None or not isinstance(feed, pd.DataFrame) or feed.empty:
        return []
    rows = []
    for _, row in feed.head(limit).iterrows():
        timestamp = row.get("timestamp")
        try:
            when = pd.to_datetime(timestamp, utc=True).strftime("%b %d %H:%M")
        except Exception:
            when = ""
        rows.append({
            "when":    when,
            "icon":    str(row.get("icon", "") or "📌"),
            "message": str(row.get("message", "") or ""),
            "level":   str(row.get("level", "info") or "info"),
        })
    return rows


# ── Loading ───────────────────────────────────────────────────────
#
# Each loader returns an empty value rather than raising: the home page has to
# render even when a data source is unreachable.


@st.cache_data(ttl=60, show_spinner=False)
def _load_positions() -> pd.DataFrame:
    try:
        from src.ingestion.alpaca_client import AlpacaClient
        return AlpacaClient().get_positions()
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=60, show_spinner=False)
def _load_candidates() -> pd.DataFrame:
    try:
        from src.discovery.universe_manager import UniverseManager, STATUS_CANDIDATE
        return UniverseManager().get_watchlist(status_filter=STATUS_CANDIDATE)
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=60, show_spinner=False)
def _load_feed() -> pd.DataFrame:
    try:
        from src.notifications import Notifier
        return Notifier().get_feed(limit=ALERT_LIMIT)
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=300, show_spinner=False)
def _load_shadow_picks() -> pd.DataFrame:
    try:
        from src.config import get_config
        from src.discovery.shadow_log import ShadowLog
        return ShadowLog(base_path=get_config().data.storage_path).load_all()
    except Exception:
        return pd.DataFrame()


def _load_stops() -> tuple[dict, dict]:
    try:
        return load_stop_state()
    except Exception:
        return ({}, {})


# ── Render ────────────────────────────────────────────────────────


def _fmt_pct(value: Optional[float]) -> str:
    return "—" if value is None else f"{value:+.1f}%"


def _fmt_price(value: Optional[float]) -> str:
    return "—" if value is None else f"${value:,.2f}"


def _go(page: str, section: str) -> None:
    """
    Move the reader to another page and section.

    Navigation only: it changes which view is on screen and nothing else, so the
    read-only gate does not apply.
    """
    from dashboard.page_map import section_key

    st.session_state["page"] = page
    st.session_state[section_key(page)] = section
    st.rerun()


def bot_data_label(state: dict) -> str:
    """Short value for the "Bot data" metric, from a freshness() result."""
    text = str(state.get("text", "") or "")
    for prefix in ("⚠️ ", "Bot data: "):
        if text.startswith(prefix):
            text = text[len(prefix):]
    return text or "unknown"


def render_today_page() -> None:
    """Render the Today home screen. Takes no actions."""
    st.header("Today")

    # ── Is the bot alive and writing? ─────────────────────────────
    try:
        from src.config import get_config
        mode = get_config().trading.mode.upper()
    except Exception:
        mode = "UNKNOWN"

    open_now = market_open()
    state = freshness(last_bot_write(), open_now)
    c1, c2, c3 = st.columns(3)
    c1.metric("Mode", mode)
    c2.metric("Market", "Open" if open_now else "Closed")
    c3.metric("Bot data", bot_data_label(state), help=state["help"])
    if state["level"] == "stale":
        st.error(state["help"])
    elif state["level"] == "unknown":
        st.caption(state["help"])

    st.divider()

    # ── Positions ─────────────────────────────────────────────────
    st.subheader("Open Positions")
    trailing, take_profits = _load_stops()
    rows = position_rows(_load_positions(), trailing, take_profits)

    if not rows:
        st.info("No open positions. New trades appear here as the bot places them.")
    else:
        unprotected = [r["ticker"] for r in rows if r["unprotected"]]
        near = [r["ticker"] for r in rows if r["near_stop"]]
        if unprotected:
            st.warning(
                f"No trailing stop recorded for {', '.join(unprotected)} — the "
                "scheduler arms stops when it runs."
            )
        if near:
            st.warning(f"Close to the stop: {', '.join(near)}")

        table = pd.DataFrame([{
            "Ticker":     r["ticker"],
            "Qty":        r["qty"],
            "Price":      _fmt_price(r["price"]),
            "P&L":        _fmt_pct(r["pnl_pct"]),
            "Stop":       _fmt_price(r["stop"]),
            "To stop":    _fmt_pct(r["to_stop_pct"]),
            "Target":     _fmt_price(r["target"]),
            "To target":  _fmt_pct(r["to_target_pct"]),
        } for r in rows])
        st.dataframe(table, use_container_width=True, hide_index=True)
        st.caption(
            "“To stop” is how far price can fall before the trailing stop "
            "triggers; “To target” how far it must rise to hit the take-profit. "
            "Nearest stop first."
        )

    st.divider()

    # ── Waiting for approval ──────────────────────────────────────
    left, right = st.columns([1, 2])
    waiting = approval_summary(_load_candidates())
    with left:
        st.subheader("Waiting for you")
        st.metric("Names awaiting approval", waiting["count"])
        # Navigation only: this moves the sidebar selection, it places no order
        # and changes no stored state, so the read-only gate does not apply.
        if st.button("Open the approval queue →", key="today_open_discovery"):
            _go("Discovery", "Candidates")
    with right:
        if waiting["top"]:
            st.write("**Strongest candidates**")
            for ticker, score in waiting["top"]:
                st.write(f"- **{ticker}** — score {score:.1f}" if score is not None
                         else f"- **{ticker}**")
        else:
            st.caption("Nothing is waiting — discovered names that clear the "
                       "auto-approve cutoff go straight through.")

    st.divider()

    # ── Recent alerts ─────────────────────────────────────────────
    st.subheader("Recent Alerts")
    alerts = alert_rows(_load_feed())
    if not alerts:
        st.caption("No alerts recorded yet.")
    else:
        for alert in alerts:
            line = f"**{alert['when']}** — {alert['icon']} {alert['message']}"
            if alert["level"] in ("critical", "warning"):
                st.warning(line)
            else:
                st.write(line)
        st.caption("The full history is in Today › Activity.")

    # ── Shadow run ────────────────────────────────────────────────
    headline = shadow_headline(_load_shadow_picks())
    if headline:
        st.divider()
        st.subheader("Shadow Run")
        st.caption(f"{headline}. Scored by source in Discovery › Candidates.")
