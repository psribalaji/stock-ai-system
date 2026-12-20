"""
dashboard/views/today.py — The home screen: what matters right now, on one page.

What the money is doing — paid in, worth now, profit or loss in money and in
percent, cash left — then positions and how far each is from its stop and its
take-profit, how many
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

# What the all-time return is compared against. A benchmark is only shown when
# both its starting and current price can be read.
BENCHMARK = "SPY"

# Where the chosen window lives between reruns.
_PERIOD_KEY = "today_period"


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


def _number(value) -> Optional[float]:
    """Read a number, or None when it cannot be read."""
    try:
        if value is None:
            return None
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if out == out else None  # NaN fails this test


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
        List of dicts: ticker, qty, entry, price, value, pnl, pnl_pct, stop,
        to_stop_pct, target, to_target_pct, near_stop, unprotected. Values that
        cannot be computed are None, never 0 — "no stop recorded" and "stop at
        zero" are different things.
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

        qty = _number(position.get("qty"))
        entry = _number(position.get("avg_entry_price"))
        value = _number(position.get("market_value"))
        if value is None and qty is not None and price is not None:
            value = qty * price

        pnl = _number(position.get("unrealized_pl"))
        if pnl is None and value is not None and qty is not None and entry is not None:
            pnl = value - qty * entry

        to_stop = _pct_gap(stop, price, price) if (stop and price) else None
        to_target = _pct_gap(price, target, price) if (target and price) else None

        rows.append({
            "ticker":        ticker,
            "qty":           qty,
            "entry":         entry,
            "price":         price,
            "value":         value,
            "pnl":           pnl,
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
def _load_account() -> dict:
    try:
        from src.ingestion.alpaca_client import AlpacaClient
        return AlpacaClient().get_account()
    except Exception:
        return {}


def _failed(exc: Exception) -> pd.DataFrame:
    """
    An empty frame that says why it is empty.

    A loader that swallows an exception and returns a bare frame turns every
    failure into "the broker has nothing to report" — the one answer that sends
    the reader looking in the wrong place. The frames the client returns carry a
    status; the ones these loaders invent must carry one too.
    """
    frame = pd.DataFrame()
    frame.attrs["status"] = "error"
    frame.attrs["reason"] = str(exc)[:200] or exc.__class__.__name__
    return frame


def _status_of(frame: pd.DataFrame) -> tuple[str, Optional[str]]:
    """The read status and reason a result frame carries."""
    attrs = getattr(frame, "attrs", {}) or {}
    status = attrs.get("status") or ("ok" if not frame.empty else "unknown")
    return status, attrs.get("reason")


@st.cache_data(ttl=900, show_spinner=False)
def _load_funding() -> tuple[pd.DataFrame, str, Optional[str]]:
    """
    Deposits and withdrawals. Rarely changes, so cached for longer.

    Returns the frame with its status and reason beside it, rather than relying
    on DataFrame.attrs alone: attrs go through Streamlit's cache today, but the
    difference between "no deposits" and "the call failed" is too important to
    rest on that.
    """
    try:
        from src.ingestion.alpaca_client import AlpacaClient
        frame = AlpacaClient().get_funding_history()
    except Exception as exc:
        frame = _failed(exc)
    status, reason = _status_of(frame)
    return frame, status, reason


# Extra days fetched before a window, so there is a day to measure from. A
# window's opening value is the equity the day BEFORE it starts, and a Monday
# window needs to reach back over a weekend to find one.
_BASELINE_LOOKBACK_DAYS = 10


@st.cache_data(ttl=300, show_spinner=False)
def _load_history(start, end) -> tuple[pd.DataFrame, str, Optional[str]]:
    """
    Account equity over time, reaching a little before the window.

    The extra days are what window_performance() measures from; it filters the
    window itself, so they never appear in the figures or the chart. Without
    them a window that opens after a quiet stretch has nothing to open against
    and reads as no change at all.

    Returns the frame with its status and reason beside it, as _load_funding()
    does, so an unreachable broker never reads as an account with no history.
    """
    try:
        from datetime import timedelta as _timedelta

        from src.ingestion.alpaca_client import AlpacaClient
        client = AlpacaClient()
        if start is None:
            frame = client.get_portfolio_history(period="all", timeframe="1D")
        else:
            frame = client.get_portfolio_history(
                start=start - _timedelta(days=_BASELINE_LOOKBACK_DAYS),
                end=end,
                timeframe="1D",
            )
    except Exception as exc:
        frame = _failed(exc)
    status, reason = _status_of(frame)
    return frame, status, reason


@st.cache_data(ttl=900, show_spinner=False)
def _load_benchmark_window_pct(start, end, ticker: str) -> Optional[float]:
    """
    What the benchmark did between two dates, or None.

    Tries stored history first and falls back to the broker's recent bars, since
    the stored file stops wherever the last data sync left it. The closing price
    is the latest quote when the window runs to today.
    """
    try:
        from datetime import date as _date

        from dashboard.money import benchmark_return
        from src.config import get_config
        from src.ingestion.alpaca_client import AlpacaClient
        from src.ingestion.storage import ParquetStore

        def _price_on(bars: pd.DataFrame, when) -> Optional[float]:
            if bars is None or bars.empty or "timestamp" not in bars.columns:
                return None
            days = pd.to_datetime(bars["timestamp"], utc=True).dt.date
            upto = bars[days <= when]
            return float(upto.iloc[-1]["close"]) if not upto.empty else None

        stored = ParquetStore(get_config().data.storage_path).load_ohlcv(ticker)
        client = AlpacaClient()

        start_price = _price_on(stored, start) if start else None
        if start_price is None and start:
            span = (_date.today() - start).days + 5
            start_price = _price_on(client.get_recent_bars(ticker, days=span), start)
        if start_price is None:
            return None

        if end is None or end >= _date.today():
            end_price = client.get_latest_price(ticker)
        else:
            end_price = _price_on(stored, end)
        return benchmark_return(start_price, end_price)
    except Exception:
        return None


@st.cache_data(ttl=900, show_spinner=False)
def _load_benchmark_pct(since: Optional[str], ticker: str) -> Optional[float]:
    """
    What the benchmark did over the same period, or None.

    The starting price comes from stored history, the current one from a single
    quote — so a stale local file cannot make the comparison look better or
    worse than it was.
    """
    if not since:
        return None
    try:
        from dashboard.money import benchmark_return
        from src.config import get_config
        from src.ingestion.storage import ParquetStore

        bars = ParquetStore(get_config().data.storage_path).load_ohlcv(ticker)
        if bars is None or bars.empty or "timestamp" not in bars.columns:
            return None
        start_day = pd.to_datetime(since, utc=True)
        earlier = bars[pd.to_datetime(bars["timestamp"], utc=True) <= start_day]
        if earlier.empty:
            return None

        from src.ingestion.alpaca_client import AlpacaClient
        return benchmark_return(
            earlier.iloc[-1]["close"], AlpacaClient().get_latest_price(ticker)
        )
    except Exception:
        return None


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


#: Columns whose text is coloured by its sign.
SIGNED_COLUMNS = ("P&L", "P&L %")

GAIN_COLOUR = "color: #16a34a"
LOSS_COLOUR = "color: #dc2626"


def _fmt_shares(value: Optional[float]) -> str:
    """Share counts, with fractional holdings cut to two places."""
    if value is None:
        return "—"
    if float(value).is_integer():
        return f"{int(value):,}"
    return f"{value:,.2f}"


def positions_table(rows: list[dict]) -> pd.DataFrame:
    """
    The open-positions table, in the order the page shows it.

    Each position reads left to right as a sentence: how many shares, what you
    paid, what it is worth now, what that is in money and in percent, then how
    far it is from being sold at either end.

    Args:
        rows: position_rows() output, already sorted nearest-stop-first.

    Returns:
        DataFrame of formatted strings — an empty one when there are no rows.
    """
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame([{
        "Ticker":    r["ticker"],
        "Shares":    _fmt_shares(r.get("qty")),
        "Paid":      _fmt_price(r.get("entry")),
        "Price":     _fmt_price(r["price"]),
        "Value":     _fmt_price(r.get("value")),
        "P&L":       _fmt_signed_money(r.get("pnl")),
        "P&L %":     _fmt_pct(r["pnl_pct"]),
        "Stop":      _fmt_price(r["stop"]),
        "To stop":   _fmt_pct(r["to_stop_pct"]),
        "Target":    _fmt_price(r["target"]),
        "To target": _fmt_pct(r["to_target_pct"]),
    } for r in rows])


def sign_colour(text) -> str:
    """Green for a gain, red for a loss, nothing for an unknown."""
    value = str(text)
    if value.startswith("+"):
        return GAIN_COLOUR
    if value.startswith("−") or value.startswith("-"):
        return LOSS_COLOUR
    return ""


def style_positions(table: pd.DataFrame):
    """Colour the two P&L columns by sign; everything else is left alone."""
    if table is None or table.empty:
        return table
    columns = [c for c in SIGNED_COLUMNS if c in table.columns]
    if not columns:
        return table
    try:
        return table.style.map(sign_colour, subset=columns)
    except Exception:  # pragma: no cover — older pandas
        return table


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

# _fmt_price doubles as the money formatter: same shape, same em dash when a
# figure is unknown.
_fmt_money = _fmt_price


def _fmt_signed_money(value: Optional[float]) -> str:
    """Money with its sign, because a loss must not read like a balance."""
    if value is None:
        return "—"
    return f"{'+' if value >= 0 else '−'}${abs(value):,.2f}"


def source_problem(
    status: Optional[str],
    reason: Optional[str],
    asked_for: str,
    nothing_there: str,
) -> str:
    """
    Why a broker read came back with nothing, in words.

    Args:
        status:        The read status the frame carried — "error", "empty", or
                       anything else, which means nobody said.
        reason:        The API's own message, when there was one.
        asked_for:     What was requested, e.g. "the funding history".
        nothing_there: What to say when the broker answered with nothing, which
                       is not a failure and must not be worded like one.

    Returns:
        A clause that can be dropped into a sentence after "because".
    """
    if status == "error":
        tail = f" ({reason})" if reason else ""
        return f"the broker refused the request for {asked_for}{tail}"
    if status == "empty":
        return nothing_there
    return f"{asked_for} could not be read"


def money_lines(
    summary: dict,
    history_status: Optional[str] = None,
    history_reason: Optional[str] = None,
) -> list[str]:
    """
    The sentences under the money figures, in order.

    Kept out of the rendering so the wording can be tested: these lines say what
    the numbers mean, and a wrong one is worse than no line at all.

    Args:
        summary:        A dashboard.money.summarise() result.
        history_status: Read status of the equity history, when it was needed —
                        "ok", "empty", "error". Used to say why a figure had to
                        fall back, so the reader is not left guessing.
        history_reason: The API's own message for that read, if any.

    Returns:
        Captions to show, in order. Empty when there is nothing to add.
    """
    lines: list[str] = []

    since = summary.get("funded_since")
    status = summary.get("funding_status")
    basis = summary.get("invested_basis")
    deposits_why = source_problem(
        status, summary.get("funding_reason"), "the funding history",
        "the broker records no deposits for this account",
    )

    if summary.get("invested") is None:
        if status == "error":
            reason = summary.get("funding_reason")
            tail = f" ({reason})" if reason else ""
            lines.append(
                "The broker refused the request for the funding history"
                f"{tail}, so “paid in” and the overall result are unavailable. "
                "Everything else is live."
            )
        else:
            lines.append(
                "The broker records no deposits for this account, so “paid in” "
                "and the overall result are unavailable. Everything else is live."
            )
    elif basis == "history":
        lines.append(
            f"“Paid in” is estimated from the first value the account was ever "
            f"recorded at, because {deposits_why}. Later deposits would not be "
            "counted, so treat the overall result as approximate."
        )
    elif basis == "holdings":
        history_why = source_problem(
            history_status, history_reason, "the equity history",
            "the broker has no equity history for this account",
        )
        lines.append(
            f"“Paid in” is a rough estimate — cash plus what the open positions "
            f"cost — because {deposits_why}, and {history_why}. It counts every "
            "closed trade as break-even, so the result beside it is really just "
            "what the open positions are up or down."
        )
    elif since:
        lines.append(f"Paid in since {since}.")

    realized = summary.get("realized")
    # On the holdings estimate the banked figure is zero by construction, and
    # saying "nothing is banked" would be reporting the assumption as a finding.
    if realized is not None and basis != "holdings":
        lines.append(
            f"Of that result, {_fmt_signed_money(realized)} is banked — closed "
            "trades, fees and anything else that moved cash — and "
            f"{_fmt_signed_money(summary.get('unrealized'))} is still riding on "
            "open positions."
        )

    bench = summary.get("benchmark_pct")
    if bench is not None:
        name = summary.get("benchmark_name") or "the benchmark"
        gap = summary.get("vs_benchmark_pct")
        if gap is None:
            lines.append(f"{name} returned {bench:+.1f}% over the same period.")
        else:
            verb = "ahead of" if gap >= 0 else "behind"
            lines.append(
                f"{name} returned {bench:+.1f}% over the same period — "
                f"{abs(gap):.1f} points {verb} it."
            )

    if not summary.get("today_is_live"):
        lines.append(
            "Markets are closed, so there is no change to show for today — "
            "it reappears at the next session."
        )

    lines.extend(summary.get("checks") or [])
    return lines


# What to add to a figure's label when it did not come from the broker's own
# deposit records, keyed by dashboard.money.summarise()'s invested_basis.
_ESTIMATE_SUFFIX = {"history": " (estimated)", "holdings": " (rough estimate)"}


def _broker_module_warning() -> Optional[str]:
    """The stale-module warning, or None. Never raises — it is a warning."""
    try:
        from dashboard.data_access import broker_module_mismatch
        return broker_module_mismatch()
    except Exception:
        return None


def _render_money(open_now: bool) -> None:
    """The money section: paid in, what it is worth now, and the difference."""
    from dashboard.money import (
        net_deposits, paid_in_estimate, paid_in_from_holdings, summarise,
    )

    account = _load_account()
    if not account:
        st.warning(
            "Could not reach the broker, so the money figures are unavailable. "
            "The rest of the page still works."
        )
        return

    # New dashboard code against an older src in memory answers get_account()
    # and goes quiet on everything newer. Say so here, where the quiet shows up.
    stale = _broker_module_warning()
    if stale:
        st.warning(stale)

    positions = _load_positions()
    funding, funding_status, funding_reason = _load_funding()
    funding.attrs["status"] = funding_status
    funding.attrs["reason"] = funding_reason
    deposits = net_deposits(funding)

    # "Paid in" is the figure the reader cares about most, and it is the only
    # one that needs its own call. When that call cannot be made — a key without
    # permission for account activities, an account the broker records no
    # deposits for — fall back to the equity history, and then to the holdings,
    # rather than showing a dash beside a live account value. Each step is
    # weaker than the last and the caption underneath says which one answered.
    estimate = None
    last_resort = None
    history_status = history_reason = None
    if deposits["net"] is None:
        history, history_status, history_reason = _load_history(None, None)
        estimate = paid_in_estimate(history)
        if estimate is None:
            last_resort = paid_in_from_holdings(account, positions)

    summary = summarise(
        account,
        positions,
        funding=funding,
        market_open=open_now,
        benchmark_pct=_load_benchmark_pct(deposits["since"], BENCHMARK),
        benchmark_name=BENCHMARK,
        invested_estimate=estimate,
        invested_last_resort=last_resort,
    )

    st.subheader("Your money")

    basis = summary.get("invested_basis")
    row1 = st.columns(3)
    row1[0].metric(
        "Paid in" + _ESTIMATE_SUFFIX.get(basis, ""),
        _fmt_money(summary["invested"]),
        help="Deposits minus withdrawals — your own money, not the system's.",
    )
    row1[1].metric(
        "Worth now",
        _fmt_money(summary["value"]),
        delta=(
            f"{_fmt_signed_money(summary['today'])} today"
            if summary["today_is_live"] and summary["today"] is not None else None
        ),
        help="Cash plus the market value of everything held.",
    )
    pnl_pct = summary["pnl_pct"]
    row1[2].metric(
        "Profit / loss" + _ESTIMATE_SUFFIX.get(basis, ""),
        _fmt_signed_money(summary["pnl"]),
        delta=None if pnl_pct is None else f"{pnl_pct:+.1f}% all time",
        help=(
            "What it is worth now, less what you paid in."
            if basis == "funding" else
            "What it is worth now, less the figure beside it — which is itself "
            "an estimate, so read this as one too."
        ),
    )

    row2 = st.columns(3)
    row2[0].metric(
        "Cash to invest",
        _fmt_money(summary["cash"]),
        help="Settled cash the system can still put to work.",
    )
    row2[1].metric(
        f"In positions ({summary['positions_count']})",
        _fmt_money(summary["positions_value"]),
        help="Market value of the open positions.",
    )
    unreal_pct = summary["unrealized_pct"]
    row2[2].metric(
        "Open P&L",
        _fmt_signed_money(summary["unrealized"]),
        delta=None if unreal_pct is None else f"{unreal_pct:+.1f}% on cost",
        help="Profit or loss on positions still open, against what they cost.",
    )

    for line in money_lines(summary, history_status, history_reason):
        st.caption(line)

    _render_period(funding)


def _period_choice() -> tuple[str, object, object]:
    """
    The window the reader picked: its label and its two dates.

    Navigation and display only — picking a window reads data and changes
    nothing, so the read-only gate does not apply.
    """
    from dashboard.money import PERIODS, period_bounds

    labels = [label for label, _ in PERIODS]
    if st.session_state.get(_PERIOD_KEY) not in labels:
        st.session_state[_PERIOD_KEY] = "30 days"

    if hasattr(st, "segmented_control"):
        chosen = st.segmented_control(
            "Period", labels, key=_PERIOD_KEY, label_visibility="collapsed",
        )
    else:  # pragma: no cover — older Streamlit
        chosen = st.radio(
            "Period", labels, key=_PERIOD_KEY, horizontal=True,
            label_visibility="collapsed",
        )
    chosen = chosen or "30 days"

    if chosen != "Custom":
        start, end = period_bounds(chosen)
        return chosen, start, end

    from datetime import date as _date, timedelta as _timedelta

    picked = st.date_input(
        "Dates",
        value=(_date.today() - _timedelta(days=30), _date.today()),
        max_value=_date.today(),
        key="today_period_dates",
    )
    if isinstance(picked, (list, tuple)) and len(picked) == 2:
        return chosen, picked[0], picked[1]
    # A half-finished range: wait for the second date rather than guess.
    return chosen, None, None


def _render_period(funding: pd.DataFrame) -> None:
    """Profit or loss over a window the reader chooses, with an equity chart."""
    from dashboard.money import window_performance

    st.markdown("**Over a period**")
    label, start, end = _period_choice()
    if label == "Custom" and start is None:
        st.caption("Pick both dates to see the result for that window.")
        return

    history, status, reason = _load_history(start, end)
    window = window_performance(history, funding, start, end)
    if window["closed"] is None:
        if status == "error":
            tail = f" ({reason})" if reason else ""
            st.caption(
                "The broker refused the request for the equity history"
                f"{tail}, so there is no result for this window. The figures "
                "above are live."
            )
        else:
            st.caption(
                "The broker has no equity history for this window yet — try a "
                "longer one."
            )
        return

    bench = _load_benchmark_window_pct(start, end, BENCHMARK)

    cols = st.columns(3)
    cols[0].metric(
        f"Profit / loss ({label.lower()})",
        _fmt_signed_money(window["pnl"]),
        delta=(None if window["pnl_pct"] is None
               else f"{window['pnl_pct']:+.1f}%"),
        help="Change in account value over the window, with deposits and "
             "withdrawals inside it taken out.",
    )
    cols[1].metric(
        "Started at",
        _fmt_money(window["opened"]),
        help="Account value the day before the window opened — what the result "
             "is measured against.",
    )
    cols[2].metric(
        f"{BENCHMARK} over the same window",
        "—" if bench is None else f"{bench:+.1f}%",
        delta=(None if (bench is None or window["pnl_pct"] is None)
               else f"{window['pnl_pct'] - bench:+.1f} pts"),
        help="Buying and holding the benchmark instead, over the same dates.",
    )

    points = window["points"]
    if points is not None and len(points) > 1:
        st.line_chart(points.set_index("date")["equity"], height=180)

    for line in period_lines(window, label):
        st.caption(line)


def period_lines(window: dict, label: str) -> list[str]:
    """The sentences under the window figures."""
    lines: list[str] = []

    flows = window.get("flows") or 0.0
    if flows:
        direction = "paid in" if flows > 0 else "taken out"
        lines.append(
            f"{_fmt_money(abs(flows))} was {direction} during this window and is "
            "not counted as profit."
        )

    if not window.get("in_window"):
        as_of = window.get("as_of")
        when = f" ({as_of:%d %b})" if as_of is not None else ""
        lines.append(
            "Nothing traded in this window — the market was shut. The figures "
            f"are the last recorded day{when}."
        )
    else:
        days = window.get("days") or 0
        if days:
            lines.append(f"{days} trading day{'s' if days != 1 else ''} of data.")

    if window.get("pnl_pct") is None and window.get("pnl") is not None:
        lines.append(
            "The account held nothing at the start of this window, so there is "
            "no percentage to compare against."
        )
    return lines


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
    st.caption(
        f"**{mode}** · Market {'open' if open_now else 'closed'} · "
        f"{bot_data_label(state)}"
    )
    if state["level"] == "stale":
        st.error(state["help"])
    elif state["level"] == "unknown":
        st.caption(state["help"])

    st.divider()

    # ── The money ─────────────────────────────────────────────────
    _render_money(open_now)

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

        st.dataframe(
            style_positions(positions_table(rows)),
            use_container_width=True,
            hide_index=True,
        )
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
