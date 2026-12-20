"""
dashboard/app.py — Streamlit dashboard for StockAI.

Six pages, each holding related sections (see dashboard/page_map.py, which the
sidebar, the dispatch below and the tests all read):

  1. Today       — the home screen, plus the activity feed
  2. Positions   — portfolio, stops and targets, P&L, risk limits
  3. Signals     — today's decisions, sentiment, the ML ensemble
  4. Discovery   — discovered candidates and watchlist alerts
  5. Performance — report card, strategies, drift monitor, backtest, audit log
  6. Settings    — config editor, the go-live gate and kill switch, how it works

Run with:
    streamlit run dashboard/app.py
"""
from __future__ import annotations

import math
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

# ── Page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="StockAI",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Lazy imports (avoid crashing dashboard if src not on path) ────────────────
import sys
_ROOT = Path(__file__).parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# ── Auto-refresh: reload page every 60 seconds ───────────────────────────────
try:
    from streamlit_autorefresh import st_autorefresh
    st_autorefresh(interval=60_000, limit=None, key="global_autorefresh")
except ImportError:
    pass  # graceful fallback if package not installed

from dashboard.data_access import (
    drop_cached_checks,
    enable_fresh_reads,
    freshness,
    last_bot_write,
    load_stop_state,
    record_source_versions,
    refresh_stale_source,
    storage_module_mismatch,
)
from dashboard.page_map import (
    HOME,
    PAGE_ICONS,
    PAGES,
    resolve_legacy,
    section_key,
    sections,
    target_for,
)
from dashboard.permissions import actions_allowed, mode_label, render_readonly_banner
from src.config import get_config, reload_config

# Reader mode: every ParquetStore built in this process re-checks S3 before a
# read, so a long-lived container stops serving the first snapshot it fetched.
#
# Guarded: anything that runs at app import can take the whole dashboard down
# with a blank page and a stack trace, which is how a hosted release failed
# before. A startup step that cannot complete is reported in the sidebar and the
# rest of the app still renders.
_STARTUP_WARNING: Optional[str] = None
try:
    enable_fresh_reads()
except Exception as _exc:  # pragma: no cover — defensive
    _STARTUP_WARNING = f"Reader mode is off: {_exc}"

# Before anything is imported from src: drop whatever a release has superseded,
# so the imports below bind this rerun to the code on disk rather than to a copy
# the container has been holding since the last reboot. See data_access.
_RELOAD_NOTE = refresh_stale_source()

from src.live.live_trader import LiveTrader
from src.ingestion.storage import ParquetStore
from src.monitoring.model_monitor import ModelMonitor, DriftReport

# Stamp what those imports just loaded, at the moment they loaded it. Recording
# only on the next rerun would stamp a file that had already been replaced, and
# the staleness would never be seen.
record_source_versions()


# ── Helpers ───────────────────────────────────────────────────────────────────

@st.cache_resource
def _get_store() -> ParquetStore:
    cfg = get_config()
    return ParquetStore(cfg.data.storage_path, refresh_reads=True)


@st.cache_data(ttl=60)
def _bot_data_age() -> Optional[datetime]:
    """Newest write the bot has made to S3. Cached so the sidebar costs one list call."""
    return last_bot_write()


@st.cache_data(ttl=60)
def _stop_state() -> tuple[dict, dict]:
    """Trailing stops and take-profits as the bot last wrote them to S3."""
    return load_stop_state()


@st.cache_resource
def _get_monitor() -> ModelMonitor:
    return ModelMonitor()


@st.cache_data(ttl=60)
def _load_signals(days_back: int = 7) -> pd.DataFrame:
    store = _get_store()
    end   = date.today()
    start = end - timedelta(days=days_back)
    return store.load_signals(start=start, end=end)


@st.cache_data(ttl=60)
def _load_audit(days_back: int = 30) -> pd.DataFrame:
    store = _get_store()
    end   = date.today()
    start = end - timedelta(days=days_back)
    return store.load_audit(start=start, end=end)


def _fmt_pct(v: float) -> str:
    return f"{v:+.1%}" if math.isfinite(v) else "—"


def _fmt_num(v: float, decimals: int = 2) -> str:
    return f"{v:.{decimals}f}" if math.isfinite(v) else "—"


def _direction_color(direction: str) -> str:
    return "🟢" if direction == "BUY" else "🔴"


def _is_market_open() -> bool:
    """
    Return True if US stock market is currently open (ET timezone).

    `datetime` must stay imported at module level: this used to raise NameError
    on every call, which the except swallowed, so the badge always read
    "Market Closed".
    """
    try:
        from zoneinfo import ZoneInfo
        et  = ZoneInfo("America/New_York")
        now = datetime.now(et)
        if now.weekday() >= 5:
            return False
        open_  = now.replace(hour=9,  minute=30, second=0, microsecond=0)
        close_ = now.replace(hour=16, minute=0,  second=0, microsecond=0)
        return open_ <= now <= close_
    except Exception:
        return False


_SECTOR_MAP: dict[str, str] = {
    "NVDA": "Tech",    "MSFT": "Tech",   "AAPL": "Tech",   "GOOGL": "Tech",
    "META": "Tech",    "AMD":  "Tech",   "ORCL": "Tech",   "CRWD": "Tech",
    "TSM":  "Tech",    "QCOM": "Tech",   "INTC": "Tech",   "CRM":  "Tech",
    "PLTR": "Tech",    "NET":  "Tech",   "AVGO": "Tech",   "AMZN": "Tech",
    "TSLA": "Tech",    "QQQ":  "Tech ETF",
    "LLY":  "Healthcare", "JNJ": "Healthcare", "PFE":  "Healthcare",
    "ABBV": "Healthcare", "MRNA":"Healthcare", "UNH":  "Healthcare",
    "XLV":  "Healthcare ETF",
    "XOM":  "Energy",  "CVX":  "Energy",  "NEE":  "Energy",  "ENPH": "Energy",
    "XLE":  "Energy ETF",
    "LMT":  "Defence", "RTX":  "Defence", "NOC":  "Defence", "GD":   "Defence",
    "XLI":  "Industrials ETF",
    "JPM":  "Finance", "GS":   "Finance", "MS":   "Finance", "IBKR": "Finance",
    "XLF":  "Finance ETF",
    "SPY":  "Broad Market",
    "GLD":  "Gold",    "TLT":  "Bonds",
    "BTC":  "Crypto",
}


# ── Navigation ────────────────────────────────────────────────────────────────


def _normalise_page() -> None:
    """
    Make sure session_state names a page that exists.

    The menu used to have 19 entries; a browser tab left open across the change,
    or a link written against the old names, still carries one of them. Rather
    than render nothing, send it to the page that now holds it.
    """
    page = st.session_state.get("page")
    if page in PAGES:
        return

    moved = resolve_legacy(page) if page else None
    if moved:
        st.session_state["page"] = moved[0]
        st.session_state[section_key(moved[0])] = moved[1]
    else:
        st.session_state["page"] = HOME


def _section_picker(page: str) -> Optional[str]:
    """
    Let the reader choose a section of the current page.

    Only the chosen section is rendered. Streamlit tabs build every tab's
    contents on each run, which here would mean every page load fetching
    positions, audit history, drift reports and sentiment at once — so this is a
    picker, not tabs.

    Args:
        page: The current page name.

    Returns:
        The chosen section label, or None for a page with a single section.
    """
    labels = sections(page)
    if len(labels) <= 1:
        return labels[0] if labels else None

    key = section_key(page)
    if st.session_state.get(key) not in labels:
        st.session_state[key] = labels[0]

    if hasattr(st, "segmented_control"):
        chosen = st.segmented_control(
            "Section", labels, key=key, label_visibility="collapsed",
        )
    else:  # pragma: no cover — older Streamlit
        chosen = st.radio(
            "Section", labels, key=key, horizontal=True, label_visibility="collapsed",
        )
    # A segmented control can be deselected, which reads as None. The page still
    # has to show something, so fall back to where it opens.
    return chosen or labels[0]


def _render_section(target: str) -> None:
    """
    Render one section, importing its module only when it is shown.

    Args:
        target: "function_name" for a page function in this module, or
                "module.path:function_name" for a view module.
    """
    module_path, _, func_name = target.rpartition(":")
    if module_path:
        import importlib
        render = getattr(importlib.import_module(module_path), func_name)
    else:
        render = globals()[func_name]
    render()


# ── Sidebar ───────────────────────────────────────────────────────────────────

def _sidebar() -> str:
    cfg = reload_config()

    _normalise_page()

    st.sidebar.title("StockAI")

    # Trading mode badge
    if cfg.is_live:
        st.sidebar.error("🔴 LIVE — real money at risk")
    else:
        st.sidebar.success("🟡 PAPER — simulation")

    # Market hours badge
    if _is_market_open():
        st.sidebar.success("🟢 Market Open")
    else:
        st.sidebar.info("⚫ Market Closed")

    # Read-only badge — this copy cannot place orders or change settings
    _readonly_label = mode_label()
    if _readonly_label:
        st.sidebar.warning(_readonly_label)

    # A half-updated process (new dashboard code, older src still in memory)
    # used to take the app down at import. Now it says so and keeps rendering.
    for _problem in (_STARTUP_WARNING, storage_module_mismatch()):
        if _problem:
            st.sidebar.warning(f"⚠️ {_problem}")

    # Said quietly: a reload that worked needs no attention, but seeing it
    # happen is how anyone knows a release landed without a reboot.
    if _RELOAD_NOTE:
        st.sidebar.caption(_RELOAD_NOTE)

    # When did the bot last write anything? The dashboard reads S3, so an old
    # timestamp here means the bot is quiet, not that the page is broken.
    _fresh = freshness(_bot_data_age(), _is_market_open())
    if _fresh["level"] == "stale":
        st.sidebar.error(_fresh["text"])
        st.sidebar.caption(_fresh["help"])
    else:
        st.sidebar.caption(_fresh["text"], help=_fresh["help"])

    # Account snapshot. "Portfolio / +$0 / Cash" said nothing useful: the day's
    # change is zero whenever the market is shut, and neither figure says how
    # much of the total is money that was paid in. The full breakdown is on
    # Today; this is the short version, with labels that mean something.
    try:
        from src.ingestion.alpaca_client import AlpacaClient
        _acct      = AlpacaClient()._trading_client.get_account()
        _total     = float(_acct.portfolio_value)
        _last_eq   = float(_acct.last_equity) if _acct.last_equity else _total
        _day_pnl   = _total - _last_eq
        st.sidebar.metric(
            "Account value", f"${_total:,.2f}",
            delta=f"${_day_pnl:+,.2f} today" if _is_market_open() else None,
            help="Cash plus the market value of everything held. "
                 "Today shows what you paid in and what it has made.",
        )
        st.sidebar.metric(
            "Cash to invest", f"${float(_acct.cash):,.2f}",
            help="Settled cash the system can still put to work.",
        )
        if not _is_market_open():
            st.sidebar.caption("Market closed — today's change updates at the open.")
    except Exception:
        st.sidebar.caption(f"Mode: **{cfg.trading.mode.upper()}**")

    st.sidebar.divider()

    def _nav(label: str, page: str) -> None:
        active = st.session_state["page"] == page
        if st.sidebar.button(
            label,
            use_container_width=True,
            type="primary" if active else "secondary",
            key=f"nav_{page}",
        ):
            st.session_state["page"] = page
            st.rerun()

    # Six entries, read from dashboard/page_map.py. What used to be 19 menu
    # items is now sections inside these pages — nothing was dropped.
    for _page in PAGES:
        _nav(f"{PAGE_ICONS.get(_page, '•')}  {_page}", _page)
        # The sections of the page you are on, as a reminder of what is in it.
        # Only the current one, so the sidebar stays six lines long.
        if st.session_state["page"] == _page and len(sections(_page)) > 1:
            st.sidebar.caption(" · ".join(sections(_page)))

    st.sidebar.divider()
    if st.sidebar.button("🔄 Refresh", use_container_width=True):
        # Clear Streamlit's caches AND the recorded S3 freshness checks, so the
        # next read goes back to S3 instead of waiting out the 60-second window.
        st.cache_data.clear()
        drop_cached_checks()
        st.rerun()

    return st.session_state["page"]


# ── Page: Signals Today ───────────────────────────────────────────────────────

def page_signals() -> None:
    st.header("Signals Today")

    # ── Daily Digest Card ─────────────────────────────────────────
    today_signals = _load_signals(days_back=1)
    today_audit = _load_audit(days_back=1)

    st.markdown("### 📋 Daily Digest")
    d1, d2, d3, d4 = st.columns(4)

    sig_count = len(today_signals)
    approved_count = len(today_signals[today_signals["approved"] == True]) if not today_signals.empty and "approved" in today_signals.columns else 0
    blocked_count = sig_count - approved_count

    d1.metric("Signals Generated", sig_count,
              help="Total signals from all strategies today")
    d2.metric("Approved", f"✅ {approved_count}",
              help="Signals that passed confidence + risk checks")
    d3.metric("Blocked", f"🚫 {blocked_count}",
              help="Signals rejected (low confidence, risk limits, correlation)")

    if not today_audit.empty and "status" in today_audit.columns:
        submitted = (today_audit["status"] == "submitted").sum()
        d4.metric("Orders Placed", f"📤 {submitted}")
    else:
        d4.metric("Orders Placed", "📤 0")

    # Digest summary text
    if not today_signals.empty and "ticker" in today_signals.columns and "direction" in today_signals.columns:
        approved_df = today_signals[today_signals.get("approved", True) == True] if "approved" in today_signals.columns else today_signals
        if not approved_df.empty:
            trades = [f"{row['ticker']} {row['direction']}" for _, row in approved_df.head(5).iterrows()]
            st.success(f"**Today's trades:** {', '.join(trades)}")
        else:
            st.info("No approved signals today — all strategies returned HOLD or were blocked by risk checks.")
    else:
        st.info("No signal data for today yet. Pipeline runs every 30 minutes during market hours.")

    st.divider()

    # ── Original signals view ─────────────────────────────────────
    days = st.slider("Look-back (days)", min_value=1, max_value=30, value=1)
    df   = _load_signals(days_back=days)

    if df.empty:
        st.info("No signals found for the selected period.")
        return

    # Filter controls
    col1, col2, col3 = st.columns(3)
    with col1:
        tickers = ["All"] + sorted(df["ticker"].unique().tolist()) if "ticker" in df.columns else ["All"]
        ticker_filter = st.selectbox("Ticker", tickers)
    with col2:
        strategies = ["All"] + sorted(s for s in df["strategy"].unique().tolist() if s and str(s) != "nan") if "strategy" in df.columns else ["All"]
        strategy_filter = st.selectbox("Strategy", strategies)
    with col3:
        direction_filter = st.selectbox("Direction", ["All", "BUY", "SELL"])

    filtered = df.copy()
    if ticker_filter    != "All" and "ticker"    in filtered.columns:
        filtered = filtered[filtered["ticker"]    == ticker_filter]
    if strategy_filter  != "All" and "strategy"  in filtered.columns:
        filtered = filtered[filtered["strategy"]  == strategy_filter]
    if direction_filter != "All" and "direction" in filtered.columns:
        filtered = filtered[filtered["direction"] == direction_filter]

    st.caption(f"{len(filtered)} signal(s) shown")

    # Metrics row
    if not filtered.empty and "confidence" in filtered.columns:
        approved = filtered[filtered.get("approved", pd.Series(True, index=filtered.index)) == True] if "approved" in filtered.columns else filtered
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total signals",  len(filtered))
        m2.metric("Approved",       len(approved))
        m3.metric("Avg confidence", f"{filtered['confidence'].mean():.1%}" if not filtered.empty else "—")
        m4.metric("Tickers",        filtered["ticker"].nunique() if "ticker" in filtered.columns else "—")

    # ── Signal cards ─────────────────────────────────────────────
    if "approved" in filtered.columns:
        filtered = filtered.sort_values(["approved", "confidence"], ascending=[False, False])

    for _, row in filtered.iterrows():
        ticker    = row.get("ticker", "?")
        raw_dir   = str(row.get("direction", "HOLD"))
        direction = raw_dir.replace("🟢 ", "").replace("🔴 ", "")
        confidence  = float(row.get("confidence", 0) or 0)
        strategy    = row.get("strategy", "?")
        pattern     = row.get("pattern", "")
        approved    = bool(row.get("approved", False))
        block_reason = str(row.get("block_reason", "") or "")
        llm_summary  = str(row.get("llm_summary", "") or "")
        ts = str(row.get("timestamp", ""))[:16]

        icon   = "🟢" if direction == "BUY" else "🔴"
        badge  = "✅ Approved" if approved else "🚫 Blocked"
        label  = f"{icon} **{ticker}** · {direction} · {strategy} · conf={confidence:.0%} · {badge}"

        with st.expander(label, expanded=approved):
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Confidence", f"{confidence:.0%}",
                      help="Statistical win-rate score — not generated by the LLM")
            entry = row.get("entry_price", 0) or 0
            stop  = row.get("stop_loss_price", 0) or 0
            size  = row.get("position_size_pct", 0) or 0
            c2.metric("Entry Price",   f"${float(entry):,.2f}" if entry else "—")
            c3.metric("Stop Loss",     f"${float(stop):,.2f}"  if stop  else "—")
            c4.metric("Position Size", f"{float(size):.1%}"    if size  else "—")

            if llm_summary:
                st.info(f"💡 {llm_summary}")

            if approved:
                # effective_risk, not risk: in live mode the gate the signal
                # actually had to clear is live_risk.min_confidence.
                st.success(
                    f"**Why approved:** {strategy} detected a **{direction}** pattern "
                    f"({pattern}). Confidence {confidence:.0%} exceeded the "
                    f"{get_config().effective_risk.min_confidence:.0%} threshold."
                )
            else:
                if block_reason:
                    st.error(f"**Blocked:** {block_reason}")
                else:
                    st.error("🚫 Did not pass risk or confidence checks.")

            st.caption(f"{ts} · {strategy} · {pattern}")


# ── Page: Portfolio ───────────────────────────────────────────────────────────

@st.cache_data(ttl=30)
def _load_alpaca_portfolio():
    """Fetch live account + positions + history + closed orders from Alpaca."""
    try:
        from src.ingestion.alpaca_client import AlpacaClient
        from alpaca.trading.requests import GetPortfolioHistoryRequest, GetOrdersRequest
        from alpaca.trading.enums import QueryOrderStatus
        import datetime as dt

        client  = AlpacaClient()
        account = client._trading_client.get_account()
        positions = client.get_positions()

        # Portfolio history (daily equity curve)
        history = client._trading_client.get_portfolio_history(
            GetPortfolioHistoryRequest(period="1M", timeframe="1D")
        )
        history_df = pd.DataFrame({
            "date":   [dt.datetime.fromtimestamp(t).date() for t in history.timestamp],
            "equity": history.equity,
            "pnl":    history.profit_loss,
        })

        # Closed filled orders (for realized P&L per ticker)
        closed_orders = client._trading_client.get_orders(
            GetOrdersRequest(status=QueryOrderStatus.CLOSED, limit=200)
        )
        order_rows = []
        for o in closed_orders:
            if o.filled_qty and float(o.filled_qty) > 0 and o.filled_avg_price:
                order_rows.append({
                    "ticker":    o.symbol,
                    "side":      o.side.value,
                    "qty":       float(o.filled_qty),
                    "avg_price": float(o.filled_avg_price),
                    "filled_at": o.filled_at,
                })
        orders_df = pd.DataFrame(order_rows)

        return {
            "portfolio_value": float(account.portfolio_value),
            "cash":            float(account.cash),
            "equity":          float(account.equity),
            "buying_power":    float(account.buying_power),
        }, positions, history_df, orders_df

    except Exception as exc:
        return None, pd.DataFrame(), pd.DataFrame(), pd.DataFrame()


def page_portfolio() -> None:
    st.header("Portfolio")

    acct, positions, history_df, orders_df = _load_alpaca_portfolio()

    # Derive starting balance from oldest equity in history — works for any account size
    if history_df is not None and not history_df.empty:
        valid_eq = history_df[history_df["equity"] > 0]["equity"]
        STARTING_BALANCE = float(valid_eq.iloc[0]) if not valid_eq.empty else None
    else:
        STARTING_BALANCE = None

    # ── Account summary ───────────────────────────────────────────
    st.subheader("Account Summary")

    if acct:
        total_value   = acct["portfolio_value"]
        cash          = acct["cash"]
        invested      = total_value - cash
        total_pnl     = total_value - STARTING_BALANCE if STARTING_BALANCE else None
        total_pnl_pct = total_pnl / STARTING_BALANCE if STARTING_BALANCE else None

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Total Value",      f"${total_value:,.2f}")
        m2.metric("Cash Available",   f"${cash:,.2f}")
        m3.metric("Invested",         f"${invested:,.2f}")
        if total_pnl is not None:
            m4.metric(
                "Total P&L",
                f"${total_pnl:+,.2f}",
                delta=f"{total_pnl_pct:+.2%}",
                delta_color="normal",
            )
        else:
            m4.metric("Total P&L", "—")
        m5.metric("Buying Power",     f"${acct['buying_power']:,.2f}")
    else:
        st.warning("Could not connect to Alpaca — showing cached audit data only.")

    # ── Equity curve ──────────────────────────────────────────────
    if history_df is not None and not history_df.empty and history_df["equity"].sum() > 0:
        import plotly.graph_objects as go
        active = history_df[history_df["equity"] > 0]
        fig_eq = go.Figure()
        fig_eq.add_trace(go.Scatter(
            x=active["date"], y=active["equity"],
            mode="lines+markers",
            line=dict(color="cyan", width=2),
            fill="tozeroy",
            fillcolor="rgba(0,200,255,0.08)",
            name="Portfolio Value",
        ))
        if STARTING_BALANCE:
            fig_eq.add_hline(y=STARTING_BALANCE, line_dash="dash", line_color="gray",
                             annotation_text=f"Starting ${STARTING_BALANCE:,.0f}")
        fig_eq.update_layout(
            title="Portfolio Value Over Time",
            yaxis_title="Value ($)",
            height=300,
            margin=dict(t=40, b=20),
        )
        st.plotly_chart(fig_eq, use_container_width=True)

    st.divider()

    # ── Open positions ─────────────────────────────────────────────
    st.subheader("Open Positions")

    if positions is not None and not positions.empty:
        pos = positions.copy()

        # Add unrealized P&L %
        if "unrealized_pl" in pos.columns and "market_value" in pos.columns:
            pos["cost_basis"] = pos["market_value"] - pos["unrealized_pl"]
            pos["pnl_pct"]    = pos["unrealized_pl"] / pos["cost_basis"].replace(0, float("nan"))

        # Format for display
        display_pos = pd.DataFrame({
            "Ticker":       pos["ticker"],
            "Shares":       pos["qty"],
            "Avg Entry $":  pos.get("avg_entry_price", pd.Series(["—"] * len(pos))),
            "Current $":    pos.get("current_price",   pd.Series(["—"] * len(pos))),
            "Market Value": pos["market_value"].apply(lambda v: f"${v:,.2f}"),
            "Unrealized P&L": pos["unrealized_pl"].apply(
                lambda v: f"${v:+,.2f}" if pd.notna(v) else "—"
            ),
            "P&L %": pos["pnl_pct"].apply(
                lambda v: f"{v:+.2%}" if pd.notna(v) else "—"
            ) if "pnl_pct" in pos.columns else "—",
            "Side": pos.get("side", pd.Series(["—"] * len(pos))),
        })

        st.dataframe(display_pos.reset_index(drop=True), use_container_width=True)

        # ── Per-position details with stops, TPs, and charts
        st.subheader("Position Details")
        st.caption("Click a position to see trailing stop, take-profit, and price chart.")
        for _, p in pos.iterrows():
            ticker = p["ticker"]
            pnl = p.get("unrealized_pl", 0)
            pnl_icon = "🟢" if pnl >= 0 else "🔴"
            pnl_str = f"${pnl:+,.2f}" if pd.notna(pnl) else "—"

            with st.expander(f"{pnl_icon} **{ticker}** — {pnl_str} P&L", expanded=False):
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Shares", p.get("qty", "—"))
                c2.metric("Avg Entry", f"${p.get('avg_entry_price', 0):,.2f}")
                c3.metric("Current", f"${p.get('current_price', 0):,.2f}")
                c4.metric("P&L", pnl_str,
                          help="Unrealized profit/loss on this position")

                # Show trailing stop / take-profit if available. Read from the
                # bot's S3 state, not from local disk — this process never wrote
                # those files, so locally there is nothing to find.
                try:
                    _trailing, _tps = _stop_state()
                    ts = _trailing.get(ticker)
                    tp = _tps.get(ticker)
                    s1, s2, s3 = st.columns(3)
                    if ts:
                        s1.metric("Trailing Stop", f"${ts['stop_price']:,.2f}",
                                  help="Sells if price drops to this level. Trails up with price.")
                        s2.metric("High Water", f"${ts['high_water']:,.2f}",
                                  help="Highest price since entry — stop trails from here")
                    else:
                        s1.metric("Trailing Stop", "Not tracked",
                                  help="Trailing stop is registered when scheduler is running")
                    if tp:
                        s3.metric("Take-Profit", f"${tp:,.2f}",
                                  help="Auto-sells when price reaches this target")
                    else:
                        s3.metric("Take-Profit", "Not set")
                except Exception:
                    pass

                # Price chart
                try:
                    from dashboard.widgets.price_chart import render_price_chart
                    render_price_chart(ticker, period="1mo", show_controls=False,
                                       height=280, key_prefix=f"port_{ticker}_")
                except Exception:
                    pass

        # P&L bar chart
        if "unrealized_pl" in pos.columns:
            import plotly.graph_objects as go
            colors = ["green" if v >= 0 else "red" for v in pos["unrealized_pl"]]
            fig = go.Figure(go.Bar(
                x=pos["ticker"],
                y=pos["unrealized_pl"],
                marker_color=colors,
                text=[f"${v:+,.0f}" for v in pos["unrealized_pl"]],
                textposition="outside",
            ))
            fig.update_layout(
                title="Unrealized P&L per Position",
                yaxis_title="P&L ($)",
                height=320,
                margin=dict(t=40, b=20),
            )
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No open positions.")

    # ── Sector Exposure ───────────────────────────────────────────
    if positions is not None and not positions.empty and "market_value" in positions.columns:
        st.divider()
        st.subheader("Sector Exposure")
        import plotly.graph_objects as go
        sector_values: dict[str, float] = {}
        for _, p in positions.iterrows():
            sector = _SECTOR_MAP.get(str(p["ticker"]), "Other")
            sector_values[sector] = sector_values.get(sector, 0.0) + float(p["market_value"])

        if sector_values:
            fig_sec = go.Figure(go.Pie(
                labels=list(sector_values.keys()),
                values=list(sector_values.values()),
                hole=0.45,
                textinfo="label+percent",
                marker=dict(line=dict(color="#1e1e1e", width=1)),
            ))
            fig_sec.update_layout(
                title="Portfolio by Sector",
                height=320,
                margin=dict(t=40, b=20),
                showlegend=False,
            )
            st.plotly_chart(fig_sec, use_container_width=True)

    # ── Upcoming Earnings ─────────────────────────────────────────
    if positions is not None and not positions.empty:
        st.divider()
        st.subheader("Upcoming Earnings")
        st.caption("Earnings dates for current holdings — high volatility events, consider reducing size beforehand.")

        @st.cache_data(ttl=3600)
        def _load_earnings_for_positions(tickers_tuple: tuple) -> list[dict]:
            try:
                from src.ingestion.news_service import NewsService
                svc  = NewsService()
                rows = []
                for ticker in tickers_tuple:
                    ctx = svc.get_earnings_context(ticker)
                    if ctx.get("upcoming_date"):
                        rows.append({
                            "Ticker":        ticker,
                            "Earnings Date": ctx["upcoming_date"],
                            "Days Away":     ctx.get("days_until_earnings", "?"),
                            "Last Result":   ctx.get("beat_miss") or "—",
                            "Last Surprise": (
                                f"{ctx['last_eps_surprise_pct']:+.1f}%"
                                if ctx.get("last_eps_surprise_pct") is not None else "—"
                            ),
                            "Consec. Beats": ctx.get("consecutive_beats", 0),
                        })
                return rows
            except Exception:
                return []

        tickers_tuple = tuple(sorted(positions["ticker"].tolist()))
        with st.spinner("Fetching earnings calendar…"):
            earnings_rows = _load_earnings_for_positions(tickers_tuple)

        if earnings_rows:
            edf = pd.DataFrame(earnings_rows).sort_values("Days Away")
            st.dataframe(edf.reset_index(drop=True), use_container_width=True, hide_index=True)
            for er in earnings_rows:
                days = er["Days Away"]
                if isinstance(days, int) and days <= 3:
                    st.warning(f"⚠️ **{er['Ticker']}** reports in **{days} day(s)** — elevated volatility risk.")
        else:
            st.info("No upcoming earnings in the next 30 days for current holdings.")

    st.divider()

    # ── Risk Exposure Summary ──────────────────────────────────────
    st.subheader("Risk Exposure")
    from src.config import get_config
    cfg = get_config()

    if positions is not None and not positions.empty and acct:
        total_value = acct["portfolio_value"]
        num_positions = len(positions)
        max_positions = cfg.effective_risk.max_open_positions

        # Position count
        r1, r2, r3 = st.columns(3)
        r1.metric(f"Open Positions", f"{num_positions} / {max_positions}",
                  help=f"Using {num_positions} of {max_positions} allowed slots")

        # Largest position %
        if "market_value" in positions.columns and total_value > 0:
            largest_pct = positions["market_value"].max() / total_value
            r2.metric("Largest Position", f"{largest_pct:.1%}",
                      delta=f"{'⚠️ Near limit' if largest_pct > cfg.effective_risk.max_position_pct * 0.8 else '✅ OK'}",
                      help=f"Limit: {cfg.effective_risk.max_position_pct:.0%}")

        # Portfolio concentration
        if "market_value" in positions.columns and total_value > 0:
            invested_pct = positions["market_value"].sum() / total_value
            r3.metric("Total Invested", f"{invested_pct:.1%}",
                      help="Percentage of portfolio in open positions vs cash")
    else:
        st.info("No positions — 100% cash.")

    st.divider()

    # ── Closed trades from audit ───────────────────────────────────
    st.subheader("Closed Trades")
    audit = _load_audit(days_back=90)

    submitted = audit[audit["status"] == "submitted"] if not audit.empty and "status" in audit.columns else pd.DataFrame()

    if submitted.empty:
        st.info("No closed trades yet.")
    else:
        # Summary metrics
        total_trades = len(submitted)
        m1, m2, m3 = st.columns(3)
        m1.metric("Orders submitted", total_trades)

        if "pnl_pct" in submitted.columns and not submitted["pnl_pct"].isna().all():
            winners  = (submitted["pnl_pct"] > 0).sum()
            win_rate = winners / total_trades
            m2.metric("Win rate", f"{win_rate:.1%}")
            m3.metric("Winners / Losers", f"{winners} / {total_trades - winners}")
        else:
            m2.metric("Strategies", submitted["strategy"].nunique() if "strategy" in submitted.columns else "—")
            m3.metric("Tickers traded", submitted["ticker"].nunique() if "ticker" in submitted.columns else "—")

        # Table
        display_cols = [c for c in [
            "timestamp_submitted", "ticker", "direction", "strategy",
            "qty", "entry_price", "position_size_usd", "confidence",
            "stop_loss_price", "order_id",
        ] if c in submitted.columns]
        st.dataframe(submitted[display_cols].reset_index(drop=True), use_container_width=True, height=300)

    st.divider()

    # ── Realized P&L per ticker ────────────────────────────────────
    st.subheader("Realized P&L per Stock")
    st.caption("Computed from filled Alpaca orders — BUY cost vs SELL proceeds per ticker.")

    if orders_df is not None and not orders_df.empty:
        import plotly.graph_objects as go

        realized_rows = []
        for ticker, grp in orders_df.groupby("ticker"):
            buys  = grp[grp["side"] == "buy"]
            sells = grp[grp["side"] == "sell"]
            total_bought  = (buys["qty"]  * buys["avg_price"]).sum()
            total_sold    = (sells["qty"] * sells["avg_price"]).sum()
            qty_bought    = buys["qty"].sum()
            qty_sold      = sells["qty"].sum()

            if qty_sold > 0 and qty_bought > 0:
                avg_buy_price = total_bought / qty_bought
                realized_pnl  = total_sold - (qty_sold * avg_buy_price)
                realized_pct  = realized_pnl / (qty_sold * avg_buy_price) if qty_sold > 0 else 0
                realized_rows.append({
                    "Ticker":          ticker,
                    "Shares Bought":   round(qty_bought, 2),
                    "Avg Buy $":       round(avg_buy_price, 2),
                    "Shares Sold":     round(qty_sold, 2),
                    "Proceeds $":      round(total_sold, 2),
                    "Realized P&L $":  round(realized_pnl, 2),
                    "Realized P&L %":  f"{realized_pct:+.2%}",
                    "Result":          "✅ Profit" if realized_pnl >= 0 else "🔴 Loss",
                })

        if realized_rows:
            pnl_df = pd.DataFrame(realized_rows).sort_values("Realized P&L $", ascending=False)
            st.dataframe(pnl_df.reset_index(drop=True), use_container_width=True)

            # Bar chart
            colors = ["green" if v >= 0 else "red" for v in pnl_df["Realized P&L $"]]
            fig_pnl = go.Figure(go.Bar(
                x=pnl_df["Ticker"],
                y=pnl_df["Realized P&L $"],
                marker_color=colors,
                text=[f"${v:+,.0f}" for v in pnl_df["Realized P&L $"]],
                textposition="outside",
            ))
            fig_pnl.update_layout(
                title="Realized P&L per Stock",
                yaxis_title="P&L ($)",
                height=320,
                margin=dict(t=40, b=20),
            )
            st.plotly_chart(fig_pnl, use_container_width=True)
        else:
            st.info("No closed round-trip trades yet (need both a BUY and a SELL for the same ticker).")
    else:
        st.info("No order history available from Alpaca.")


# ── Page: Monitor ─────────────────────────────────────────────────────────────

def page_monitor() -> None:
    st.header("Strategy Monitor")

    monitor = _get_monitor()
    audit   = _load_audit(days_back=90)

    # Load historical trades into monitor
    if not audit.empty:
        required = {"strategy", "ticker", "pnl_pct", "won"}
        if required.issubset(audit.columns):
            monitor.record_trades_from_df(audit)

    # Run drift check
    report: DriftReport = monitor.check_drift()

    # Status banner
    if report.any_paused:
        st.error(f"PAUSED strategies: {', '.join(report.paused_strategies)}")
    elif report.has_alerts:
        st.warning(f"{len(report.alerts)} drift alert(s) detected")
    else:
        st.success("All strategies nominal — no drift detected")

    st.caption(f"Last checked: {report.checked_at.strftime('%Y-%m-%d %H:%M UTC')}")
    st.divider()

    # Alerts table
    if report.alerts:
        st.subheader("Drift Alerts")
        alert_rows = [
            {
                "Severity": a.severity,
                "Strategy": a.strategy,
                "Type":     a.alert_type,
                "Message":  a.message,
                "Time":     a.triggered_at.strftime("%Y-%m-%d %H:%M"),
            }
            for a in report.alerts
        ]
        alert_df = pd.DataFrame(alert_rows)
        st.dataframe(alert_df, use_container_width=True)
        st.divider()

    # Strategy metrics
    st.subheader("Strategy Health")
    metrics = report.strategy_metrics

    if not metrics:
        st.info("Not enough trade data yet (need ≥ 5 trades per strategy).")
        cfg = get_config()
        st.caption("Strategies being tracked: momentum, trend_following, volatility_breakout")
        return

    for m in metrics:
        with st.expander(f"{m.strategy}  |  {m.trade_count} trades", expanded=True):
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Win Rate",    f"{m.live_win_rate:.1%}",
                      delta=f"{m.live_win_rate - m.baseline_win_rate:+.1%} vs baseline")
            c2.metric("Sharpe",      _fmt_num(m.live_sharpe))
            c3.metric("Max Drawdown", _fmt_pct(m.live_drawdown))
            c4.metric("Total Return", _fmt_pct(m.live_return))
            c5.metric("Paused",      "YES" if monitor.is_paused(m.strategy) else "NO")


# ── Page: Audit Log ───────────────────────────────────────────────────────────

def page_audit() -> None:
    st.header("Audit Log")

    days = st.slider("Look-back (days)", min_value=7, max_value=365, value=30)
    df   = _load_audit(days_back=days)

    if df.empty:
        st.info("No audit records found.")
        return

    st.caption(f"{len(df)} trade record(s)")

    # Filters
    col1, col2 = st.columns(2)
    with col1:
        tickers = ["All"] + sorted(df["ticker"].unique().tolist()) if "ticker" in df.columns else ["All"]
        ticker_filter = st.selectbox("Ticker", tickers, key="audit_ticker")
    with col2:
        strategies = ["All"] + sorted(s for s in df["strategy"].unique().tolist() if s and str(s) != "nan") if "strategy" in df.columns else ["All"]
        strategy_filter = st.selectbox("Strategy", strategies, key="audit_strat")

    filtered = df.copy()
    if ticker_filter   != "All" and "ticker"   in filtered.columns:
        filtered = filtered[filtered["ticker"]   == ticker_filter]
    if strategy_filter != "All" and "strategy" in filtered.columns:
        filtered = filtered[filtered["strategy"] == strategy_filter]

    display_cols = [c for c in [
        "timestamp_submitted", "ticker", "direction", "strategy",
        "confidence", "entry_price", "position_size_usd",
        "stop_loss_price", "pnl_pct", "won", "approved",
    ] if c in filtered.columns]

    st.dataframe(
        filtered[display_cols].reset_index(drop=True),
        use_container_width=True,
        height=500,
    )

    # ── Trade Explainer ───────────────────────────────────────────
    if not filtered.empty and "ticker" in filtered.columns:
        st.subheader("🔍 Trade Explainer")
        st.caption("Select a trade to see why the system made that decision.")

        trade_labels = []
        for i, row in filtered.head(50).iterrows():
            ts = str(row.get("timestamp_submitted", ""))[:16]
            ticker = row.get("ticker", "?")
            direction = row.get("direction", "?")
            conf = row.get("confidence", 0)
            trade_labels.append(f"{ts} | {ticker} {direction} (conf={conf:.2f})")

        selected_idx = st.selectbox("Select trade", range(len(trade_labels)),
                                     format_func=lambda i: trade_labels[i],
                                     key="trade_explainer")

        if selected_idx is not None:
            trade = filtered.iloc[selected_idx]
            with st.expander(f"Explain: {trade.get('ticker', '?')} {trade.get('direction', '?')}", expanded=True):
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Ticker", trade.get("ticker", "—"))
                c2.metric("Direction", trade.get("direction", "—"))
                c3.metric("Strategy", trade.get("strategy", "—"))
                c4.metric("Confidence", f"{trade.get('confidence', 0):.2%}")

                c5, c6, c7, c8 = st.columns(4)
                c5.metric("Entry Price", f"${trade.get('entry_price', 0):,.2f}")
                c6.metric("Position Size", f"${trade.get('position_size_usd', 0):,.2f}")
                c7.metric("Stop Loss", f"${trade.get('stop_loss_price', 0):,.2f}")
                c8.metric("Status", trade.get("status", "—"))

                # Explain the decision
                approved = trade.get("approved", True)
                if approved:
                    st.success("✅ **APPROVED** — passed all risk checks")
                    st.markdown(f"""
                    **Why this trade was taken:**
                    - Strategy **{trade.get('strategy', '?')}** detected a **{trade.get('direction', '?')}** pattern
                    - Confidence **{trade.get('confidence', 0):.2%}** exceeded the 60% minimum
                    - Position sized at **${trade.get('position_size_usd', 0):,.2f}** (within 5% limit)
                    - Stop loss set at **${trade.get('stop_loss_price', 0):,.2f}** to cap downside
                    """)
                else:
                    reason = trade.get("block_reason", "Unknown")
                    st.error(f"🚫 **BLOCKED** — {reason}")

                # Show price chart if widget available
                try:
                    from dashboard.widgets.price_chart import render_price_chart
                    render_price_chart(trade.get("ticker", ""), period="1mo",
                                       show_controls=False, height=300,
                                       key_prefix=f"audit_chart_{selected_idx}_")
                except Exception:
                    pass

    # Download button
    csv = filtered.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download CSV",
        data=csv,
        file_name=f"audit_{date.today().isoformat()}.csv",
        mime="text/csv",
    )


# ── Page: Live Trading ────────────────────────────────────────────────────────

def page_live_trading() -> None:
    st.header("Live Trading")

    cfg = reload_config()
    is_live = cfg.is_live

    # Mode banner
    if is_live:
        st.error("🔴 System is currently in **LIVE** mode — real money is being traded.")
    else:
        st.warning("🟡 System is in **PAPER** mode. Complete the pre-flight checklist to go live.")

    st.divider()

    # ── Pre-flight checklist ──────────────────────────────────────
    st.subheader("Pre-flight Checklist")
    st.caption("All checks must pass before going live.")

    try:
        from src.ingestion.alpaca_client import AlpacaClient
        from src.storage.s3_sync import S3Sync
        trader = LiveTrader(alpaca_client=AlpacaClient(), s3_sync=S3Sync())
    except Exception:
        trader = LiveTrader()

    with st.spinner("Running pre-flight checks..."):
        report = trader.run_preflight()

    for check in report.checks:
        col_icon, col_name, col_msg = st.columns([0.5, 2, 5])
        with col_icon:
            st.write("✅" if check.passed else "❌")
        with col_name:
            st.write(f"**{check.name}**")
        with col_msg:
            st.write(check.message)

    st.divider()

    passed = sum(1 for c in report.checks if c.passed)
    total  = len(report.checks)

    if report.all_passed:
        st.success(f"All {total}/{total} checks passed — system is ready to go live.")
    else:
        st.error(f"{total - passed} of {total} checks failed — resolve issues before going live.")

    st.divider()

    # ── Go-Live section ───────────────────────────────────────────
    st.subheader("Go Live")

    if is_live:
        st.info("Already in live mode.")
    elif not actions_allowed():
        render_readonly_banner("Going live")
    else:
        st.markdown(
            "> **Warning:** Going live submits real orders with real money.  \n"
            "> Set `trading.mode: live` in `config.yaml` first, then click below."
        )

        col_btn, col_help = st.columns([1, 3])
        with col_btn:
            go_live_clicked = st.button(
                "Go Live",
                type="primary",
                disabled=not report.all_passed,
            )
        with col_help:
            if not report.all_passed:
                st.caption("Button disabled until all pre-flight checks pass.")

        if go_live_clicked:
            try:
                trader.go_live()
                st.success("Live trading activated. Monitor positions closely.")
                st.balloons()
            except RuntimeError as e:
                st.error(str(e))

    st.divider()

    # ── Kill Switch ───────────────────────────────────────────────
    st.subheader("Emergency Kill Switch")
    st.markdown(
        "> Cancels **all open orders** and **closes all positions** at market price.  \n"
        "> Use only in emergencies."
    )

    if not actions_allowed():
        render_readonly_banner("The kill switch")
        st.caption(
            "To close positions from a read-only copy, use the Alpaca dashboard "
            "or run the kill switch on the server."
        )
        st.divider()
        _render_config_snapshot(cfg)
        return

    if "kill_switch_confirm" not in st.session_state:
        st.session_state["kill_switch_confirm"] = False

    if not st.session_state["kill_switch_confirm"]:
        if st.button("Activate Kill Switch", type="secondary"):
            st.session_state["kill_switch_confirm"] = True
            st.rerun()
    else:
        st.error("Are you sure? This will close ALL positions at market price.")
        col_yes, col_no = st.columns(2)
        with col_yes:
            if st.button("YES — Close Everything", type="primary"):
                try:
                    from src.ingestion.alpaca_client import AlpacaClient
                    AlpacaClient().close_all_positions()
                    st.success("Kill switch activated — all positions closed.")
                    st.session_state["kill_switch_confirm"] = False
                except Exception as e:
                    st.error(f"Kill switch failed: {e}")
        with col_no:
            if st.button("Cancel"):
                st.session_state["kill_switch_confirm"] = False
                st.rerun()

    st.divider()

    _render_config_snapshot(cfg)


def _render_config_snapshot(cfg) -> None:
    """The risk settings actually in force — live_risk in live mode."""
    st.subheader("Current Config")
    st.caption(
        f"Risk limits in force: `{'live_risk' if cfg.is_live else 'risk'}` "
        f"({'live' if cfg.is_live else 'paper'} mode)."
    )
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Mode",            cfg.trading.mode.upper())
    col2.metric("Max position",    f"{cfg.effective_risk.max_position_pct:.0%}")
    col3.metric("Min confidence",  f"{cfg.effective_risk.min_confidence:.0%}")
    col4.metric("Stop loss",       f"{cfg.effective_risk.stop_loss_pct:.0%}")
    col5, col6, col7, col8 = st.columns(4)
    col5.metric("Max positions",   cfg.effective_risk.max_open_positions)
    col6.metric("Circuit breaker", f"{cfg.effective_risk.daily_loss_limit:.0%} daily loss")
    col7.metric("Kill switch",     f"{cfg.effective_risk.max_drawdown_pct:.0%} drawdown")
    col8.metric("S3 sync",         "ON" if cfg.data.sync_to_s3 else "OFF")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    page = _sidebar()
    section = _section_picker(page)

    target = target_for(page, section)
    if target is None:
        # A page or section that no longer exists: say so rather than render a
        # blank screen, and leave the sidebar to get them out of it.
        st.warning(f"“{section or page}” is no longer a page. Pick one on the left.")
        return

    if section and len(sections(page)) > 1:
        st.caption(f"{page} › {section}")
    _render_section(target)


if __name__ == "__main__":
    main()
