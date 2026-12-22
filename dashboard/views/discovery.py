"""
dashboard/pages/discovery.py — Dynamic Universe Discovery page.
Shows trending tickers, allows approval/ignore, displays approved universe.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Ensure project root is on path
_ROOT = Path(__file__).parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from dashboard.permissions import actions_allowed, render_readonly_banner


@st.cache_data(ttl=300, show_spinner=False)
def _explain_signal(ticker: str) -> dict:
    """Run full signal pipeline and return explanation data."""
    try:
        from src.ingestion.storage import ParquetStore
        from src.ingestion.alpaca_client import AlpacaClient
        from src.signals.signal_detector import SignalDetector
        from src.signals.confidence_scorer import ConfidenceScorer
        from src.features.feature_engine import FeatureEngine
        from src.config import get_config

        cfg = get_config()
        store = ParquetStore(cfg.data.storage_path)

        # Get data
        df = store.load_ohlcv(ticker)
        if df.empty or len(df) < 50:
            df = AlpacaClient().get_recent_bars(ticker, days=90)
        if df.empty or len(df) < 50:
            return {"error": f"Not enough data ({len(df)} bars, need 50+)"}

        # Compute features
        engine = FeatureEngine()
        df_feat = engine.compute_all(df, ticker)
        features = engine.get_latest_features(df_feat)

        # Run strategies
        detector = SignalDetector()
        signals = detector.detect(ticker, df_feat)

        # Score actionable signals
        scorer = ConfidenceScorer()
        actionable = [s for s in signals if s.direction != "HOLD"]
        scored = scorer.score_all(actionable, ticker) if actionable else []

        return {
            "features": features,
            "signals": signals,
            "scored": scored,
            "bars": len(df),
            "price": float(df_feat["close"].iloc[-1]),
        }
    except Exception as e:
        from loguru import logger
        logger.error(f"[Discovery] _explain_signal failed for {ticker}: {e}")
        return {"error": str(e)}


def _render_signal_explanation(ticker: str) -> None:
    """Render the explain section for a ticker."""
    from dashboard.widgets.price_chart import render_price_chart

    # ── Price chart first
    render_price_chart(ticker, period="3mo", show_controls=True, key_prefix=f"explain_{ticker}_")

    data = _explain_signal(ticker)

    if "error" in data:
        st.warning(f"Cannot explain: {data['error']}")
        return

    features = data["features"]
    signals = data["signals"]
    scored = data["scored"]
    price = data["price"]

    # ── Step 1: Key features
    st.markdown(f"**Step 1: Features** (price: ${price:.2f}, {data['bars']} bars)")
    feat_cols = st.columns(4)
    feat_cols[0].metric("RSI(14)", f"{features.get('rsi_14', 0):.1f}")
    feat_cols[1].metric("ADX", f"{features.get('adx', 0):.1f}")
    feat_cols[2].metric("Vol Ratio", f"{features.get('vol_ratio', 0):.2f}x")
    feat_cols[3].metric("MA Alignment", f"{features.get('ma_alignment', 0):.0f}/3")

    feat_cols2 = st.columns(4)
    feat_cols2[0].metric("Bull Regime", "Yes" if features.get("bull_regime") else "No")
    feat_cols2[1].metric("High Volume", "Yes" if features.get("high_volume") else "No")
    feat_cols2[2].metric("BB Position", f"{features.get('bb_pct', 0):.2f}")
    feat_cols2[3].metric("5d Return", f"{features.get('return_5d', 0):.1%}")

    # ── Step 2: Strategy decisions
    st.markdown("**Step 2: Strategy Decisions**")
    for s in signals:
        icon = "🟢" if s.direction == "BUY" else "🔴" if s.direction == "SELL" else "⚪"
        st.write(f"{icon} **{s.strategy}** → {s.direction} | {s.reason}")

    # ── Step 3: Confidence scoring
    if scored:
        st.markdown("**Step 3: Confidence Scoring**")
        for s in scored:
            base = s.base_confidence
            regime = s.regime_multiplier
            vol = s.volume_multiplier
            sent = s.sentiment_multiplier
            final = s.confidence
            blocked = "🚫 BLOCKED" if s.blocked else "✅ APPROVED"

            st.code(
                f"{s.strategy} ({s.pattern}):\n"
                f"  {base:.3f} (base win rate)\n"
                f"  × {regime:.2f} ({'bull regime' if regime == 1.0 else 'bear/high-vol regime'})\n"
                f"  × {vol:.2f} ({'high volume' if vol > 1.0 else 'low volume'})\n"
                f"  × {sent:.2f} (sentiment)\n"
                f"  = {final:.3f} → {blocked} (threshold: 0.60)",
                language=None,
            )
    else:
        st.markdown("**Step 3: Confidence Scoring**")
        st.write("No actionable signals to score — all strategies returned HOLD.")


def _render_shadow_run() -> None:
    """
    Render the shadow-run scorecard: how each discovery source's recorded picks
    actually performed at 5, 10 and 20 trading days, and against the benchmark.

    Read-only — it never places orders or changes the watchlist. Shows how to
    turn the shadow run on when nothing has been recorded yet.
    """
    st.subheader("Shadow Run — Source Scorecard")

    try:
        from src.config import get_config
        from src.discovery.shadow_report import ShadowReport, HORIZONS

        disc   = get_config().discovery
        on     = bool(getattr(disc, "shadow_log_enabled", False))
        shadow = list(getattr(disc, "shadow_sources", []) or [])

        if on:
            held = ", ".join(shadow) if shadow else "none"
            st.caption(f"Recording every screened pick. Held back from trading: {held}.")
        else:
            st.caption(
                "Not recording. Set discovery.shadow_log_enabled true in config.yaml, "
                "and list sources to hold back in discovery.shadow_sources — e.g. "
                "[\"earnings\", \"strength\"] to try them without trading them."
            )

        report = ShadowReport()
        status = report.status()

        if status["picks"] == 0:
            st.info("No shadow picks recorded yet.")
            return

        c1, c2, c3 = st.columns(3)
        c1.metric("Picks recorded", status["picks"])
        c2.metric("Held back from trading", status["held_back"])
        c3.metric("Scoreable at 20d", status["mature_20d"])
        st.caption(f"Window: {status['first']} → {status['last']}")

        _, summary = report.build(min_picks=1)
        if summary.empty:
            st.info("Nothing scoreable yet — a pick needs about a week of history.")
            return

        cols = ["source", "picks", "held_back", "avg_score"]
        for h in HORIZONS:
            cols += [f"median_{h}", f"win_rate_{h}", f"excess_{h}", f"n_{h}"]
        have = [c for c in cols if c in summary.columns]
        table = summary[have].copy()

        for h in HORIZONS:
            for key, suffix in ((f"median_{h}", "%"), (f"excess_{h}", "%")):
                if key in table.columns:
                    table[key] = table[key].apply(
                        lambda v: f"{v:+.2f}{suffix}" if pd.notna(v) else "—"
                    )
            if f"win_rate_{h}" in table.columns:
                table[f"win_rate_{h}"] = table[f"win_rate_{h}"].apply(
                    lambda v: f"{v * 100:.0f}%" if pd.notna(v) else "—"
                )

        rename = {"source": "Source", "picks": "Picks", "held_back": "Held back",
                  "avg_score": "Avg score"}
        for h in HORIZONS:
            rename[f"median_{h}"]   = f"{h}d median"
            rename[f"win_rate_{h}"] = f"{h}d win"
            rename[f"excess_{h}"]   = f"{h}d vs bench"
            rename[f"n_{h}"]        = f"{h}d n"

        st.dataframe(table.rename(columns=rename), use_container_width=True)
        st.caption(
            "Median = middle forward return at that horizon, win = share of picks "
            "positive, vs bench = median return minus the benchmark over the same "
            "window, n = picks with enough history to score. A source earns trust "
            "on 'vs bench' staying positive across horizons, not on one good week."
        )
    except Exception as exc:
        st.warning(f"Shadow-run report unavailable: {exc}")


def render_discovery_page() -> None:
    """
    Render the Dynamic Universe Discovery dashboard page.
    Displays trending candidates, approval controls, approved universe,
    and scan trigger controls.
    Does NOT call st.set_page_config().
    """
    st.header("Dynamic Universe Discovery")

    from src.discovery.universe_manager import UniverseManager, STATUS_CANDIDATE, STATUS_APPROVED, STATUS_EXPIRED

    manager = UniverseManager()
    stats   = manager.get_stats()

    # ── 1. HEADER METRICS ROW ─────────────────────────────────────────────────
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Candidates (All Time)", stats["total"])
    m2.metric("Currently Watching",          stats["candidate"])
    m3.metric("Approved Tickers",            stats["approved"])
    m4.metric("Expired",                     stats["expired"])

    st.divider()

    # ── 2. TRENDING NOW ───────────────────────────────────────────────────────
    st.subheader("Trending Now")

    candidates_df = manager.get_watchlist(status_filter=STATUS_CANDIDATE)

    if candidates_df.empty:
        st.info("No candidate tickers found. Run a scan to discover trending stocks.")
    else:
        # Rank by discovery score when present (newer rows), else mention spike.
        if "discovery_score" in candidates_df.columns and candidates_df["discovery_score"].notna().any():
            candidates_df = candidates_df.sort_values("discovery_score", ascending=False)
        elif "mention_spike" in candidates_df.columns:
            candidates_df = candidates_df.sort_values("mention_spike", ascending=False)

        # Explain why these are waiting rather than already trading.
        try:
            from src.config import get_config as _get_config
            _disc = _get_config().discovery
            if getattr(_disc, "auto_approve", False):
                st.caption(
                    f"Auto-approval is on with a cutoff of "
                    f"{getattr(_disc, 'auto_approve_min_score', 0.0):.1f}. "
                    "These names scored below it, so they are waiting on you. "
                    "Approving one adds it to the trading universe — its signals "
                    "still have to clear the confidence gate and every risk rule."
                )
            else:
                st.caption("Auto-approval is off — every discovered name waits for you here.")
        except Exception:
            pass

        # ── Compute current signal for each candidate ─────────────────────────
        @st.cache_data(ttl=300, show_spinner=False)
        def _get_signal(ticker: str) -> str:
            """Run signal detector on OHLCV (local Parquet → Alpaca fallback). Returns BUY/SELL/HOLD/NO DATA."""
            try:
                from src.ingestion.storage import ParquetStore
                from src.ingestion.alpaca_client import AlpacaClient
                from src.signals.signal_detector import SignalDetector
                from src.config import get_config
                store = ParquetStore(get_config().data.storage_path)
                df    = store.load_ohlcv(ticker)
                if df.empty or len(df) < 50:
                    # Discovery candidates won't be in local Parquet — fetch live
                    df = AlpacaClient().get_recent_bars(ticker, days=90)
                if df.empty or len(df) < 50:
                    return "NO DATA"
                detector = SignalDetector()
                signals  = detector.detect_actionable(ticker, df)
                if not signals:
                    return "HOLD"
                directions = [s.direction for s in signals if s.direction != "HOLD"]
                if not directions:
                    return "HOLD"
                return "BUY" if "BUY" in directions else directions[0]
            except Exception:
                return "—"

        signal_map = {row["ticker"]: _get_signal(row["ticker"])
                      for _, row in candidates_df.iterrows()}

        _SIGNAL_ICON = {"BUY": "🟢 BUY", "SELL": "🔴 SELL", "HOLD": "⚪ HOLD", "NO DATA": "⬛ NO DATA", "—": "—"}

        # Display table with action buttons
        display_cols = [
            "ticker", "company_name", "sector", "discovery_score", "mention_spike",
            "avg_sentiment", "sources", "latest_price", "market_cap", "added_at",
        ]
        show_cols = [c for c in display_cols if c in candidates_df.columns]

        rename_map = {
            "ticker":        "Ticker",
            "company_name":  "Company",
            "sector":        "Sector",
            "discovery_score": "Score",
            "mention_spike": "Mention Spike",
            "avg_sentiment": "Sentiment",
            "sources":       "Sources",
            "latest_price":  "Price",
            "market_cap":    "Market Cap",
            "added_at":      "Added",
        }
        display_df = candidates_df[show_cols].rename(columns=rename_map)

        # Inject signal column right after Ticker
        display_df.insert(1, "Signal", display_df["Ticker"].map(
            lambda t: _SIGNAL_ICON.get(signal_map.get(t, "—"), "—")
        ))

        # Format numeric columns
        if "Score" in display_df.columns:
            display_df["Score"] = display_df["Score"].apply(
                lambda v: f"{v:.1f}" if pd.notna(v) else "—"
            )
        if "Mention Spike" in display_df.columns:
            display_df["Mention Spike"] = display_df["Mention Spike"].apply(
                lambda v: f"{v:.1f}x" if pd.notna(v) else "—"
            )
        if "Sentiment" in display_df.columns:
            display_df["Sentiment"] = display_df["Sentiment"].apply(
                lambda v: f"{v:+.2f}" if pd.notna(v) else "—"
            )
        if "Price" in display_df.columns:
            display_df["Price"] = display_df["Price"].apply(
                lambda v: f"${v:,.2f}" if pd.notna(v) and v > 0 else "—"
            )
        if "Market Cap" in display_df.columns:
            display_df["Market Cap"] = display_df["Market Cap"].apply(
                lambda v: f"${v / 1e9:.1f}B" if pd.notna(v) and v >= 1e9
                else (f"${v / 1e6:.0f}M" if pd.notna(v) and v > 0 else "—")
            )
        if "Added" in display_df.columns:
            display_df["Added"] = pd.to_datetime(display_df["Added"]).dt.strftime("%Y-%m-%d %H:%M")

        st.caption("🟢 BUY / 🔴 SELL = signal detected on local data  |  ⚪ HOLD = no pattern  |  ⬛ NO DATA = fetch OHLCV first")
        st.dataframe(display_df.reset_index(drop=True), use_container_width=True)

        # Approve / Ignore buttons per ticker
        _can_act = actions_allowed()
        if _can_act:
            st.caption("Approve or ignore each candidate:")
        else:
            render_readonly_banner("Approving or ignoring candidates", compact=True)
        for _, row in candidates_df.iterrows():
            ticker = row["ticker"]
            sig    = signal_map.get(ticker, "—")
            if _can_act:
                col_ticker, col_approve, col_ignore = st.columns([2, 1, 1])
            else:
                col_ticker = st.container()
            with col_ticker:
                spike    = row.get("mention_spike", 0)
                sig_icon = _SIGNAL_ICON.get(sig, "—")
                st.write(f"**{ticker}** {sig_icon} — {row.get('company_name', '')} ({spike:.1f}x spike)")
            if _can_act:
                with col_approve:
                    if st.button("Approve", key=f"approve_{ticker}"):
                        manager.approve(ticker)
                        st.toast(f"{ticker} approved for trading universe!", icon="✅")
                        st.rerun()
                with col_ignore:
                    if st.button("Ignore", key=f"ignore_{ticker}"):
                        manager.ignore(ticker)
                        st.toast(f"{ticker} ignored.", icon="🚫")
                        st.rerun()

            # ── Explain section ───────────────────────────────────────
            with st.expander(f"🔍 Explain {ticker} signal", expanded=False):
                _render_signal_explanation(ticker)

    st.divider()

    # ── 3. APPROVED UNIVERSE ──────────────────────────────────────────────────
    st.subheader("Approved Universe")

    approved_df = manager.get_watchlist(status_filter=STATUS_APPROVED)

    if approved_df.empty:
        st.info("No tickers approved yet.")
    else:
        disp_cols = ["ticker", "company_name", "sector", "approved_at", "mention_spike", "market_cap"]
        show_cols = [c for c in disp_cols if c in approved_df.columns]

        approved_display = approved_df[show_cols].rename(columns={
            "ticker":        "Ticker",
            "company_name":  "Company",
            "sector":        "Sector",
            "approved_at":   "Approved At",
            "mention_spike": "Mention Spike",
            "market_cap":    "Market Cap",
        })

        if "Approved At" in approved_display.columns:
            approved_display["Approved At"] = pd.to_datetime(
                approved_display["Approved At"]
            ).dt.strftime("%Y-%m-%d %H:%M")
        if "Mention Spike" in approved_display.columns:
            approved_display["Mention Spike"] = approved_display["Mention Spike"].apply(
                lambda v: f"{v:.1f}x" if pd.notna(v) else "—"
            )
        if "Market Cap" in approved_display.columns:
            approved_display["Market Cap"] = approved_display["Market Cap"].apply(
                lambda v: f"${v / 1e9:.1f}B" if pd.notna(v) and v >= 1e9
                else (f"${v / 1e6:.0f}M" if pd.notna(v) and v > 0 else "—")
            )

        st.dataframe(approved_display.reset_index(drop=True), use_container_width=True)

        # Remove (set to IGNORED) button per approved ticker
        if not actions_allowed():
            render_readonly_banner("Removing an approved ticker", compact=True)
        else:
            st.caption("Remove ticker from approved universe:")
            for _, row in approved_df.iterrows():
                ticker = row["ticker"]
                col_t, col_remove = st.columns([3, 1])
                with col_t:
                    st.write(f"**{ticker}** — {row.get('company_name', '')}")
                with col_remove:
                    if st.button("Remove", key=f"remove_{ticker}"):
                        manager.ignore(ticker)
                        st.toast(f"{ticker} removed from approved universe.")
                        st.rerun()

    st.divider()

    # ── 4. RECENTLY EXPIRED ───────────────────────────────────────────────────
    with st.expander("Recently Expired Candidates"):
        expired_df = manager.get_watchlist(status_filter=STATUS_EXPIRED)

        if expired_df.empty:
            st.caption("No expired candidates.")
        else:
            # Show last 10
            exp_show = expired_df.sort_values("added_at", ascending=False).head(10)
            disp_cols = ["ticker", "company_name", "added_at", "mention_spike"]
            show_cols = [c for c in disp_cols if c in exp_show.columns]
            exp_display = exp_show[show_cols].rename(columns={
                "ticker":        "Ticker",
                "company_name":  "Company",
                "added_at":      "Added At",
                "mention_spike": "Mention Spike",
            })
            if "Added At" in exp_display.columns:
                exp_display["Added At"] = pd.to_datetime(
                    exp_display["Added At"]
                ).dt.strftime("%Y-%m-%d")
            if "Mention Spike" in exp_display.columns:
                exp_display["Mention Spike"] = exp_display["Mention Spike"].apply(
                    lambda v: f"{v:.1f}x" if pd.notna(v) else "—"
                )
            st.dataframe(exp_display.reset_index(drop=True), use_container_width=True)

    st.divider()

    # ── 5. SHADOW RUN SCORECARD ───────────────────────────────────────────────
    _render_shadow_run()

    st.divider()

    # ── 6. SCAN CONTROLS ──────────────────────────────────────────────────────
    st.subheader("Scan Controls")
    st.caption("Manually trigger a discovery scan to find new trending tickers.")

    # A scan writes the watchlist and, with auto-approval on, can add a ticker
    # to the trading universe on its own — so it is an action, not a view.
    if not actions_allowed():
        render_readonly_banner("Running a scan", compact=True)
    elif st.button("Run Scan Now", type="primary"):
        from src.discovery.trend_scanner import TrendScanner
        from src.discovery.stock_screener import StockScreener

        scanner  = TrendScanner()
        screener = StockScreener()
        manager2 = UniverseManager()

        try:
            with st.spinner("Scanning news..."):
                news_results   = scanner._scan_news_velocity()

            with st.spinner("Scanning Reddit (ApeWisdom)..."):
                reddit_results = scanner._scan_apewisdom()

            # Deduplicate and merge (same logic as scanner.scan())
            with st.spinner("Screening candidates..."):
                candidates = scanner.scan()
                screened   = screener.screen(candidates)
                passed     = [s for s in screened if s.passed]
                manager2.add_candidates(passed)

            # Name the stocks and the reason each one was or was not added.
            # "3 passed, 0 new" on its own says nothing about which stocks, or
            # whether anything was bought — a scan never buys.
            from src.discovery.scan_report import build_scan_report
            report = build_scan_report(
                trending=len(candidates),
                passed=[s.ticker for s in passed],
                outcome=manager2.last_outcome,
                in_universe=[],
            )

            # ── Per-source breakdown ───────────────────────────────
            st.markdown("**Scan Results:**")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("News mentions",    len(news_results),
                      help="Tickers with a spike in Finnhub news mentions (48h vs 30d avg)")
            c2.metric("Reddit mentions",  len(reddit_results),
                      help="Tickers trending on WSB / investing / stocks subreddits")
            c3.metric("Passed screening", len(passed),
                      help="Big enough, liquid enough, priced in range and tradeable at "
                           "the broker. Passing is not a buy signal.")
            c4.metric("Newly on watchlist", len(report.newly_watched),
                      help="Stocks this scan put on the watchlist. They are only being "
                           "watched — no shares were bought.")

            if len(news_results) == 0:
                st.warning("News scan: 0 results — Finnhub returned no articles with ticker spikes "
                           "above the 3x threshold, or API returned empty.")
            if len(reddit_results) == 0:
                st.warning("ApeWisdom scan: 0 results — API may be unreachable or no tickers met the spike threshold.")

            if candidates and not passed:
                # Show why each candidate failed screening
                st.markdown("**Why candidates failed screening:**")
                failed = [s for s in screened if not s.passed]
                for s in failed[:10]:
                    st.caption(f"❌ **{s.ticker}**: {', '.join(s.fail_reasons)}")

            if report.newly_watched:
                # Two spaces before the newline, or markdown runs the lines
                # together into one paragraph.
                st.success(report.alert.replace("\n", "  \n"))
            elif passed:
                st.info(
                    "Nothing new to add. Every stock that passed screening is already "
                    "accounted for:\n\n" + report.not_added_lines()
                )
            else:
                st.info("No stock passed screening this scan, so nothing was added.")
            st.caption("A scan only picks stocks to watch. It never buys or sells.")

        except Exception as e:
            st.error(f"Scan failed: {e}")

        st.rerun()
