"""
dashboard/views/missed_trades.py — What the bot turned down, and how it went.

The account shows what the bot did. This page shows what it declined: signals
just under the confidence floor, signals a gate stopped, discovery picks being
trialled, and the comparison watchlist. Each one carries the price it was
declined at, so the page can say what happened next — per gate, how many of its
blocked picks went up and how many went down.

Read-only. It places nothing and changes nothing; there is no control on this
page that does, so it needs no actions gate.

No stand-in figures: a pick too recent to measure reads "too recent", a price
read that failed says so with the reason. A 0% where the answer is unknown
would read as "it went nowhere", which is a different and wrong answer.
"""
from __future__ import annotations

from typing import Optional

import pandas as pd
import streamlit as st

# Spelled out rather than imported from src: this module is imported by the
# dashboard, and Streamlit Cloud has been seen serving new dashboard files
# against an older src held in memory.
_HORIZON_CHOICES = (1, 3, 5, 10)


def _analysis_config():
    """
    The config's `analysis` section, or None when this process has an older one.

    Streamlit Cloud serves new dashboard files against the `src` modules the
    container already holds, and a module it has never loaded — such as
    `src.monitoring.near_miss_log` — is read from disk regardless. New page plus
    old `src.config` is therefore a real state, and in it `get_config()` returns
    an AppConfig with no `analysis` attribute at all. Reading it directly took
    the whole page down with an AttributeError the moment this section shipped.

    Returns:
        The analysis config, or None. Callers use getattr with their own
        default, so the page degrades rather than failing.
    """
    from src.config import get_config
    return getattr(get_config(), "analysis", None)


def _load_near_miss() -> tuple[pd.DataFrame, Optional[str]]:
    """
    Load the near-miss log.

    Returns:
        (frame, error). The error says what failed, in the reader's words, and
        is None when the read succeeded — including when it succeeded and found
        nothing, which is a different thing from failing.
    """
    try:
        from src.monitoring.near_miss_log import NearMissLog
        return NearMissLog().load_all(), None
    except Exception as exc:
        return pd.DataFrame(), f"{type(exc).__name__}: {exc}"


def _load_shadow_rows() -> tuple[pd.DataFrame, Optional[str]]:
    """
    Load held-back discovery picks in the near-miss shape.

    Returns:
        (frame, error), the same contract as _load_near_miss.
    """
    try:
        from src.discovery.shadow_log import ShadowLog
        from src.monitoring.missed_trades import shadow_picks_as_rows
        return shadow_picks_as_rows(ShadowLog().load_all()), None
    except Exception as exc:
        return pd.DataFrame(), f"{type(exc).__name__}: {exc}"


def _price_lookup_factory(failures: list[str]):
    """
    Build the price lookup the scorer calls, recording what it could not read.

    Args:
        failures: Appended to, one plain sentence per ticker that failed.

    Returns:
        A function from ticker to its closes, or None.
    """
    from src.config import get_config
    from src.ingestion.storage import ParquetStore

    store = ParquetStore(get_config().data.storage_path)

    def lookup(ticker: str):
        try:
            df = store.load_ohlcv(ticker)
            if df is None or df.empty:
                failures.append(f"{ticker}: no stored price history")
                return None
            frame = df.set_index("timestamp") if "timestamp" in df.columns else df
            return frame["close"]
        except Exception as exc:
            failures.append(f"{ticker}: {type(exc).__name__}: {exc}")
            return None

    return lookup


def pick_rows(picks: list, horizon: int) -> list[dict]:
    """
    Shape scored picks for the table.

    Streamlit-free so the numbers can be tested without a runtime.

    Args:
        picks: ScoredPick objects.
        horizon: Which horizon to show.

    Returns:
        One dict per pick, newest first, with None wherever a figure is unknown.
    """
    rows = []
    for p in picks:
        h = p.at(horizon)
        rows.append({
            "Date":          p.pick_date,
            "Stock":         p.ticker,
            "What stopped it": p.gate,
            "Buy or sell":   p.direction or "—",
            "Score":         _confidence_of(p),
            "Price then":    p.price_at_pick,
            f"Move after {horizon} days": None if h is None else h.return_pct,
            "The market":    None if h is None else h.benchmark_pct,
            "Better by":     None if h is None else h.excess_pct,
            "Would have":    _outcome_words(p),
            "Not measured":  (h.error if h is not None and h.error else p.error) or "",
        })
    rows.sort(key=lambda r: r["Date"], reverse=True)
    return rows


_NUMERIC_COLUMNS = ("Score", "Price then", "Move after", "The market", "Better by")


def pick_table(rows: list[dict]) -> pd.DataFrame:
    """
    The picks as a frame Streamlit renders without inventing words.

    `pick_rows` puts None wherever a figure is unknown, which is right. But a
    column whose every value is None lands in the frame as dtype object, and
    Streamlit prints the literal "None" in each cell — which reads as a value,
    and next to "no price history" read as a failure. Forcing the figure
    columns to float turns None into NaN, which renders as an empty cell: the
    honest display of "not known", with the reason in its own column.

    Args:
        rows: What pick_rows returned.

    Returns:
        A DataFrame with every figure column numeric. Empty in, empty out.
    """
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    for column in frame.columns:
        if str(column).startswith(_NUMERIC_COLUMNS):
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def _confidence_of(pick) -> Optional[float]:
    """
    The score a pick got, or None when it was never scored.

    A watchlist name and a discovery pick are not scored at all, and showing
    them as 0.000 would read as "it scored nothing" rather than "it was never
    in the running".

    Args:
        pick: A ScoredPick.

    Returns:
        The confidence rounded to three places, or None.
    """
    value = getattr(pick, "confidence", None)
    if value is None:
        return None
    try:
        return None if pd.isna(value) else round(float(value), 3)
    except Exception:
        return None


def _outcome_words(pick) -> str:
    """
    Say what the bot's own stop and target would have done.

    Args:
        pick: A ScoredPick.

    Returns:
        A short phrase, or "" when no stop or target was recorded.
    """
    if pick.simulated_outcome == "target":
        return f"hit its target on day {pick.target_hit_day}"
    if pick.simulated_outcome == "stop":
        return f"been stopped out on day {pick.stop_hit_day}"
    if pick.simulated_outcome == "open":
        return "still been open"
    return ""


def render_missed_trades_page() -> None:
    """Render the Missed Trades page."""
    st.title("🚫 Missed trades")
    st.caption(
        "Everything the bot turned down, and what the price did next. "
        "Nothing on this page was traded."
    )

    near_miss, near_err = _load_near_miss()
    shadow, shadow_err = _load_shadow_rows()

    if near_err:
        st.error(f"Could not read the record of declined picks — {near_err}")
    if shadow_err:
        st.warning(f"Could not read the discovery picks being trialled — {shadow_err}")

    frames = [f for f in (near_miss, shadow) if f is not None and not f.empty]
    if not frames:
        if not near_err and not shadow_err:
            st.info(
                "Nothing has been turned down yet, or recording has only just been "
                "switched on. Every scoring cycle that declines a stock adds to this."
            )
        return

    log = pd.concat(frames, ignore_index=True)

    horizon = st.selectbox(
        "Measure over",
        _HORIZON_CHOICES,
        index=len(_HORIZON_CHOICES) - 1,
        format_func=lambda d: f"{d} trading day{'s' if d != 1 else ''} after the pick",
        help="Trading days, so weekends and holidays do not count.",
    )

    from src.monitoring.missed_trades import score_picks, summarise_by_gate

    failures: list[str] = []
    lookup = _price_lookup_factory(failures)
    # getattr on `.analysis` itself, not on an attribute of it: Streamlit Cloud
    # serves new dashboard files against the src modules already in memory, so
    # a config from before this section existed reaches this line and
    # `get_config().analysis` raises before any default can apply.
    benchmark_ticker = getattr(_analysis_config(), "benchmark", "SPY")
    benchmark = lookup(benchmark_ticker)

    with st.spinner("Reading what happened next..."):
        picks = score_picks(log, lookup, benchmark)
        verdicts = summarise_by_gate(picks, horizon=horizon)

    if benchmark is None:
        st.warning(
            f"No stored price history for {benchmark_ticker}, so nothing below can be "
            "compared against the market. The per-stock moves are still correct."
        )

    # ── Per gate: is this one too tight? ──────────────────────────────────────
    st.subheader("Each check, and how its rejections turned out")
    st.caption(
        "Only stocks the bot could actually have bought are counted here. "
        "A check that keeps turning down winners is worth a second look."
    )

    if not verdicts:
        st.info("No declined pick is old enough to judge yet.")
    else:
        for v in verdicts:
            cols = st.columns([3, 1, 1, 1, 1])
            cols[0].markdown(f"**{v.label}**")
            cols[1].metric("Turned down", v.blocked,
                           help="How many stocks this check stopped.")
            cols[2].metric(
                "Went up",
                f"{v.winners}/{v.scored}" if v.scored else "—",
                help="Of the ones old enough to judge, how many rose afterwards.",
            )
            cols[3].metric(
                "Win rate",
                f"{v.win_rate*100:.0f}%" if v.win_rate is not None else "—",
                help="Not yet measurable when no pick is old enough.",
            )
            cols[4].metric(
                "vs market",
                f"{v.median_excess_pct:+.1f}%" if v.median_excess_pct is not None else "—",
                help="Typical move against the market over the same days.",
            )
            if v.unscored:
                st.caption(f"{v.unscored} of these are too recent to measure yet.")
            if v.reads_as_too_tight:
                st.warning(
                    f"This check turned down {v.winners} of {v.scored} stocks that then "
                    f"went up. Worth looking at whether it is set too tight."
                )
            st.divider()

    # ── The picks themselves ──────────────────────────────────────────────────
    st.subheader("Every stock that was turned down")
    rows = pick_rows(picks, horizon)
    if rows:
        st.dataframe(pick_table(rows), hide_index=True)
    else:
        st.info("Nothing recorded for this window.")

    if failures:
        st.warning(
            f"Could not read prices for {len(failures)}: " + "; ".join(failures[:8])
            + ". Those rows show no move rather than a guessed one."
        )

    st.caption(
        "A discovery pick being trialled and a watchlist name were never going to be "
        "bought — they are here to compare against, not as missed trades."
    )
