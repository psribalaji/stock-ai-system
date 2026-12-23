"""
monitoring/missed_trades.py — Scores the picks the bot declined.

near_miss_log.py records what was declined and why. This looks at what happened
next: where the price went after 1, 3, 5 and 10 TRADING days, what the bot's own
stop and target would have done over those days, and how the benchmark moved
over exactly the same days.

The point is to tell a gate that is protecting the account from a gate that is
too tight. A gate whose blocked picks mostly fell afterwards is working. A gate
whose blocked picks mostly rose is costing money, and nothing else in the system
would ever say so.

No fallbacks. When the price history needed for a horizon is not there, that
horizon is None and the row carries an `error` saying what was missing. A pick
too recent to have 10 trading days behind it is `None`, never 0.0 — those are
different facts and showing one as the other would quietly turn "we do not know
yet" into "it went nowhere".

Streamlit-free and I/O-free: callers pass in price history, this does the
arithmetic, so the arithmetic can be tested.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import pandas as pd

from src.monitoring.near_miss_log import (
    GATE_ALREADY_HOLDING,
    GATE_CONFIDENCE_FLOOR,
    GATE_COOLDOWN,
    GATE_NO_POSITION,
    GATE_OTHER,
    GATE_PATTERN_DISABLED,
    GATE_REENTRY_BAR,
    GATE_REGIME_DOWNTREND,
    GATE_RISK,
    GATE_STALE_PRICE,
    GATE_TOO_SMALL,
    SOURCE_SHADOW,
    SOURCE_SIGNAL,
    SOURCE_WATCHLIST,
)

# Trading days after the pick at which it is measured.
HORIZONS: tuple[int, ...] = (1, 3, 5, 10)

# What each gate is, for someone who does not follow the code.
GATE_LABELS: dict[str, str] = {
    GATE_CONFIDENCE_FLOOR: "Scored below the minimum confidence to trade",
    GATE_REGIME_DOWNTREND: "The market was in a downtrend, so no new buys",
    GATE_PATTERN_DISABLED: "This kind of setup is switched off after past losses",
    GATE_RISK:             "A risk rule said no (size, exposure or open positions)",
    GATE_COOLDOWN:         "Sold recently — buying back is blocked for 4 hours",
    GATE_REENTRY_BAR:      "Stopped out in the last 30 days, so a higher bar applies",
    GATE_ALREADY_HOLDING:  "Already holding it",
    GATE_STALE_PRICE:      "Price had moved too far from the signal",
    GATE_NO_POSITION:      "Nothing held to sell",
    GATE_TOO_SMALL:        "The position would have rounded to nothing",
    GATE_OTHER:            "Another check stopped it",
}

# What each source is.
SOURCE_LABELS: dict[str, str] = {
    SOURCE_SIGNAL:    "The bot's own signal, declined by a gate",
    SOURCE_SHADOW:    "A discovery pick being trialled, never tradeable",
    SOURCE_WATCHLIST: "Followed for comparison only, never tradeable",
}

# Only a pick the bot could actually have taken says anything about a gate being
# too tight. A SELL it could not place, or a stock it already held, is not a
# missed opportunity and would distort the per-gate win rate.
GATES_THAT_COULD_HAVE_TRADED: frozenset[str] = frozenset({
    GATE_CONFIDENCE_FLOOR,
    GATE_REGIME_DOWNTREND,
    # A switched-off pattern belongs here: it was switched off on the evidence
    # of four live losses, and whether that still holds is exactly the kind of
    # question this page exists to answer.
    GATE_PATTERN_DISABLED,
    GATE_RISK,
    GATE_COOLDOWN,
    GATE_REENTRY_BAR,
    GATE_STALE_PRICE,
})


@dataclass
class HorizonResult:
    """
    What a pick did over one horizon.

    Attributes:
        days: Trading days after the pick.
        price: Close on that day, or None when it is not known.
        return_pct: Move from the pick price, or None.
        benchmark_pct: The benchmark over the SAME days, or None.
        excess_pct: return_pct - benchmark_pct, or None if either is missing.
        error: Why this horizon could not be measured, when it could not.
    """

    days: int
    price: Optional[float] = None
    return_pct: Optional[float] = None
    benchmark_pct: Optional[float] = None
    excess_pct: Optional[float] = None
    error: Optional[str] = None


@dataclass
class ScoredPick:
    """
    One declined pick with what happened next.

    Attributes:
        ticker: Symbol.
        gate: GATE_* that stopped it.
        source: SOURCE_* it came from.
        direction: BUY or SELL.
        pick_date: The day it was declined.
        confidence: The score it got, or None when it was never scored — a
            watchlist name and a discovery pick never are, and 0.0 would read
            as a score of zero rather than no score.
        price_at_pick: Price when it was declined, or None.
        horizons: One HorizonResult per entry in HORIZONS.
        stop_hit_day: Trading day the bot's stop would have been hit, or None.
        target_hit_day: Trading day the target would have been hit, or None.
        simulated_outcome: "target", "stop", "open" or None when unmeasurable.
        error: Why the pick could not be scored at all.
        too_recent: True when nothing is wrong and the closes simply have not
            happened yet. A pick made today cannot have a forward close, and
            saying "no price history" about it sends someone looking for a
            fault that is not there.
    """

    ticker: str
    gate: str
    source: str
    direction: str
    pick_date: str
    confidence: Optional[float] = None
    price_at_pick: Optional[float] = None
    horizons: list[HorizonResult] = field(default_factory=list)
    stop_hit_day: Optional[int] = None
    target_hit_day: Optional[int] = None
    simulated_outcome: Optional[str] = None
    error: Optional[str] = None
    too_recent: bool = False

    def at(self, days: int) -> Optional[HorizonResult]:
        """
        Return the result for one horizon.

        Args:
            days: Trading days after the pick.

        Returns:
            The HorizonResult, or None when that horizon was not measured.
        """
        for h in self.horizons:
            if h.days == days:
                return h
        return None

    @property
    def could_have_traded(self) -> bool:
        """Whether this pick is evidence about a gate being too tight."""
        return self.source == SOURCE_SIGNAL and self.gate in GATES_THAT_COULD_HAVE_TRADED


def _pct(from_price: float, to_price: float) -> float:
    """
    Percentage move between two prices.

    Args:
        from_price: Starting price; must be positive.
        to_price: Ending price.

    Returns:
        The move in percent.
    """
    return (to_price / from_price - 1.0) * 100.0


def _as_days(index) -> pd.Series:
    """
    The calendar day of each timestamp, with the time of day dropped.

    Stored bars carry a time (a daily bar can be stamped 05:00 or 02:00, and
    sometimes a timezone), so comparing them to a bare date counts the pick
    day's OWN bar as a day after the pick: day 1 then reads back the price the
    pick was made at and every move comes out as exactly 0.00%. Both sides are
    reduced to dates before any comparison.

    Args:
        index: A pandas index or sequence of timestamps.

    Returns:
        A Series of normalised, timezone-naive timestamps.
    """
    days = pd.to_datetime(pd.Series(list(index)), errors="coerce", utc=True)
    return days.dt.tz_localize(None).dt.normalize()


def _series_after(prices: pd.Series, pick_date: str) -> pd.Series:
    """
    Trading days strictly after the pick, oldest first.

    Args:
        prices: Close prices indexed by date or timestamp, oldest first.
        pick_date: YYYY-MM-DD of the pick.

    Returns:
        The prices dated after pick_date. Empty when there are none.
    """
    if prices is None or len(prices) == 0:
        return pd.Series(dtype="float64")
    cutoff = pd.Timestamp(pick_date).normalize()
    mask = (_as_days(prices.index) > cutoff).to_numpy()
    after = prices[mask]
    return after.sort_index()


def _price_on_or_before(prices: pd.Series, pick_date: str) -> Optional[float]:
    """
    The last close on or before the pick day.

    Args:
        prices: Closes indexed by date or timestamp.
        pick_date: YYYY-MM-DD of the pick.

    Returns:
        The close, or None when no day on or before the pick is present.
    """
    if prices is None or len(prices) == 0:
        return None
    cutoff = pd.Timestamp(pick_date).normalize()
    mask = (_as_days(prices.index) <= cutoff).to_numpy()
    on_or_before = prices[mask]
    if on_or_before.empty:
        return None
    return float(on_or_before.sort_index().iloc[-1])


def _why_nothing_after(
    ticker: str,
    pick_date: str,
    prices: Optional[pd.Series],
    as_of: Optional[pd.Timestamp] = None,
) -> tuple[str, bool]:
    """
    Say why a pick has no price after it — waiting, or broken.

    These were one message, "no price history for X after <date>", which is the
    wording for a failure. Every pick made today hits it, because a forward
    close cannot exist yet, and the page read as though the price feed were
    down on the one day it was working.

    There is no trading calendar here and none is guessed. Two things are
    waiting rather than broken: a pick dated today or later, since no day has
    closed since, and a pick the stored history already reaches — if the last
    close on record is the pick day itself, nothing has closed after it yet. A
    pick in the past that the history does not even reach is a genuine gap, and
    names the last day actually held so it can be chased.

    Args:
        ticker: Symbol, for the message.
        pick_date: YYYY-MM-DD of the pick.
        prices: The closes that were read, or None/empty when the read failed.
        as_of: The day to judge against; today by default.

    Returns:
        (message, too_recent).
    """
    if prices is None or len(prices) == 0:
        return (f"the price history for {ticker} could not be read", False)

    today = (pd.Timestamp(as_of) if as_of is not None else pd.Timestamp.now()).normalize()
    pick_day = pd.Timestamp(pick_date).normalize()
    recorded = _as_days(prices.index).dropna()
    last_close = recorded.max() if len(recorded) else None

    waiting = pick_day >= today or (last_close is not None and last_close >= pick_day)
    if waiting:
        return (
            f"too recent to measure — no day has closed since {pick_day.date()}; "
            f"the first figure lands after the next trading day's close",
            True,
        )

    held_to = "nothing" if last_close is None else str(last_close.date())
    return (
        f"price history for {ticker} stops at {held_to}, before this pick — "
        f"the stored bars need a sync",
        False,
    )


def score_pick(
    row: pd.Series,
    prices: Optional[pd.Series],
    benchmark: Optional[pd.Series] = None,
    as_of: Optional[pd.Timestamp] = None,
) -> ScoredPick:
    """
    Score one recorded pick against what the price did next.

    Args:
        row: A row of the near-miss log.
        prices: Closes for this ticker indexed by date, covering the pick day
            onwards. None or empty means the price read failed.
        benchmark: Closes for the benchmark over the same dates, or None.
        as_of: The day to judge "too recent" against; today by default. A
            parameter so a test can pin it rather than depending on the date
            the suite happens to run on.

    Returns:
        A ScoredPick. Unmeasurable horizons are None with an error, never 0.0.
        A pick with no forward close yet is marked `too_recent`, which is a
        different thing from a price read that failed.
    """
    ticker = str(row.get("ticker", ""))
    pick_date = str(row.get("pick_date", ""))
    raw_price = row.get("price_at_pick")
    price_at_pick = None if pd.isna(raw_price) else float(raw_price)
    raw_conf = row.get("confidence")
    confidence = None if raw_conf is None or pd.isna(raw_conf) else float(raw_conf)

    pick = ScoredPick(
        ticker=ticker,
        gate=str(row.get("gate", "")),
        source=str(row.get("source", "")),
        direction=str(row.get("direction", "")),
        pick_date=pick_date,
        confidence=confidence,
        price_at_pick=price_at_pick,
    )

    if price_at_pick is None or price_at_pick <= 0:
        pick.error = "no price was recorded when this pick was declined"
        return pick

    after = _series_after(prices, pick_date) if prices is not None else pd.Series(dtype="float64")
    if after.empty:
        pick.error, pick.too_recent = _why_nothing_after(ticker, pick_date, prices, as_of)
        return pick

    bench_after = _series_after(benchmark, pick_date) if benchmark is not None else pd.Series(dtype="float64")
    bench_start = _price_on_or_before(benchmark, pick_date) if benchmark is not None else None

    for days in HORIZONS:
        result = HorizonResult(days=days)
        if len(after) < days:
            result.error = (
                f"only {len(after)} trading day(s) since {pick_date} — "
                f"too recent to measure {days}"
            )
            pick.horizons.append(result)
            continue

        close = float(after.iloc[days - 1])
        result.price = close
        result.return_pct = _pct(price_at_pick, close)

        if bench_start is None or bench_start <= 0:
            result.error = "no benchmark price for the day this pick was declined"
        elif len(bench_after) < days:
            result.error = f"benchmark has fewer than {days} trading day(s) after {pick_date}"
        else:
            result.benchmark_pct = _pct(bench_start, float(bench_after.iloc[days - 1]))
            result.excess_pct = result.return_pct - result.benchmark_pct

        pick.horizons.append(result)

    pick.stop_hit_day, pick.target_hit_day, pick.simulated_outcome = _simulate_stop_target(
        row, after, pick.direction
    )
    return pick


def _simulate_stop_target(
    row: pd.Series,
    after: pd.Series,
    direction: str,
) -> tuple[Optional[int], Optional[int], Optional[str]]:
    """
    Walk the closes and see which of the bot's own exits would have fired first.

    Only closes are used, so this is what the bot's own daily checks would have
    seen; it does not claim to know intraday wicks.

    Args:
        row: A row of the near-miss log, for the recorded stop and target.
        after: Closes after the pick, oldest first.
        direction: BUY or SELL.

    Returns:
        (stop_hit_day, target_hit_day, outcome). outcome is "target", "stop",
        "open", or None when no stop or target was recorded.
    """
    raw_stop = row.get("would_stop_at")
    raw_target = row.get("would_target_at")
    stop = None if pd.isna(raw_stop) else float(raw_stop)
    target = None if pd.isna(raw_target) else float(raw_target)

    if stop is None and target is None:
        return (None, None, None)
    if direction and direction != "BUY":
        # A stop and a target on a SELL mean the mirror image; the bot only ever
        # sizes long entries this way, so do not pretend to simulate it.
        return (None, None, None)

    limit = min(len(after), max(HORIZONS))
    stop_day: Optional[int] = None
    target_day: Optional[int] = None

    for i in range(limit):
        close = float(after.iloc[i])
        day = i + 1
        if stop is not None and stop_day is None and close <= stop:
            stop_day = day
        if target is not None and target_day is None and close >= target:
            target_day = day
        if stop_day is not None or target_day is not None:
            break

    if target_day is not None and (stop_day is None or target_day <= stop_day):
        return (stop_day, target_day, "target")
    if stop_day is not None:
        return (stop_day, target_day, "stop")
    return (None, None, "open")


def score_picks(
    log: pd.DataFrame,
    price_lookup: Callable[[str], Optional[pd.Series]],
    benchmark: Optional[pd.Series] = None,
    as_of: Optional[pd.Timestamp] = None,
) -> list[ScoredPick]:
    """
    Score every recorded pick.

    Args:
        log: The near-miss log, as NearMissLog.load_all() returns it.
        price_lookup: Called once per ticker; returns its closes indexed by
            date, or None when the read failed. A failure becomes an error on
            the pick, never a substituted price.
        benchmark: Closes for the benchmark, or None.
        as_of: The day to judge "too recent" against; today by default.

    Returns:
        One ScoredPick per row, in the log's order.
    """
    if log is None or log.empty:
        return []

    cache: dict[str, Optional[pd.Series]] = {}
    out: list[ScoredPick] = []
    for _, row in log.iterrows():
        ticker = str(row.get("ticker", ""))
        if ticker not in cache:
            try:
                cache[ticker] = price_lookup(ticker)
            except Exception as exc:
                cache[ticker] = None
                row = row.copy()
                row["_lookup_error"] = f"{type(exc).__name__}: {exc}"
        out.append(score_pick(row, cache.get(ticker), benchmark, as_of=as_of))
    return out


def shadow_picks_as_rows(shadow: pd.DataFrame) -> pd.DataFrame:
    """
    Reshape discovery shadow picks so they can be scored alongside near misses.

    The shadow log already records every discovery pick with the price it was
    picked at, so nothing is recorded twice: this reads that file and puts its
    rows into the near-miss shape. Only the picks that were HELD BACK are
    included — a pick a live source also found went into the watchlist and was
    not missed.

    Args:
        shadow: ShadowLog.load_all() output.

    Returns:
        A near-miss-shaped frame, empty when there is nothing held back.
    """
    from src.monitoring.near_miss_log import empty_log

    if shadow is None or shadow.empty or "held_back" not in shadow.columns:
        return empty_log()

    held = shadow[shadow["held_back"].fillna(False).astype(bool)]
    if held.empty:
        return empty_log()

    out = empty_log()
    rows = []
    for _, r in held.iterrows():
        rows.append({
            "recorded_at":      r.get("picked_at"),
            "pick_date":        r.get("pick_date"),
            "ticker":           r.get("ticker"),
            "source":           SOURCE_SHADOW,
            "gate":             "shadow_source",
            "gate_detail":      (
                f"found only by {r.get('primary_source', 'a trialled source')}, "
                f"which is being trialled — recorded, not traded"
            ),
            "direction":        "BUY",
            "strategy":         "",
            "pattern":          "",
            "confidence":       float("nan"),
            "confidence_floor": float("nan"),
            "price_at_pick":    r.get("price_at_pick"),
            "would_stop_at":    float("nan"),
            "would_target_at":  float("nan"),
        })
    return pd.concat([out, pd.DataFrame(rows)], ignore_index=True)


@dataclass
class GateVerdict:
    """
    How one gate's blocked picks turned out.

    Attributes:
        gate: GATE_* slug.
        label: The plain-words description.
        blocked: Picks this gate stopped that the bot could have taken.
        scored: How many of those have enough price history to judge.
        unscored: blocked - scored, i.e. too recent or price data missing.
        winners: Scored picks that rose over the horizon.
        losers: Scored picks that fell.
        win_rate: winners / scored, or None when nothing is scored yet.
        median_excess_pct: Median move against the benchmark, or None.
        horizon: The horizon these figures are measured at.
    """

    gate: str
    label: str
    blocked: int
    scored: int
    unscored: int
    winners: int
    losers: int
    win_rate: Optional[float]
    median_excess_pct: Optional[float]
    horizon: int

    @property
    def reads_as_too_tight(self) -> bool:
        """
        Whether this gate's own record suggests it is turning down winners.

        Deliberately strict: a gate is only called into question on at least ten
        scored picks, a win rate above 60% and a positive median excess. Fewer
        than that is noise, and this number is meant to start a look, not to
        justify loosening a risk rule on its own.
        """
        return (
            self.scored >= 10
            and self.win_rate is not None
            and self.win_rate > 0.60
            and self.median_excess_pct is not None
            and self.median_excess_pct > 0.0
        )


def summarise_by_gate(picks: list[ScoredPick], horizon: int = 10) -> list[GateVerdict]:
    """
    Group scored picks by the gate that stopped them.

    Only picks the bot could actually have traded are counted, so a SELL it
    could not place does not make a gate look better or worse than it is.

    Args:
        picks: Output of score_picks.
        horizon: Which horizon to judge at; must be one of HORIZONS.

    Returns:
        One GateVerdict per gate, most-blocked first.
    """
    if horizon not in HORIZONS:
        raise ValueError(f"horizon must be one of {HORIZONS}, got {horizon}")

    by_gate: dict[str, list[ScoredPick]] = {}
    for p in picks:
        if not p.could_have_traded:
            continue
        by_gate.setdefault(p.gate, []).append(p)

    verdicts: list[GateVerdict] = []
    for gate, group in by_gate.items():
        returns: list[float] = []
        excesses: list[float] = []
        for p in group:
            h = p.at(horizon)
            if h is None or h.return_pct is None:
                continue
            returns.append(h.return_pct)
            if h.excess_pct is not None:
                excesses.append(h.excess_pct)

        winners = sum(1 for r in returns if r > 0)
        losers = sum(1 for r in returns if r < 0)
        scored = len(returns)
        verdicts.append(
            GateVerdict(
                gate=gate,
                label=GATE_LABELS.get(gate, gate),
                blocked=len(group),
                scored=scored,
                unscored=len(group) - scored,
                winners=winners,
                losers=losers,
                win_rate=(winners / scored) if scored else None,
                median_excess_pct=(
                    float(pd.Series(excesses).median()) if excesses else None
                ),
                horizon=horizon,
            )
        )

    verdicts.sort(key=lambda v: v.blocked, reverse=True)
    return verdicts


def weekly_summary(verdicts: list[GateVerdict], picks: list[ScoredPick]) -> str:
    """
    One short message about the week, in plain words.

    Args:
        verdicts: Output of summarise_by_gate.
        picks: Output of score_picks, for the headline counts.

    Returns:
        The message. Says what could not be measured rather than leaving it out.
    """
    tradeable = [p for p in picks if p.could_have_traded]
    if not tradeable:
        return "Missed trades: nothing was turned down this week."

    lines = [f"Missed trades: {len(tradeable)} picks were turned down."]
    unmeasured = sum(1 for p in tradeable if p.at(10) is None or p.at(10).return_pct is None)

    for v in verdicts:
        if v.scored == 0:
            lines.append(
                f"{v.label}: {v.blocked} turned down, none old enough to judge yet."
            )
            continue
        excess = (
            f", {v.median_excess_pct:+.1f}% against the market on average"
            if v.median_excess_pct is not None else ""
        )
        lines.append(
            f"{v.label}: {v.winners} of {v.scored} went up over the next "
            f"10 trading days{excess}."
        )
        if v.reads_as_too_tight:
            lines.append(f"  → worth a look: this one is turning down more winners than losers.")

    if unmeasured:
        lines.append(f"{unmeasured} too recent to measure — they are counted next week.")
    lines.append("Nothing here was traded. This is only a record of what was declined.")
    return "\n".join(lines)
