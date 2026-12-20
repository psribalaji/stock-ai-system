"""
dashboard/money.py — Plain answers about the money.

The dashboard used to show an account value, a daily change and a cash figure,
which between them answer none of the three questions anyone actually has:

  * How much of this did I put in?
  * How much has it made or lost, in money and in percent?
  * How much is left to invest?

The arithmetic is here, in functions that take plain numbers and return plain
numbers, so it can be checked without a Streamlit runtime or an API key. Nothing
in this module calls an API, reads a file or formats a currency: the callers
fetch, and the page formats.

The identity everything rests on:

    account value  =  money paid in  +  realised result  +  unrealised result

Alpaca reports the account value and the unrealised result directly, and the
money paid in comes from the funding history, so the realised result is what is
left over. It therefore also absorbs fees, dividends and anything else that
moved cash without being a position — which is why it is reported as "realised
and other", not as a clean trading result.
"""
from __future__ import annotations

from datetime import date, timedelta
from typing import Optional

import pandas as pd

# Activity types that mean cash came in or went out of the account.
DEPOSIT_TYPES = ("CSD", "JNLC")
WITHDRAWAL_TYPES = ("CSW",)


def _num(value, default: Optional[float] = None) -> Optional[float]:
    """Read a number, or the default when it cannot be read."""
    try:
        if value is None:
            return default
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if out == out else default  # NaN fails this test


def _pct(part: Optional[float], whole: Optional[float]) -> Optional[float]:
    """part as a percentage of whole, or None when that means nothing."""
    if part is None or whole is None or whole == 0:
        return None
    return part / abs(whole) * 100.0


def net_deposits(funding: Optional[pd.DataFrame]) -> dict:
    """
    How much cash was paid into the account, net of withdrawals.

    Args:
        funding: Rows from AlpacaClient.get_funding_history().

    Returns:
        Dict with paid_in, taken_out, net and since (the first funding date, or
        None). Every amount is None when the history is unavailable — which is
        different from an account that was never funded, and the page says so.
    """
    empty = {"paid_in": None, "taken_out": None, "net": None, "since": None,
             "status": "unknown", "reason": None}
    if funding is None or not isinstance(funding, pd.DataFrame):
        return empty
    if funding.empty or "net_amount" not in funding.columns:
        # The client marks a refused call differently from an account with no
        # recorded deposits, and the page says different things about them.
        attrs = getattr(funding, "attrs", {}) or {}
        empty["status"] = attrs.get("status", "unknown")
        empty["reason"] = attrs.get("reason")
        return empty

    amounts = pd.to_numeric(funding["net_amount"], errors="coerce").fillna(0.0)
    types = funding.get("activity_type", pd.Series([""] * len(funding)))

    paid_in = float(amounts[types.isin(DEPOSIT_TYPES) & (amounts > 0)].sum())
    # A withdrawal is reported as a negative amount; a negative journal is one
    # too, whatever it is called.
    out_mask = types.isin(WITHDRAWAL_TYPES) | (amounts < 0)
    taken_out = float(-amounts[out_mask].sum())

    dates = [d for d in funding.get("date", pd.Series(dtype=str)).tolist() if d]
    return {
        "paid_in": paid_in,
        "taken_out": taken_out,
        "net": paid_in - taken_out,
        "since": min(dates) if dates else None,
        "status": "ok",
        "reason": None,
    }


def paid_in_estimate(history: Optional[pd.DataFrame]) -> Optional[float]:
    """
    A stand-in for "money paid in", from the broker's own equity history.

    The first day the account held anything is the day it was funded, so that
    day's value is what was put in — near enough to show, as long as it is
    labelled an estimate. It misses later deposits, which is why it is only
    used when the funding history itself cannot be read.

    Args:
        history: An ALL-TIME AlpacaClient.get_portfolio_history() result.

    Returns:
        The earliest recorded equity, or None when there is no history.
    """
    if history is None or not isinstance(history, pd.DataFrame) or history.empty:
        return None
    if "equity" not in history.columns:
        return None

    values = pd.to_numeric(history["equity"], errors="coerce").dropna()
    values = values[values > 0]
    if values.empty:
        return None
    if "date" in history.columns:
        ordered = history.loc[values.index].copy()
        ordered["date"] = pd.to_datetime(ordered["date"], errors="coerce")
        ordered = ordered.sort_values("date")
        return float(ordered.iloc[0]["equity"])
    return float(values.iloc[0])


def paid_in_from_holdings(
    account: Optional[dict], positions: Optional[pd.DataFrame],
) -> Optional[float]:
    """
    The last-resort stand-in for "money paid in": cash plus what the holdings cost.

    This needs no history at all — only the account and the open positions,
    which are already on the page. It is the weakest of the three, because it
    treats every closed trade as break-even: it is really "paid in plus
    everything banked so far", so the result derived from it is only what the
    open positions are up or down. The page says exactly that wherever it is
    used, and it is used only when neither the funding history nor the equity
    history can be read — a dash next to a live account value tells the reader
    less than an openly rough figure does.

    Args:
        account:   AlpacaClient.get_account() result.
        positions: AlpacaClient.get_positions() result.

    Returns:
        Cash + cost basis, or None when the account cannot be read.
    """
    cash = _num((account or {}).get("cash"))
    if cash is None:
        return None
    return cash + position_totals(positions)["cost"]


def position_totals(positions: Optional[pd.DataFrame]) -> dict:
    """
    What the open positions are worth, and what they cost.

    Args:
        positions: DataFrame as AlpacaClient.get_positions() returns it.

    Returns:
        Dict with count, value (market value), cost (entry cost) and
        unrealized (value - cost), all 0.0 when flat.
    """
    blank = {"count": 0, "value": 0.0, "cost": 0.0, "unrealized": 0.0}
    if positions is None or not isinstance(positions, pd.DataFrame) or positions.empty:
        return blank

    def _column(name: str) -> pd.Series:
        if name in positions.columns:
            return pd.to_numeric(positions[name], errors="coerce").fillna(0.0)
        return pd.Series([0.0] * len(positions))

    value = float(_column("market_value").sum())
    if "cost_basis" in positions.columns:
        cost = float(_column("cost_basis").sum())
    else:
        cost = float((_column("qty") * _column("avg_entry_price")).sum())

    if "unrealized_pl" in positions.columns:
        unrealized = float(_column("unrealized_pl").sum())
    else:
        unrealized = value - cost

    return {"count": int(len(positions)), "value": value, "cost": cost,
            "unrealized": unrealized}


def benchmark_return(start_price, current_price) -> Optional[float]:
    """Percentage change in the benchmark, or None when a price is missing."""
    start = _num(start_price)
    now = _num(current_price)
    if start is None or now is None or start <= 0:
        return None
    return (now - start) / start * 100.0


def summarise(
    account: Optional[dict],
    positions: Optional[pd.DataFrame],
    funding: Optional[pd.DataFrame] = None,
    market_open: bool = False,
    benchmark_pct: Optional[float] = None,
    benchmark_name: str = "SPY",
    invested_estimate: Optional[float] = None,
    invested_last_resort: Optional[float] = None,
) -> dict:
    """
    Everything the money section shows, as numbers.

    Args:
        account:        AlpacaClient.get_account() result.
        positions:      AlpacaClient.get_positions() result.
        funding:        AlpacaClient.get_funding_history() result.
        market_open:    Whether the market is open right now.
        benchmark_pct:  Benchmark return over the same period, if known.
        benchmark_name: What to call it on the page.
        invested_estimate: Stand-in for "paid in" — see paid_in_estimate() —
                        used only when the funding history cannot be read, and
                        marked as an estimate so the page can say so.
        invested_last_resort: Weaker stand-in still — see
                        paid_in_from_holdings() — used only when the equity
                        history cannot be read either.

    Returns:
        Dict of figures. A figure that cannot be worked out is None rather than
        0.0, so the page can say "not available" instead of claiming a result of
        nothing. Keys: value, cash, invested, invested_basis, cost_basis,
        positions_value, positions_count, pnl, pnl_pct, unrealized,
        unrealized_pct, realized, today, today_pct, today_label, today_is_live,
        benchmark_pct, benchmark_name, vs_benchmark_pct, funded_since, checks.

        invested_basis names where "paid in" came from: "funding" (the broker's
        own deposit records), "history" (first recorded equity), "holdings"
        (cash plus cost basis) or "none". Everything derived from "paid in"
        is only as good as its basis, so the page reads this and says so.
    """
    account = account or {}
    value = _num(account.get("equity"), _num(account.get("portfolio_value")))
    cash = _num(account.get("cash"))
    last_equity = _num(account.get("last_equity"))

    totals = position_totals(positions)
    deposits = net_deposits(funding)
    invested = deposits["net"]

    # The funding history is the one figure that comes from a separate call, and
    # it is the one the reader cares about most. When it cannot be had, fall
    # back to the broker's equity history, and failing that to the holdings
    # themselves, rather than showing a dash where the answer should be. Each
    # step down is weaker than the last, so invested_basis records which one
    # answered and the page says so in words.
    invested_basis = "funding" if invested is not None else "none"
    if invested is None and invested_estimate is not None:
        invested = float(invested_estimate)
        invested_basis = "history"
    elif invested is None and invested_last_resort is not None:
        invested = float(invested_last_resort)
        invested_basis = "holdings"
    invested_is_estimate = invested_basis in ("history", "holdings")

    pnl = None if (value is None or invested is None) else value - invested
    unrealized = totals["unrealized"] if totals["count"] else 0.0
    realized = None if pnl is None else pnl - unrealized

    today = None if (value is None or last_equity is None) else value - last_equity
    if not market_open:
        # A bare "+0" on a Sunday reads as "the system did nothing today" when
        # what it means is that nothing could have happened.
        today_label = "market closed"
        today_is_live = False
    else:
        today_label = "today"
        today_is_live = True

    return {
        # Where the money is
        "value": value,
        "cash": cash,
        "positions_value": totals["value"],
        "positions_count": totals["count"],
        "cost_basis": totals["cost"],

        # What was put in, and what came of it
        "invested": invested,
        "invested_is_estimate": invested_is_estimate,
        "invested_basis": invested_basis,
        "funding_status": deposits["status"],
        "funding_reason": deposits["reason"],
        "funded_since": deposits["since"],
        "pnl": pnl,
        "pnl_pct": _pct(pnl, invested),
        "unrealized": unrealized,
        "unrealized_pct": _pct(unrealized, totals["cost"] or None),
        "realized": realized,

        # Today
        "today": today,
        "today_pct": _pct(today, last_equity),
        "today_label": today_label,
        "today_is_live": today_is_live,

        # How that compares
        "benchmark_pct": benchmark_pct,
        "benchmark_name": benchmark_name,
        "vs_benchmark_pct": (
            None if (benchmark_pct is None or _pct(pnl, invested) is None)
            else _pct(pnl, invested) - benchmark_pct
        ),

        # Sanity: cash plus positions should be the account value. A gap means
        # a pending settlement or an asset class this page does not add up, and
        # it is better to say so than to quietly show a number that is wrong.
        "checks": _checks(value, cash, totals["value"]),
    }


# ── Windows ───────────────────────────────────────────────────────
#
# "How did I do last week" is a different question from "how am I doing", and
# answering it means taking out any money that was paid in or taken out during
# the week — otherwise a deposit reads as a profit.

# Presets for the picker, in the order they are shown. The value is the number
# of days back, or a marker: "ytd" for the first of January, "all" for
# everything the broker has, "custom" for a pair of dates the reader chooses.
PERIODS: list[tuple[str, object]] = [
    ("1 day", 1),
    ("7 days", 7),
    ("30 days", 30),
    ("3 months", 90),
    ("Year to date", "ytd"),
    ("All time", "all"),
    ("Custom", "custom"),
]


def period_bounds(label: str, today: Optional[date] = None) -> tuple[Optional[date], date]:
    """
    Start and end dates for a preset.

    Args:
        label: One of the labels in PERIODS.
        today: Override for the current date (tests).

    Returns:
        (start, end). start is None for "All time", meaning "as far back as the
        broker goes"; end is always today. ("Custom" also gives (None, today) —
        the page asks for the dates instead.)
    """
    end = today or date.today()
    spec = dict(PERIODS).get(label)

    if spec == "ytd":
        return (date(end.year, 1, 1), end)
    if spec in ("all", "custom", None):
        return (None, end)
    return (end - timedelta(days=int(spec)), end)


def flows_between(funding: Optional[pd.DataFrame], after, through) -> float:
    """
    Cash paid in less cash taken out, after one date and up to another.

    Measured against the day the window's opening value comes from, not against
    the window's first day. Anything that arrived ON that opening day is already
    inside the opening value, so counting it again would double it — which is
    exactly what made the all-time result read as about twice the real loss.

    Args:
        funding: Rows from AlpacaClient.get_funding_history().
        after:   The opening value's date; movements on this day are already in
                 it and are excluded. None counts everything up to `through`.
        through: Last day to count, included. None counts to the end.

    Returns:
        Net cash movement, 0.0 when there was none or the history is unknown.
    """
    if funding is None or not isinstance(funding, pd.DataFrame) or funding.empty:
        return 0.0
    if "date" not in funding.columns or "net_amount" not in funding.columns:
        return 0.0

    days = pd.to_datetime(funding["date"], errors="coerce").dt.date
    amounts = pd.to_numeric(funding["net_amount"], errors="coerce").fillna(0.0)

    mask = days.notna()
    if after is not None:
        mask &= days > after
    if through is not None:
        mask &= days <= through
    return float(amounts[mask].sum())


def window_performance(
    history: Optional[pd.DataFrame],
    funding: Optional[pd.DataFrame] = None,
    start=None,
    end=None,
) -> dict:
    """
    What the account did over a window, with deposits taken out of the result.

    Two rules, both learned the hard way:

    * The opening value is the last equity recorded BEFORE the window, when the
      broker has one — otherwise the first inside it. Using the first day inside
      the window throws that day's move away.
    * Deposits and withdrawals are counted from the day AFTER the opening value,
      not from the window's first day. When the opening value comes from inside
      the window it already contains anything paid in that day, and counting it
      again doubled the all-time loss.

    When the window holds no recorded day at all — a weekend, a holiday, a
    stretch with no trading — the most recent recorded day is reported instead,
    with as_of naming it and in_window False, rather than showing nothing.

    Args:
        history: AlpacaClient.get_portfolio_history() result.
        funding: AlpacaClient.get_funding_history() result.
        start:   First day of the window, or None for everything available.
        end:     Last day, or None for everything available.

    Returns:
        Dict with opened, closed, flows, pnl, pnl_pct, base, as_of, in_window,
        points (the rows to chart) and days. The figures are None only when the
        broker has no usable history at all.
    """
    blank = {"opened": None, "closed": None, "flows": 0.0, "pnl": None,
             "pnl_pct": None, "base": None, "as_of": None, "in_window": False,
             "points": pd.DataFrame(), "days": 0}
    if history is None or not isinstance(history, pd.DataFrame) or history.empty:
        return blank
    if "date" not in history.columns or "equity" not in history.columns:
        return blank

    frame = history.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce").dt.date
    frame = frame[frame["date"].notna()].sort_values("date")
    if frame.empty:
        return blank

    inside = frame
    if start is not None:
        inside = inside[inside["date"] >= start]
    if end is not None:
        inside = inside[inside["date"] <= end]

    in_window = not inside.empty
    if not in_window:
        # Nothing traded in the window. Report the most recent day the broker
        # does have, so a Sunday reading of "1 day" shows Friday's move instead
        # of an empty panel.
        available = frame if end is None else frame[frame["date"] <= end]
        if available.empty:
            return blank
        inside = available.tail(1)

    closed_day = inside.iloc[-1]["date"]
    closed = float(inside.iloc[-1]["equity"])

    earlier = frame[frame["date"] < inside.iloc[0]["date"]]
    if not earlier.empty:
        opened = float(earlier.iloc[-1]["equity"])
        opened_day = earlier.iloc[-1]["date"]
    else:
        opened = float(inside.iloc[0]["equity"])
        opened_day = inside.iloc[0]["date"]

    flows = flows_between(funding, after=opened_day, through=closed_day)
    pnl = closed - opened - flows

    # Percent of the money that was actually at work. When the window opens
    # before the account was funded, the opening value is zero and what was paid
    # in during the window is the base instead.
    base = opened if opened > 0 else (flows if flows > 0 else None)

    return {
        "opened": opened,
        "closed": closed,
        "flows": flows,
        "pnl": pnl,
        "pnl_pct": _pct(pnl, base),
        "base": base,
        "as_of": closed_day,
        "in_window": in_window,
        "points": inside[["date", "equity"]].reset_index(drop=True),
        "days": int(len(inside)) if in_window else 0,
    }


def _checks(value: Optional[float], cash: Optional[float],
            positions_value: Optional[float]) -> list[str]:
    """Anything about these figures the reader should be told."""
    notes: list[str] = []
    if value is None:
        notes.append("Could not read the account, so these figures are incomplete.")
        return notes
    if cash is not None and positions_value is not None:
        gap = value - (cash + positions_value)
        if abs(gap) > max(1.0, abs(value) * 0.01):
            notes.append(
                "Cash plus positions does not match the account value — "
                "something is settling, or is not counted here."
            )
    return notes
