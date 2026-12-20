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
    empty = {"paid_in": None, "taken_out": None, "net": None, "since": None}
    if funding is None or not isinstance(funding, pd.DataFrame) or funding.empty:
        return empty
    if "net_amount" not in funding.columns:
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
    }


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

    Returns:
        Dict of figures. A figure that cannot be worked out is None rather than
        0.0, so the page can say "not available" instead of claiming a result of
        nothing. Keys: value, cash, invested, cost_basis, positions_value,
        positions_count, pnl, pnl_pct, unrealized, unrealized_pct, realized,
        today, today_pct, today_label, today_is_live, benchmark_pct,
        benchmark_name, vs_benchmark_pct, funded_since, checks.
    """
    account = account or {}
    value = _num(account.get("equity"), _num(account.get("portfolio_value")))
    cash = _num(account.get("cash"))
    last_equity = _num(account.get("last_equity"))

    totals = position_totals(positions)
    deposits = net_deposits(funding)
    invested = deposits["net"]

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
