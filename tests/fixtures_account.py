"""
tests/fixtures_account.py — One fake account, shaped like a real one.

The money tests were written against neat frames: a few round values, every day
present, whole share counts. Real accounts are not like that, and the bugs that
reached the hosted page all lived in the gap — a window that opened on a
Saturday and found no row to measure from, a deposit inside the window counted
twice, a quiet stretch that read as no data at all.

So this is one account, invented but shaped like the real thing:

  * funded ONCE, mid-June, and never topped up — so any window that opens after
    that date must show no flows at all, and the all-time one must show exactly
    that single deposit
  * fractional share quantities, because the system buys by dollar amount
  * weekends and public holidays missing from the equity history, because the
    broker records nothing on days the market is shut
  * a QUIET STRETCH where the value barely moves, which must read as a small
    result rather than as missing data
  * a drawdown and a recovery, so a window can be chosen that falls and one that
    rises

EVERY AMOUNT HERE IS MADE UP. This repo is public and no figure from the real
account belongs in it — not a balance, not a share count, not a return. The
numbers are chosen to be obviously synthetic (a round 2,000 deposit) while still
having the shape that catches these bugs.

Not a test module: no test_ prefix, so pytest imports it rather than collecting
it.
"""
from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

# ── The invented account ──────────────────────────────────────────

#: The one and only deposit, and the day it landed.
FUNDED_ON = date(2026, 6, 15)
DEPOSIT = 2_000.00

#: Days the US market was shut inside the range below, beyond weekends.
HOLIDAYS = (
    date(2026, 7, 3),    # Independence Day, observed
    date(2026, 9, 7),    # Labor Day
    date(2026, 11, 26),  # Thanksgiving
    date(2026, 12, 25),  # Christmas
)

#: The last day the history runs to.
LAST_DAY = date(2026, 12, 18)


def trading_days(start: date = FUNDED_ON, end: date = LAST_DAY) -> list[date]:
    """Every day the market was open between two dates, inclusive."""
    days = []
    day = start
    while day <= end:
        if day.weekday() < 5 and day not in HOLIDAYS:
            days.append(day)
        day += timedelta(days=1)
    return days


def funding() -> pd.DataFrame:
    """
    The account's funding history: one deposit, marked as a good read.

    Shaped exactly as AlpacaClient.get_funding_history() returns it.
    """
    frame = pd.DataFrame([{
        "date": FUNDED_ON.isoformat(),
        "activity_type": "CSD",
        "net_amount": DEPOSIT,
        "description": "ACH deposit",
    }])
    frame.attrs["status"] = "ok"
    frame.attrs["reason"] = None
    return frame


def _shape(index: int, total: int) -> float:
    """
    Where the account's value sits on a given trading day, as a multiplier.

    Four stretches, in order: a climb, a drawdown, a QUIET stretch that barely
    moves, and a partial recovery. The quiet stretch is the point — a window
    chosen inside it must report a small result, not an empty panel.
    """
    part = index / max(total - 1, 1)
    if part < 0.3:                      # climbing
        return 1.0 + 0.09 * (part / 0.3)
    if part < 0.5:                      # falling back
        return 1.09 - 0.14 * ((part - 0.3) / 0.2)
    if part < 0.8:                      # quiet: a few cents a day
        drift = (index % 3 - 1) * 0.0004
        return 0.95 + drift
    return 0.95 + 0.06 * ((part - 0.8) / 0.2)   # recovering


def _value_by_day() -> dict[date, float]:
    """
    What the account was worth on each trading day of its whole life.

    Computed once over the FULL calendar and then sliced, never recomputed for
    the range asked about: a broker returns the same value for the same day
    however narrow the request, and a fixture that drifts with the window turns
    every window test into a measurement of itself.
    """
    days = trading_days(FUNDED_ON, LAST_DAY)
    return {
        day: round(DEPOSIT * _shape(position, len(days)), 2)
        for position, day in enumerate(days)
    }


_VALUES = _value_by_day()


def equity_history(
    start: date = FUNDED_ON, end: date = LAST_DAY,
) -> pd.DataFrame:
    """
    Account value per trading day, as the broker records it.

    Shaped as AlpacaClient.get_portfolio_history() returns it: oldest first,
    with weekends and holidays absent rather than zero-filled, and marked as a
    good read. A day's value does not depend on the range it is asked for.
    """
    rows = [
        {"date": day, "equity": equity,
         "profit_loss": round(equity - DEPOSIT, 2)}
        for day, equity in sorted(_VALUES.items())
        if start <= day <= end
    ]
    frame = pd.DataFrame(rows)
    frame.attrs["status"] = "ok"
    frame.attrs["reason"] = None
    return frame


def positions() -> pd.DataFrame:
    """
    Four holdings with fractional quantities, as the system actually buys.

    Shaped as AlpacaClient.get_positions() returns it. One is down, so a test
    cannot pass by assuming everything is in profit.
    """
    rows = [
        # ticker, qty,      entry,   price
        ("AAA",   1.372841, 182.40,  191.05),
        ("BBB",   0.458213, 421.75,  402.10),
        ("CCC",   7.90421,   38.12,   39.88),
        ("DDD",   0.013947, 9_410.00, 9_655.50),
    ]
    records = []
    for ticker, qty, entry, price in rows:
        records.append({
            "ticker": ticker,
            "qty": qty,
            "avg_entry_price": entry,
            "current_price": price,
            "market_value": round(qty * price, 2),
            "unrealized_pl": round(qty * (price - entry), 2),
            "unrealized_plpc": (price - entry) / entry,
            "side": "long",
        })
    return pd.DataFrame(records)


def account(as_of: date = LAST_DAY) -> pd.DataFrame | dict:
    """
    The account as the broker reports it, consistent with positions().

    Cash is whatever the last recorded value leaves over once the holdings are
    counted, so "cash + holdings = account value" holds — the identity the money
    summary checks, which a hand-rolled fixture usually breaks.
    """
    history = equity_history(end=as_of)
    equity = float(history.iloc[-1]["equity"])
    previous = float(history.iloc[-2]["equity"]) if len(history) > 1 else equity
    held = float(positions()["market_value"].sum())
    return {
        "portfolio_value": equity,
        "equity": equity,
        "cash": round(equity - held, 2),
        "buying_power": round(equity - held, 2),
        "last_equity": previous,
        "daytrade_count": 0,
        "trading_blocked": False,
    }
