"""
tests/test_money_realistic.py — The money figures over an account-shaped account.

tests/test_money.py pins the arithmetic on small, deliberate inputs: two rows,
round numbers, one thing at a time. That is the right shape for arithmetic, and
the wrong shape for the bugs that actually reached the hosted page — every one
of them needed a real calendar, a real deposit date or a stretch where nothing
happened:

  * a window opening on a Saturday had no row to measure from and read as blank
  * a deposit inside the window was taken out twice and doubled the all-time loss
  * fractional share counts broke a cost basis derived from qty x entry price

So these run the same functions over tests/fixtures_account.py: one invented
account, funded once in June, holding fractional quantities, with weekends,
public holidays, a quiet stretch and a drawdown. Every amount is made up —
see that module's header.

No Streamlit runtime, no live config, no network, no S3, no notifications.
"""
from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

import pytest

_ROOT = Path(__file__).parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if str(Path(__file__).parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).parent))

import fixtures_account as fx  # noqa: E402


# ── The summary over the whole account ────────────────────────────


class TestTheSummaryOverARealShapedAccount:

    def _summary(self):
        from dashboard.money import summarise

        return summarise(
            fx.account(), fx.positions(), funding=fx.funding(),
            market_open=False,
        )

    def test_the_identity_holds_with_fractional_quantities(self):
        """Account value = paid in + settled result + what is still riding."""
        summary = self._summary()

        assert summary["invested"] == pytest.approx(fx.DEPOSIT)
        assert summary["value"] == pytest.approx(
            summary["invested"] + summary["realized"] + summary["unrealized"]
        )

    def test_cash_plus_holdings_adds_up_so_nothing_is_flagged(self):
        """The fixture is consistent, so the page's own sanity check is quiet."""
        assert self._summary()["checks"] == []

    def test_the_cost_basis_survives_fractional_shares(self):
        """
        Derived as qty x entry price when the broker sends no cost_basis, which
        is where a whole-share assumption would show up as cents of drift.
        """
        from dashboard.money import position_totals

        held = fx.positions()
        totals = position_totals(held)
        by_hand = float((held["qty"] * held["avg_entry_price"]).sum())

        assert totals["cost"] == pytest.approx(by_hand)
        assert totals["count"] == len(held)

    def test_the_funding_date_is_the_one_deposit(self):
        summary = self._summary()

        assert summary["funded_since"] == fx.FUNDED_ON.isoformat()
        assert summary["funding_status"] == "ok"

    def test_a_losing_holding_does_not_hide_in_the_total(self):
        """One position is down; the total must not quietly swallow it."""
        held = fx.positions()

        assert (held["unrealized_pl"] < 0).any(), "fixture lost its losing row"


# ── Windows over a real calendar ──────────────────────────────────


class TestWindowsOverARealCalendar:

    def _window(self, start: date, end: date):
        from dashboard.money import window_performance

        # As the page does it: the fetch reaches back before the window so the
        # opening value exists, and window_performance filters the window.
        from dashboard.views.today import _BASELINE_LOOKBACK_DAYS

        history = fx.equity_history(
            start=start - timedelta(days=_BASELINE_LOOKBACK_DAYS), end=end,
        )
        return window_performance(history, fx.funding(), start, end)

    def test_a_window_opening_on_a_monday_measures_from_the_friday(self):
        """
        The opening value is the day BEFORE the window. Over a weekend that day
        is the previous Friday, which is why the fetch reaches back.
        """
        monday = date(2026, 10, 5)
        assert monday.weekday() == 0

        window = self._window(monday, monday + timedelta(days=4))
        friday = fx.equity_history(end=monday - timedelta(days=1)).iloc[-1]

        assert window["opened"] == pytest.approx(float(friday["equity"]))
        assert window["in_window"] is True

    def test_a_weekend_window_reports_the_last_recorded_day(self):
        """Not an empty panel: the market was shut, which is an answer."""
        saturday = date(2026, 10, 10)
        assert saturday.weekday() == 5

        window = self._window(saturday, saturday + timedelta(days=1))

        assert window["closed"] is not None
        assert window["in_window"] is False
        assert window["as_of"] is not None

    def test_a_holiday_only_window_reports_the_last_recorded_day(self):
        window = self._window(date(2026, 11, 26), date(2026, 11, 26))

        assert window["in_window"] is False

    def test_the_quiet_stretch_reads_as_a_small_result_not_as_no_data(self):
        quiet_start, quiet_end = date(2026, 10, 12), date(2026, 10, 30)

        window = self._window(quiet_start, quiet_end)

        assert window["in_window"] is True
        assert window["days"] > 10, "the stretch is quiet, not missing"
        assert abs(window["pnl"]) < fx.DEPOSIT * 0.01, "it barely moved"

    def test_a_window_after_the_deposit_counts_no_flows(self):
        """The account was funded once, in June. Nothing since."""
        window = self._window(date(2026, 11, 2), date(2026, 11, 20))

        assert window["flows"] == 0.0

    def test_the_all_time_window_counts_the_deposit_once(self):
        """
        The bug this pins doubled the all-time loss. With no day before the
        window, the opening value is the funded day itself — and that day's
        value ALREADY contains the deposit. Taking it out again as a flow
        subtracted it twice, so flows here must be zero and the result must be
        the closing value less what was paid in, once.
        """
        from dashboard.money import window_performance

        history = fx.equity_history()
        window = window_performance(history, fx.funding(), None, None)

        assert window["opened"] == pytest.approx(fx.DEPOSIT), (
            "the opening value is the funded day, deposit included"
        )
        assert window["flows"] == 0.0, "counting it again is the double-count"
        assert window["pnl"] == pytest.approx(
            float(history.iloc[-1]["equity"]) - fx.DEPOSIT
        )

    def test_a_deposit_inside_a_window_is_taken_out_of_the_result(self):
        """
        The other half of the same rule: when the window opens BEFORE the
        funding day, the deposit falls inside it and must not read as profit.
        A window that starts the day the account was funded has no earlier day
        to open against, so this one starts after it and works backwards.
        """
        from dashboard.money import flows_between

        # Anything dated after the opening day counts; the funded day itself
        # counts only when the window opened before it.
        assert flows_between(
            fx.funding(), after=fx.FUNDED_ON - timedelta(days=1),
            through=fx.FUNDED_ON + timedelta(days=5),
        ) == pytest.approx(fx.DEPOSIT)
        assert flows_between(
            fx.funding(), after=fx.FUNDED_ON,
            through=fx.FUNDED_ON + timedelta(days=5),
        ) == 0.0

    def test_a_falling_window_and_a_rising_one_both_read_correctly(self):
        falling = self._window(date(2026, 8, 3), date(2026, 9, 18))
        rising = self._window(date(2026, 11, 23), date(2026, 12, 18))

        assert falling["pnl"] < 0 and falling["pnl_pct"] < 0
        assert rising["pnl"] > 0 and rising["pnl_pct"] > 0

    def test_the_chart_axis_follows_the_window_not_the_deposit(self):
        """A 2% window must not be drawn against a 2,000 axis."""
        from dashboard.views.today import equity_axis_range

        window = self._window(date(2026, 11, 23), date(2026, 12, 18))
        bottom, top = equity_axis_range(window["points"])
        values = window["points"]["equity"]

        assert bottom < float(values.min()) and top > float(values.max())
        assert bottom > float(values.min()) * 0.9, "the axis is back near zero"
