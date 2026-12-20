"""
tests/test_money.py — The money summary's arithmetic.

The dashboard used to show an account value, a daily change and a cash figure.
None of them answered "how much did I put in", "how much has it made" or "how
much is left", and a change of zero on a closed market read as a flat day rather
than as no day at all.

This pins the replacement: the identity the figures rest on, what happens when a
figure cannot be worked out, and the wording of the lines underneath. The
amounts here are made up and round — the point is the arithmetic, not any
account's balance.

Plain numbers in, plain numbers out: no Streamlit runtime, no live config, no
network, no S3, no notifications.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

_ROOT = Path(__file__).parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _account(equity=1000.0, cash=400.0, last_equity=990.0):
    return {
        "portfolio_value": equity,
        "equity": equity,
        "cash": cash,
        "last_equity": last_equity,
        "buying_power": cash,
    }


def _positions(*rows):
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame([{
        "ticker": r.get("ticker", "AAA"),
        "qty": r.get("qty", 10.0),
        "avg_entry_price": r.get("avg_entry_price", 50.0),
        "current_price": r.get("current_price", 60.0),
        "market_value": r.get("market_value", 600.0),
        "unrealized_pl": r.get("unrealized_pl", 100.0),
        "unrealized_plpc": r.get("unrealized_plpc", 0.2),
        "side": "long",
    } for r in rows])


def _funding(*rows):
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame([{
        "date": r.get("date", "2026-06-10"),
        "activity_type": r.get("activity_type", "CSD"),
        "net_amount": r.get("net_amount", 800.0),
        "description": r.get("description", ""),
    } for r in rows])


# ── 1. What was paid in ───────────────────────────────────────────


class TestNetDeposits:

    def test_no_history_reads_as_unknown_not_zero(self):
        """
        "The broker did not answer" and "you have paid in nothing" are different
        answers, and only one of them should ever show a figure.
        """
        from dashboard.money import net_deposits

        for empty in (None, pd.DataFrame()):
            result = net_deposits(empty)
            assert result["net"] is None
            assert result["since"] is None

    def test_deposits_less_withdrawals(self):
        from dashboard.money import net_deposits

        result = net_deposits(_funding(
            {"activity_type": "CSD", "net_amount": 800.0, "date": "2026-06-10"},
            {"activity_type": "CSD", "net_amount": 200.0, "date": "2026-07-01"},
            {"activity_type": "CSW", "net_amount": -300.0, "date": "2026-08-01"},
        ))

        assert result["paid_in"] == pytest.approx(1000.0)
        assert result["taken_out"] == pytest.approx(300.0)
        assert result["net"] == pytest.approx(700.0)
        assert result["since"] == "2026-06-10"

    def test_cash_journals_count_as_funding(self):
        """Some accounts are funded by journal rather than by deposit."""
        from dashboard.money import net_deposits

        result = net_deposits(_funding(
            {"activity_type": "JNLC", "net_amount": 500.0, "date": "2026-06-10"},
        ))

        assert result["net"] == pytest.approx(500.0)

    def test_a_negative_journal_counts_as_money_out(self):
        from dashboard.money import net_deposits

        result = net_deposits(_funding(
            {"activity_type": "CSD", "net_amount": 500.0, "date": "2026-06-10"},
            {"activity_type": "JNLC", "net_amount": -100.0, "date": "2026-09-01"},
        ))

        assert result["net"] == pytest.approx(400.0)

    def test_unreadable_amounts_do_not_raise(self):
        from dashboard.money import net_deposits

        result = net_deposits(pd.DataFrame([
            {"date": "2026-06-10", "activity_type": "CSD", "net_amount": "oops"},
        ]))

        assert result["net"] == pytest.approx(0.0)


# ── 2. What the positions are worth ───────────────────────────────


class TestPositionTotals:

    def test_flat_account(self):
        from dashboard.money import position_totals

        assert position_totals(_positions()) == {
            "count": 0, "value": 0.0, "cost": 0.0, "unrealized": 0.0,
        }

    def test_cost_is_derived_when_the_broker_sends_no_basis(self):
        """get_positions() sends quantity and entry price, not cost basis."""
        from dashboard.money import position_totals

        totals = position_totals(_positions(
            {"qty": 10.0, "avg_entry_price": 50.0, "market_value": 600.0,
             "unrealized_pl": 100.0},
            {"qty": 4.0, "avg_entry_price": 25.0, "market_value": 80.0,
             "unrealized_pl": -20.0},
        ))

        assert totals["count"] == 2
        assert totals["cost"] == pytest.approx(600.0)   # 10×50 + 4×25
        assert totals["value"] == pytest.approx(680.0)
        assert totals["unrealized"] == pytest.approx(80.0)

    def test_a_supplied_cost_basis_wins(self):
        from dashboard.money import position_totals

        frame = _positions({"qty": 10.0, "avg_entry_price": 50.0})
        frame["cost_basis"] = [123.0]

        assert position_totals(frame)["cost"] == pytest.approx(123.0)


# ── 3. The summary ────────────────────────────────────────────────


class TestSummarise:

    def test_the_identity_holds(self):
        """value = paid in + banked + still riding."""
        from dashboard.money import summarise

        summary = summarise(
            _account(equity=1000.0, cash=400.0),
            _positions({"market_value": 600.0, "unrealized_pl": 100.0,
                        "qty": 10.0, "avg_entry_price": 50.0}),
            funding=_funding({"net_amount": 800.0}),
            market_open=True,
        )

        assert summary["invested"] == pytest.approx(800.0)
        assert summary["value"] == pytest.approx(1000.0)
        assert summary["pnl"] == pytest.approx(200.0)
        assert summary["unrealized"] == pytest.approx(100.0)
        assert summary["realized"] == pytest.approx(100.0)
        assert (summary["invested"] + summary["realized"] + summary["unrealized"]
                == pytest.approx(summary["value"]))

    def test_percentages_are_against_the_right_base(self):
        from dashboard.money import summarise

        summary = summarise(
            _account(equity=1200.0, cash=600.0, last_equity=1000.0),
            _positions({"market_value": 600.0, "unrealized_pl": 100.0,
                        "qty": 10.0, "avg_entry_price": 50.0}),
            funding=_funding({"net_amount": 1000.0}),
            market_open=True,
        )

        # All-time against what was paid in.
        assert summary["pnl_pct"] == pytest.approx(20.0)
        # Open P&L against what the positions cost, not against the account.
        assert summary["unrealized_pct"] == pytest.approx(20.0)
        # Today against yesterday's close.
        assert summary["today"] == pytest.approx(200.0)
        assert summary["today_pct"] == pytest.approx(20.0)

    def test_a_loss_keeps_its_sign(self):
        from dashboard.money import summarise

        summary = summarise(
            _account(equity=700.0, cash=700.0),
            _positions(),
            funding=_funding({"net_amount": 1000.0}),
            market_open=True,
        )

        assert summary["pnl"] == pytest.approx(-300.0)
        assert summary["pnl_pct"] == pytest.approx(-30.0)

    def test_unknown_funding_leaves_the_result_unknown(self):
        """Without "paid in" there is no all-time result to state."""
        from dashboard.money import summarise

        summary = summarise(_account(), _positions(), funding=None, market_open=True)

        assert summary["invested"] is None
        assert summary["pnl"] is None
        assert summary["pnl_pct"] is None
        assert summary["realized"] is None
        # The live figures are still there.
        assert summary["value"] == pytest.approx(1000.0)
        assert summary["cash"] == pytest.approx(400.0)

    def test_unreachable_broker_gives_no_figures_and_says_so(self):
        from dashboard.money import summarise

        summary = summarise({}, _positions(), funding=_funding())

        assert summary["value"] is None
        assert summary["checks"]
        assert "incomplete" in summary["checks"][0]

    def test_a_closed_market_is_labelled_not_shown_as_a_flat_day(self):
        from dashboard.money import summarise

        summary = summarise(
            _account(equity=1000.0, last_equity=1000.0),
            _positions(), funding=_funding(), market_open=False,
        )

        assert summary["today_is_live"] is False
        assert summary["today_label"] == "market closed"

    def test_an_open_market_labels_the_change_as_today(self):
        from dashboard.money import summarise

        summary = summarise(_account(), _positions(), market_open=True)

        assert summary["today_is_live"] is True
        assert summary["today_label"] == "today"

    def test_cash_and_positions_that_do_not_add_up_are_flagged(self):
        from dashboard.money import summarise

        summary = summarise(
            _account(equity=1000.0, cash=100.0),
            _positions({"market_value": 200.0}),
            funding=_funding(),
        )

        assert any("settling" in note for note in summary["checks"])

    def test_figures_that_add_up_are_not_flagged(self):
        from dashboard.money import summarise

        summary = summarise(
            _account(equity=1000.0, cash=400.0),
            _positions({"market_value": 600.0}),
            funding=_funding(),
        )

        assert summary["checks"] == []


# ── 4. The benchmark ──────────────────────────────────────────────


class TestBenchmark:

    def test_return_between_two_prices(self):
        from dashboard.money import benchmark_return

        assert benchmark_return(100.0, 110.0) == pytest.approx(10.0)
        assert benchmark_return(100.0, 90.0) == pytest.approx(-10.0)

    @pytest.mark.parametrize("start,now", [
        (None, 110.0), (100.0, None), (0.0, 110.0), ("x", 110.0),
    ])
    def test_a_missing_or_impossible_price_gives_nothing(self, start, now):
        from dashboard.money import benchmark_return

        assert benchmark_return(start, now) is None

    def test_the_comparison_is_the_difference_in_points(self):
        from dashboard.money import summarise

        summary = summarise(
            _account(equity=1200.0, cash=1200.0),
            _positions(),
            funding=_funding({"net_amount": 1000.0}),
            benchmark_pct=8.0,
        )

        assert summary["pnl_pct"] == pytest.approx(20.0)
        assert summary["vs_benchmark_pct"] == pytest.approx(12.0)

    def test_no_benchmark_means_no_comparison(self):
        from dashboard.money import summarise

        summary = summarise(_account(), _positions(), funding=_funding())

        assert summary["benchmark_pct"] is None
        assert summary["vs_benchmark_pct"] is None


# ── 5. The sentences under the figures ────────────────────────────


class TestMoneyLines:

    def _summary(self, **over):
        from dashboard.money import summarise

        base = dict(
            account=_account(equity=1000.0, cash=400.0),
            positions=_positions({"market_value": 600.0, "unrealized_pl": 100.0,
                                  "qty": 10.0, "avg_entry_price": 50.0}),
            funding=_funding({"net_amount": 800.0}),
            market_open=True,
        )
        base.update(over)
        return summarise(**base)

    def test_it_says_when_the_money_went_in(self):
        from dashboard.views.today import money_lines

        lines = money_lines(self._summary())

        assert any("since 2026-06-10" in line for line in lines)

    def test_it_splits_what_is_settled_from_what_still_moves(self):
        """Said without the trading words: "banked", "riding", "unrealised"."""
        from dashboard.views.today import money_lines

        lines = " ".join(money_lines(self._summary()))

        assert "settled" in lines and "still hold" in lines
        for jargon in ("banked", "riding", "unrealis", "unrealiz", "P&L"):
            assert jargon not in lines

    def test_a_read_that_failed_is_reported_as_an_error_not_a_caption(self):
        """
        The captions describe figures that exist. A missing figure is
        money_problem()'s business, and the page shows it with the weight of an
        error — see TestTheFailureIsReportedNotPapredOver.
        """
        from dashboard.views.today import money_lines, money_problem

        refused = pd.DataFrame()
        refused.attrs["status"] = "error"
        refused.attrs["reason"] = "403 forbidden"
        summary = self._summary(funding=refused)

        assert money_problem(summary) is not None
        assert not any("403 forbidden" in line for line in money_lines(summary))
        assert not any("Paid in since" in line for line in money_lines(summary))

    def test_it_says_the_market_is_closed_rather_than_showing_a_flat_day(self):
        from dashboard.views.today import money_lines

        lines = " ".join(money_lines(self._summary(market_open=False)))

        assert "Markets are closed" in lines

    def test_an_open_market_adds_no_such_line(self):
        from dashboard.views.today import money_lines

        lines = " ".join(money_lines(self._summary(market_open=True)))

        assert "Markets are closed" not in lines

    def test_it_says_how_the_account_did_against_the_market(self):
        """Not "SPY", not "pts" — a sentence a first-time reader can act on."""
        from dashboard.views.today import money_lines

        lines = " ".join(money_lines(self._summary(benchmark_pct=8.0)))

        assert "better than the market" in lines
        assert "S&P 500" in lines or "the market" in lines
        assert "SPY" not in lines and " pts" not in lines

    def test_being_behind_the_market_is_said_plainly(self):
        from dashboard.views.today import money_lines

        lines = " ".join(money_lines(self._summary(benchmark_pct=40.0)))

        assert "worse than the market" in lines

    def test_the_checks_are_passed_through(self):
        from dashboard.views.today import money_lines

        summary = self._summary(account=_account(equity=1000.0, cash=50.0))
        lines = money_lines(summary)

        assert summary["checks"]
        assert summary["checks"][0] in lines


# ── 6. Reading the funding history from the broker ────────────────


class TestFundingHistoryCall:
    """
    AlpacaClient.get_funding_history() against a fake client: alpaca-py has no
    model for the activities endpoint, so the call is made by hand and the
    paging and failure behaviour are worth pinning. No network.
    """

    def _client(self, pages):
        from unittest.mock import MagicMock

        from src.ingestion.alpaca_client import AlpacaClient

        client = AlpacaClient.__new__(AlpacaClient)
        trading = MagicMock()
        trading.get.side_effect = pages
        client._trading_client = trading
        return client, trading

    def test_rows_come_back_oldest_first(self):
        client, _ = self._client([[
            {"date": "2026-07-01", "activity_type": "CSD", "net_amount": "200",
             "description": "later"},
            {"date": "2026-06-10", "activity_type": "CSD", "net_amount": "800",
             "description": "first"},
        ]])

        frame = client.get_funding_history()

        assert list(frame["date"]) == ["2026-06-10", "2026-07-01"]
        assert frame["net_amount"].tolist() == [800.0, 200.0]

    def test_an_empty_history_is_an_empty_frame(self):
        # One answer per shape the call is asked in: the combined query, then
        # one path per funding type.
        client, _ = self._client([[], [], [], []])

        assert client.get_funding_history().empty

    def test_a_failure_returns_empty_rather_than_raising(self):
        """The dashboard must render without this; it is context, not state."""
        client, trading = self._client(None)
        trading.get.side_effect = RuntimeError("no")

        assert client.get_funding_history().empty

    def test_paging_stops_at_the_limit(self):
        full_page = [{"date": "2026-06-10", "activity_type": "CSD",
                      "net_amount": "1", "description": "", "id": "x"}] * 100
        client, trading = self._client([full_page] * 5)

        frame = client.get_funding_history(max_pages=3)

        assert trading.get.call_count == 3
        assert len(frame) == 300

    def test_it_asks_only_for_cash_movements(self):
        client, trading = self._client([[], [], [], []])

        client.get_funding_history()

        _path, params = trading.get.call_args_list[0][0]
        assert "CSD" in params["activity_types"]
        assert "CSW" in params["activity_types"]
        # The per-type retry asks for those same types and nothing else.
        retried = [call[0][0] for call in trading.get.call_args_list[1:]]
        assert retried == [f"/account/activities/{t}"
                           for t in client.FUNDING_TYPES]


# ── 7. A window of time ───────────────────────────────────────────
#
# "How did I do last week" is a different question from "how am I doing", and
# answering it means taking out any money paid in or taken out during the week,
# or a deposit reads as a profit.


def _history(*pairs):
    """(date string, equity) pairs, as the broker's history comes back."""
    import datetime as dt

    if not pairs:
        return pd.DataFrame()
    return pd.DataFrame([{
        "date": dt.date.fromisoformat(day),
        "equity": equity,
        "profit_loss": 0.0,
    } for day, equity in pairs])


class TestPeriodBounds:

    def test_the_presets_cover_what_the_picker_offers(self):
        from dashboard.money import PERIODS

        labels = [label for label, _ in PERIODS]
        assert labels == ["1 day", "7 days", "30 days", "3 months",
                          "Year to date", "All time", "Custom"]

    def test_day_counts(self):
        import datetime as dt

        from dashboard.money import period_bounds

        today = dt.date(2026, 12, 20)
        assert period_bounds("7 days", today) == (dt.date(2026, 12, 13), today)
        assert period_bounds("30 days", today) == (dt.date(2026, 11, 20), today)

    def test_year_to_date_starts_in_january(self):
        import datetime as dt

        from dashboard.money import period_bounds

        start, end = period_bounds("Year to date", dt.date(2026, 12, 20))
        assert start == dt.date(2026, 1, 1)
        assert end == dt.date(2026, 12, 20)

    def test_all_time_has_no_start(self):
        import datetime as dt

        from dashboard.money import period_bounds

        assert period_bounds("All time", dt.date(2026, 12, 20))[0] is None

    def test_an_unknown_label_does_not_raise(self):
        import datetime as dt

        from dashboard.money import period_bounds

        assert period_bounds("nonsense", dt.date(2026, 12, 20))[0] is None


class TestFlowsBetween:

    def test_only_deposits_inside_the_window_count(self):
        import datetime as dt

        from dashboard.money import flows_between

        funding = _funding(
            {"date": "2026-06-10", "net_amount": 500.0},
            {"date": "2026-12-15", "net_amount": 200.0},
        )

        assert flows_between(funding, dt.date(2026, 12, 12),
                             dt.date(2026, 12, 20)) == pytest.approx(200.0)

    def test_the_opening_day_is_excluded_and_the_closing_day_included(self):
        """
        Money that arrived on the day the opening value was recorded is already
        inside that value. Counting it again is what doubled the all-time loss.
        """
        import datetime as dt

        from dashboard.money import flows_between

        funding = _funding({"date": "2026-12-13", "net_amount": 100.0})

        # Opening value dated the 13th: that day's deposit is already in it.
        assert flows_between(funding, dt.date(2026, 12, 13),
                             dt.date(2026, 12, 20)) == pytest.approx(0.0)
        # Opening value dated the 12th: the deposit came after it.
        assert flows_between(funding, dt.date(2026, 12, 12),
                             dt.date(2026, 12, 20)) == pytest.approx(100.0)
        # Closing day included, later days excluded.
        assert flows_between(funding, dt.date(2026, 12, 12),
                             dt.date(2026, 12, 13)) == pytest.approx(100.0)
        assert flows_between(funding, dt.date(2026, 12, 12),
                             dt.date(2026, 12, 12)) == pytest.approx(0.0)

    def test_withdrawals_subtract(self):
        import datetime as dt

        from dashboard.money import flows_between

        funding = _funding(
            {"date": "2026-12-15", "net_amount": 200.0},
            {"date": "2026-12-16", "activity_type": "CSW", "net_amount": -50.0},
        )

        assert flows_between(funding, dt.date(2026, 12, 12),
                             dt.date(2026, 12, 20)) == pytest.approx(150.0)

    def test_no_history_is_no_flows(self):
        from dashboard.money import flows_between

        assert flows_between(None, None, None) == 0.0
        assert flows_between(pd.DataFrame(), None, None) == 0.0


class TestWindowPerformance:

    def test_the_baseline_is_the_day_before_the_window(self):
        """Otherwise the window's first day's move is silently thrown away."""
        import datetime as dt

        from dashboard.money import window_performance

        window = window_performance(
            _history(("2026-12-12", 1000.0), ("2026-12-13", 1050.0),
                     ("2026-12-14", 1100.0)),
            funding=_funding(),
            start=dt.date(2026, 12, 13),
            end=dt.date(2026, 12, 14),
        )

        assert window["opened"] == pytest.approx(1000.0)
        assert window["closed"] == pytest.approx(1100.0)
        assert window["pnl"] == pytest.approx(100.0)
        assert window["pnl_pct"] == pytest.approx(10.0)

    def test_a_deposit_inside_the_window_is_not_profit(self):
        import datetime as dt

        from dashboard.money import window_performance

        window = window_performance(
            _history(("2026-12-12", 1000.0), ("2026-12-14", 1300.0)),
            funding=_funding({"date": "2026-12-13", "net_amount": 200.0}),
            start=dt.date(2026, 12, 13),
            end=dt.date(2026, 12, 14),
        )
        assert window["opened"] == pytest.approx(1000.0)

        assert window["flows"] == pytest.approx(200.0)
        assert window["pnl"] == pytest.approx(100.0)   # 300 of the rise was new money
        assert window["pnl_pct"] == pytest.approx(10.0)

    def test_a_withdrawal_inside_the_window_is_not_a_loss(self):
        import datetime as dt

        from dashboard.money import window_performance

        window = window_performance(
            _history(("2026-12-12", 1000.0), ("2026-12-14", 950.0)),
            funding=_funding({"date": "2026-12-13", "activity_type": "CSW",
                              "net_amount": -100.0}),
            start=dt.date(2026, 12, 13),
            end=dt.date(2026, 12, 14),
        )

        assert window["pnl"] == pytest.approx(50.0)

    def test_without_a_start_the_first_point_opens_the_window(self):
        from dashboard.money import window_performance

        window = window_performance(
            _history(("2026-06-10", 0.0), ("2026-06-11", 400.0),
                     ("2026-12-14", 500.0)),
            funding=_funding({"date": "2026-06-11", "net_amount": 400.0}),
        )

        assert window["opened"] == pytest.approx(0.0)
        assert window["closed"] == pytest.approx(500.0)
        # The account started empty, so the money paid in is the base.
        assert window["base"] == pytest.approx(400.0)
        assert window["pnl"] == pytest.approx(100.0)
        assert window["pnl_pct"] == pytest.approx(25.0)

    def test_the_opening_deposit_is_not_subtracted_twice(self):
        """
        The bug: all time opened on the day the account was funded, so the
        opening value already held the deposit — and the deposit was taken off
        the result as well, roughly doubling the reported loss.
        """
        from dashboard.money import window_performance

        window = window_performance(
            _history(("2026-06-10", 500.0), ("2026-12-14", 450.0)),
            funding=_funding({"date": "2026-06-10", "net_amount": 500.0}),
        )

        assert window["flows"] == pytest.approx(0.0)
        assert window["pnl"] == pytest.approx(-50.0)       # not -550.0
        assert window["pnl_pct"] == pytest.approx(-10.0)   # not -110.0

    def test_a_window_with_no_trading_falls_back_to_the_last_recorded_day(self):
        """
        A weekend "1 day" used to render an empty panel, which read as broken.
        It now reports the most recent day the broker has, and says so.
        """
        import datetime as dt

        from dashboard.money import window_performance

        window = window_performance(
            _history(("2026-12-17", 1000.0), ("2026-12-18", 1020.0)),
            funding=_funding(),
            start=dt.date(2026, 12, 19),   # Saturday
            end=dt.date(2026, 12, 20),     # Sunday
        )

        assert window["in_window"] is False
        assert window["as_of"] == dt.date(2026, 12, 18)
        assert window["opened"] == pytest.approx(1000.0)
        assert window["closed"] == pytest.approx(1020.0)
        assert window["pnl"] == pytest.approx(20.0)
        assert window["days"] == 0

    def test_a_window_with_trading_is_marked_as_such(self):
        import datetime as dt

        from dashboard.money import window_performance

        window = window_performance(
            _history(("2026-12-17", 1000.0), ("2026-12-18", 1020.0)),
            start=dt.date(2026, 12, 18), end=dt.date(2026, 12, 18),
        )

        assert window["in_window"] is True
        assert window["as_of"] == dt.date(2026, 12, 18)

    def test_a_window_entirely_before_the_history_has_nothing_to_show(self):
        import datetime as dt

        from dashboard.money import window_performance

        window = window_performance(
            _history(("2026-12-17", 1000.0)),
            start=dt.date(2026, 1, 1), end=dt.date(2026, 1, 31),
        )

        assert window["closed"] is None

    def test_no_history_at_all(self):
        from dashboard.money import window_performance

        for empty in (None, pd.DataFrame()):
            assert window_performance(empty)["pnl"] is None

    def test_the_points_are_the_window_only(self):
        import datetime as dt

        from dashboard.money import window_performance

        window = window_performance(
            _history(("2026-12-10", 900.0), ("2026-12-13", 1000.0),
                     ("2026-12-14", 1100.0)),
            start=dt.date(2026, 12, 13), end=dt.date(2026, 12, 14),
        )

        assert window["days"] == 2
        assert list(window["points"]["equity"]) == [1000.0, 1100.0]


class TestPeriodLines:

    def _window(self, **over):
        import datetime as dt

        from dashboard.money import window_performance

        base = dict(
            history=_history(("2026-12-12", 1000.0), ("2026-12-14", 1100.0)),
            funding=_funding(),
            start=dt.date(2026, 12, 13),
            end=dt.date(2026, 12, 14),
        )
        base.update(over)
        return window_performance(**base)

    def test_it_names_money_paid_in_during_the_window(self):
        from dashboard.views.today import period_lines

        window = self._window(
            funding=_funding({"date": "2026-12-13", "net_amount": 200.0})
        )
        lines = " ".join(period_lines(window, "7 days"))

        assert "paid in" in lines and "not counted as profit" in lines

    def test_it_names_money_taken_out(self):
        from dashboard.views.today import period_lines

        window = self._window(
            funding=_funding({"date": "2026-12-13", "activity_type": "CSW",
                              "net_amount": -100.0})
        )

        assert any("taken out" in line for line in period_lines(window, "7 days"))

    def test_a_quiet_window_says_nothing_about_flows(self):
        from dashboard.views.today import period_lines

        lines = " ".join(period_lines(self._window(), "7 days"))

        assert "paid in" not in lines and "taken out" not in lines

    def test_it_says_how_many_trading_days_it_had(self):
        from dashboard.views.today import period_lines

        assert any("trading day" in line
                   for line in period_lines(self._window(), "7 days"))

    def test_a_shut_market_is_explained_and_dated(self):
        import datetime as dt

        from dashboard.views.today import period_lines

        window = self._window(
            start=dt.date(2026, 12, 19), end=dt.date(2026, 12, 20),
        )
        lines = " ".join(period_lines(window, "1 day"))

        assert "Nothing traded in this window" in lines
        assert "14 Dec" in lines      # the last day the stub history holds


# ── 8. The positions table ────────────────────────────────────────


class TestPositionsTable:

    def _rows(self):
        from dashboard.views.today import position_rows

        frame = pd.DataFrame([{
            "ticker": "AAA", "qty": 2.5, "avg_entry_price": 40.0,
            "current_price": 50.0, "market_value": 125.0,
            "unrealized_pl": 25.0, "unrealized_plpc": 0.25, "side": "long",
        }, {
            "ticker": "BBB", "qty": 3.0, "avg_entry_price": 20.0,
            "current_price": 18.0, "market_value": 54.0,
            "unrealized_pl": -6.0, "unrealized_plpc": -0.1, "side": "long",
        }])
        return position_rows(frame, trailing={"BBB": {"stop_price": 17.0}})

    def test_rows_carry_what_was_paid_the_value_and_the_money_result(self):
        rows = {r["ticker"]: r for r in self._rows()}

        assert rows["AAA"]["entry"] == pytest.approx(40.0)
        assert rows["AAA"]["value"] == pytest.approx(125.0)
        assert rows["AAA"]["pnl"] == pytest.approx(25.0)
        assert rows["BBB"]["pnl"] == pytest.approx(-6.0)

    def test_value_and_result_are_derived_when_the_broker_omits_them(self):
        from dashboard.views.today import position_rows

        rows = position_rows(pd.DataFrame([{
            "ticker": "AAA", "qty": 2.0, "avg_entry_price": 40.0,
            "current_price": 50.0,
        }]))

        assert rows[0]["value"] == pytest.approx(100.0)
        assert rows[0]["pnl"] == pytest.approx(20.0)

    def test_the_columns_read_left_to_right_as_a_sentence(self):
        from dashboard.views.today import positions_table

        table = positions_table(self._rows())

        assert list(table.columns) == [
            "Ticker", "Shares", "Paid", "Price", "Value", "P&L", "P&L %",
            "Stop", "To stop", "Target", "To target",
        ]

    def test_fractional_shares_are_cut_to_two_places(self):
        from dashboard.views.today import positions_table

        table = positions_table(self._rows())
        shares = dict(zip(table["Ticker"], table["Shares"]))

        assert shares["AAA"] == "2.50"
        assert shares["BBB"] == "3"      # a whole number stays whole

    def test_money_results_carry_their_sign(self):
        from dashboard.views.today import positions_table

        table = positions_table(self._rows())
        pnl = dict(zip(table["Ticker"], table["P&L"]))

        assert pnl["AAA"].startswith("+")
        assert pnl["BBB"].startswith("−")

    def test_an_unknown_figure_is_a_dash_not_a_zero(self):
        from dashboard.views.today import position_rows, positions_table

        table = positions_table(position_rows(pd.DataFrame([{
            "ticker": "AAA", "qty": None, "current_price": None,
        }])))

        assert table["Shares"].iloc[0] == "—"
        assert table["Paid"].iloc[0] == "—"
        assert table["P&L"].iloc[0] == "—"

    def test_an_empty_table_is_empty(self):
        from dashboard.views.today import positions_table

        assert positions_table([]).empty

    @pytest.mark.parametrize("text,expected_colour", [
        ("+$10.00", "gain"), ("−$10.00", "loss"), ("-$10.00", "loss"),
        ("—", "none"), ("$10.00", "none"),
    ])
    def test_gains_are_green_and_losses_red(self, text, expected_colour):
        from dashboard.views.today import GAIN_COLOUR, LOSS_COLOUR, sign_colour

        style = sign_colour(text)
        assert style == {"gain": GAIN_COLOUR, "loss": LOSS_COLOUR,
                         "none": ""}[expected_colour]

    def test_only_the_result_columns_are_coloured(self):
        """Price and stop are facts, not outcomes; colour would mislead."""
        from dashboard.views.today import SIGNED_COLUMNS, style_positions

        styled = style_positions(positions_table_for_style())

        assert set(SIGNED_COLUMNS) == {"P&L", "P&L %"}
        assert list(styled.data.columns) == list(positions_table_for_style().columns)


def positions_table_for_style() -> pd.DataFrame:
    from dashboard.views.today import position_rows, positions_table

    return positions_table(position_rows(pd.DataFrame([{
        "ticker": "AAA", "qty": 1.0, "avg_entry_price": 10.0,
        "current_price": 11.0, "market_value": 11.0, "unrealized_pl": 1.0,
        "unrealized_plpc": 0.1, "side": "long",
    }])))


class TestPortfolioHistoryCall:
    """AlpacaClient.get_portfolio_history() against a fake client. No network."""

    def _client(self, history):
        from unittest.mock import MagicMock

        from src.ingestion.alpaca_client import AlpacaClient

        client = AlpacaClient.__new__(AlpacaClient)
        trading = MagicMock()
        trading.get_portfolio_history.return_value = history
        client._trading_client = trading
        return client, trading

    def test_empty_days_are_dropped(self):
        """The broker reports days it has nothing for as zero."""
        import datetime as dt
        from types import SimpleNamespace

        stamps = [int(dt.datetime(2026, 12, d, 12, 0).timestamp()) for d in (12, 13, 14)]
        client, _ = self._client(SimpleNamespace(
            timestamp=stamps, equity=[1000.0, 0.0, 1100.0],
            profit_loss=[0.0, 0.0, 100.0],
        ))

        frame = client.get_portfolio_history()

        assert len(frame) == 2
        assert list(frame["equity"]) == [1000.0, 1100.0]

    def test_no_history_is_an_empty_frame(self):
        from types import SimpleNamespace

        client, _ = self._client(SimpleNamespace(timestamp=[], equity=[],
                                                 profit_loss=[]))

        assert client.get_portfolio_history().empty

    def test_a_failure_returns_empty_rather_than_raising(self):
        client, trading = self._client(None)
        trading.get_portfolio_history.side_effect = RuntimeError("no")

        assert client.get_portfolio_history().empty

    def test_a_custom_window_is_asked_for_by_date(self):
        import datetime as dt
        from types import SimpleNamespace

        client, trading = self._client(SimpleNamespace(timestamp=[], equity=[],
                                                       profit_loss=[]))

        client.get_portfolio_history(start=dt.date(2026, 12, 13),
                                     end=dt.date(2026, 12, 20))

        request = trading.get_portfolio_history.call_args[0][0]
        assert request.start.date() == dt.date(2026, 12, 13)
        assert request.period is None


class TestHistoryLookback:
    """
    The window's opening value is the day before it starts, so the fetch has to
    reach back past the window — a Monday window must see over the weekend.
    Without this, "1 day" measured from its own only data point and read as no
    change at all.
    """

    def _fake_client(self, calls):
        class _Fake:
            def __init__(self, *_a, **_k):
                pass

            def get_portfolio_history(self, period=None, timeframe="1D",
                                      start=None, end=None):
                calls.append({"period": period, "start": start, "end": end})
                return pd.DataFrame()

        return _Fake

    def test_the_fetch_starts_before_the_window(self, monkeypatch):
        import datetime as dt

        import src.ingestion.alpaca_client as alpaca_module
        from dashboard.views.today import _BASELINE_LOOKBACK_DAYS, _load_history

        calls: list = []
        monkeypatch.setattr(alpaca_module, "AlpacaClient", self._fake_client(calls))

        start, end = dt.date(2026, 12, 14), dt.date(2026, 12, 20)
        _load_history.clear()
        _load_history(start, end)

        assert calls, "no history was requested"
        assert calls[0]["start"] == start - dt.timedelta(days=_BASELINE_LOOKBACK_DAYS)
        assert calls[0]["end"] == end
        assert _BASELINE_LOOKBACK_DAYS >= 4, "must reach over a long weekend"

    def test_all_time_asks_for_everything(self, monkeypatch):
        import src.ingestion.alpaca_client as alpaca_module
        from dashboard.views.today import _load_history

        calls: list = []
        monkeypatch.setattr(alpaca_module, "AlpacaClient", self._fake_client(calls))

        _load_history.clear()
        _load_history(None, None)

        assert calls[0]["period"] == "all"
        assert calls[0]["start"] is None

    def test_a_broken_broker_call_gives_an_empty_frame_and_says_why(
        self, monkeypatch,
    ):
        import datetime as dt

        import src.ingestion.alpaca_client as alpaca_module
        from dashboard.views.today import _load_history

        class _Broken:
            def __init__(self, *_a, **_k):
                raise RuntimeError("no")

        monkeypatch.setattr(alpaca_module, "AlpacaClient", _Broken)
        _load_history.clear()

        frame, status, reason = _load_history(
            dt.date(2026, 12, 14), dt.date(2026, 12, 20)
        )

        assert frame.empty
        assert status == "error", "a crash must not read as an empty account"
        assert "no" in (reason or "")


# ── 9. When the funding history cannot be had ─────────────────────
#
# The hosted dashboard showed "paid in" and the overall result as dashes with
# "could not read the funding history", while every live figure rendered. The
# call is separate from the rest, so it can fail on its own — and an account the
# broker records no deposits for looked identical to a refused request.


class TestFundingStatus:

    def test_a_refused_call_is_marked_as_refused(self):
        from unittest.mock import MagicMock

        from src.ingestion.alpaca_client import AlpacaClient

        client = AlpacaClient.__new__(AlpacaClient)
        client._trading_client = MagicMock()
        client._trading_client.get.side_effect = RuntimeError("403 forbidden")

        frame = client.get_funding_history()

        assert frame.empty
        assert frame.attrs["status"] == "error"
        assert "403" in frame.attrs["reason"]

    def test_an_account_with_no_deposits_is_marked_as_empty(self):
        from unittest.mock import MagicMock

        from src.ingestion.alpaca_client import AlpacaClient

        client = AlpacaClient.__new__(AlpacaClient)
        client._trading_client = MagicMock()
        client._trading_client.get.return_value = []

        frame = client.get_funding_history()

        assert frame.empty
        assert frame.attrs["status"] == "empty"
        assert frame.attrs.get("reason") is None

    def test_a_good_call_is_marked_ok(self):
        from unittest.mock import MagicMock

        from src.ingestion.alpaca_client import AlpacaClient

        client = AlpacaClient.__new__(AlpacaClient)
        client._trading_client = MagicMock()
        client._trading_client.get.return_value = [
            {"date": "2026-06-10", "activity_type": "CSD", "net_amount": "500",
             "description": ""},
        ]

        assert client.get_funding_history().attrs["status"] == "ok"

    def test_the_reason_survives_the_dashboard_cache(self):
        """st.cache_data pickles what a loader returns; attrs must survive it."""
        import pickle

        frame = pd.DataFrame()
        frame.attrs["status"] = "error"
        frame.attrs["reason"] = "403 forbidden"

        assert pickle.loads(pickle.dumps(frame)).attrs["reason"] == "403 forbidden"

    def test_net_deposits_passes_the_status_through(self):
        from dashboard.money import net_deposits

        refused = pd.DataFrame()
        refused.attrs["status"] = "error"
        refused.attrs["reason"] = "403 forbidden"

        result = net_deposits(refused)

        assert result["net"] is None
        assert result["status"] == "error"
        assert result["reason"] == "403 forbidden"

    def test_an_unmarked_empty_frame_reads_as_unknown(self):
        from dashboard.money import net_deposits

        assert net_deposits(pd.DataFrame())["status"] == "unknown"
        assert net_deposits(None)["status"] == "unknown"


class TestNothingStandsInForPaidIn:
    """
    There used to be two stand-ins here: the first value the account was ever
    recorded at, and cash plus cost basis. Both are gone. A figure that looks
    like the answer and is not one is worse than no figure, because everything
    derived from "paid in" inherits the error and nobody goes looking for a
    cause. When the deposit records cannot be read, the page says so.
    """

    def test_an_unreadable_funding_history_leaves_paid_in_empty(self):
        from dashboard.money import summarise

        refused = pd.DataFrame()
        refused.attrs["status"] = "error"
        refused.attrs["reason"] = "403 forbidden"

        summary = summarise(
            _account(equity=1000.0, cash=1000.0),
            _positions({"market_value": 600.0, "unrealized_pl": 100.0,
                        "qty": 10.0, "avg_entry_price": 50.0}),
            funding=refused,
        )

        assert summary["invested"] is None
        assert summary["pnl"] is None, "a result needs a real figure to come from"
        assert summary["pnl_pct"] is None
        # The live figures beside it are untouched.
        assert summary["value"] == pytest.approx(1000.0)
        assert summary["unrealized"] == pytest.approx(100.0)

    def test_an_account_with_no_deposit_records_invents_nothing_either(self):
        from dashboard.money import summarise

        none_recorded = pd.DataFrame()
        none_recorded.attrs["status"] = "empty"

        summary = summarise(_account(), _positions(), funding=none_recorded)

        assert summary["invested"] is None
        assert summary["pnl"] is None

    def test_summarise_takes_no_stand_in_arguments(self):
        """A caller cannot reintroduce one by passing it in."""
        import inspect

        from dashboard.money import summarise

        names = set(inspect.signature(summarise).parameters)

        assert not {"invested_estimate", "invested_last_resort"} & names

    def test_the_old_stand_in_helpers_are_gone(self):
        import dashboard.money as money

        assert not hasattr(money, "paid_in_estimate")
        assert not hasattr(money, "paid_in_from_holdings")

    def test_real_deposit_records_still_answer(self):
        from dashboard.money import summarise

        summary = summarise(
            _account(equity=1000.0, cash=1000.0), _positions(),
            funding=_funding({"net_amount": 900.0}),
        )

        assert summary["invested"] == pytest.approx(900.0)
        assert summary["pnl"] == pytest.approx(100.0)


# ── 11. When BOTH broker reads come back empty ────────────────────
#
# The hosted dashboard showed "paid in" and the overall result as dashes beside
# a live account value, with "the broker records no deposits for this account",
# while the period picker said there was no equity history. Both of those read
# like answers from the broker. They are also exactly what a crashed call, or a
# container running an older src.ingestion in memory, looks like — because the
# loaders swallowed the exception and returned a bare frame. These pin the
# difference, the second shape each read is asked in, and the figure that now
# stands in rather than a dash.


class _Recorder:
    """A trading client that records the paths it was asked for."""

    def __init__(self, answers: dict):
        self.answers = answers
        self.paths: list[str] = []

    def get(self, path, data=None):
        self.paths.append(path)
        answer = self.answers.get(path, [])
        return answer() if callable(answer) else answer


def _client(trading):
    from src.ingestion.alpaca_client import AlpacaClient

    client = AlpacaClient.__new__(AlpacaClient)
    client._trading_client = trading
    return client


class TestFundingHistoryAsksTwice:

    def test_an_empty_combined_query_is_retried_per_type(self):
        """
        The one-request form returning nothing is not proof of an unfunded
        account — the same question on each type's own path may answer.
        """
        recorder = _Recorder({
            "/account/activities": [],
            "/account/activities/CSD": [
                {"date": "2026-06-10", "activity_type": "CSD",
                 "net_amount": "500", "description": ""},
            ],
        })

        frame = _client(recorder).get_funding_history()

        assert frame.attrs["status"] == "ok"
        assert len(frame) == 1
        assert "/account/activities/CSD" in recorder.paths

    def test_a_good_combined_query_asks_nothing_more(self):
        recorder = _Recorder({
            "/account/activities": [
                {"date": "2026-06-10", "activity_type": "CSD",
                 "net_amount": "500", "description": ""},
            ],
        })

        _client(recorder).get_funding_history()

        assert recorder.paths == ["/account/activities"]

    def test_every_form_empty_still_reads_as_empty(self):
        recorder = _Recorder({})

        frame = _client(recorder).get_funding_history()

        assert frame.attrs["status"] == "empty"
        assert frame.attrs.get("reason") is None


class TestPortfolioHistoryStatus:

    def _history(self, points: int):
        class _History:
            timestamp = [1_765_000_000 + i * 86_400 for i in range(points)]
            equity = [500.0 + i for i in range(points)]
            profit_loss = [0.0] * points
        return _History()

    def test_a_refused_call_is_marked_as_refused(self):
        from unittest.mock import MagicMock

        trading = MagicMock()
        trading.get_portfolio_history.side_effect = RuntimeError("403 forbidden")

        frame = _client(trading).get_portfolio_history(period="all")

        assert frame.empty
        assert frame.attrs["status"] == "error"
        assert "403" in frame.attrs["reason"]

    def test_a_good_call_is_marked_ok(self):
        from unittest.mock import MagicMock

        trading = MagicMock()
        trading.get_portfolio_history.return_value = self._history(3)

        frame = _client(trading).get_portfolio_history(period="all")

        assert frame.attrs["status"] == "ok"
        assert len(frame) == 3

    def test_an_empty_period_is_retried_as_a_date_range(self):
        """
        A period the account answers with nothing is asked again as explicit
        dates — the same question in the other shape the API accepts.
        """
        from unittest.mock import MagicMock

        trading = MagicMock()
        answers = [self._history(0), self._history(2)]
        trading.get_portfolio_history.side_effect = lambda _r: answers.pop(0)

        frame = _client(trading).get_portfolio_history(period="all")

        assert frame.attrs["status"] == "ok"
        assert len(frame) == 2
        requests = [c.args[0] for c in trading.get_portfolio_history.call_args_list]
        assert requests[0].period == "all" and requests[0].start is None
        assert requests[1].start is not None, "the retry must carry dates"

    def test_a_window_request_is_not_retried_as_something_wider(self):
        """A window that is genuinely quiet must not silently widen itself."""
        import datetime as dt
        from unittest.mock import MagicMock

        trading = MagicMock()
        trading.get_portfolio_history.return_value = self._history(0)

        frame = _client(trading).get_portfolio_history(
            start=dt.date(2026, 12, 14), end=dt.date(2026, 12, 20),
        )

        assert frame.attrs["status"] == "empty"
        assert trading.get_portfolio_history.call_count == 1


class TestLoadersSayWhyTheyAreEmpty:

    def test_a_crashed_funding_loader_is_an_error_not_an_empty_account(
        self, monkeypatch,
    ):
        import src.ingestion.alpaca_client as alpaca_module
        from dashboard.views.today import _load_funding

        class _Broken:
            def __init__(self, *_a, **_k):
                raise AttributeError("get_funding_history")

        monkeypatch.setattr(alpaca_module, "AlpacaClient", _Broken)
        _load_funding.clear()

        frame, status, reason = _load_funding()

        assert frame.empty
        assert status == "error"
        assert "get_funding_history" in (reason or "")

    def test_the_status_comes_back_beside_the_frame(self, monkeypatch):
        """
        Not only in DataFrame.attrs: the difference between "no deposits" and
        "the call failed" is too important to rest on what a cache preserves.
        """
        import src.ingestion.alpaca_client as alpaca_module
        from dashboard.views.today import _load_funding

        class _Fake:
            def __init__(self, *_a, **_k):
                pass

            def get_funding_history(self):
                frame = pd.DataFrame()
                frame.attrs["status"] = "empty"
                return frame

        monkeypatch.setattr(alpaca_module, "AlpacaClient", _Fake)
        _load_funding.clear()

        assert _load_funding()[1] == "empty"


class TestStaleBrokerModule:

    def test_a_client_without_the_newer_reads_is_reported(self, monkeypatch):
        import src.ingestion.alpaca_client as alpaca_module
        from dashboard.data_access import broker_module_mismatch

        class _Old:
            def get_account(self): ...
            def get_positions(self): ...

        monkeypatch.setattr(alpaca_module, "AlpacaClient", _Old)

        message = broker_module_mismatch()

        assert message and "older" in message and "Reboot" in message

    def test_the_current_client_reports_nothing(self):
        from dashboard.data_access import broker_module_mismatch

        assert broker_module_mismatch() is None


class TestTheFailureIsReportedNotPapredOver:
    """
    The replacement for the stand-ins: when "paid in" cannot be read the page
    states it plainly, with the broker's own words where there were any, so the
    cause can be fixed instead of hidden behind a number.
    """

    def test_a_refused_read_is_reported_with_its_reason(self):
        from dashboard.money import summarise
        from dashboard.views.today import money_problem

        refused = pd.DataFrame()
        refused.attrs["status"] = "error"
        refused.attrs["reason"] = "403 forbidden"

        problem = money_problem(summarise(_account(), _positions(), funding=refused))

        assert problem and "refused" in problem and "403 forbidden" in problem
        assert "not estimated" in problem
        assert "Everything else on this page is live." in problem

    def test_an_account_with_no_deposits_is_worded_as_a_fact_not_a_fault(self):
        from dashboard.money import summarise
        from dashboard.views.today import money_problem

        none_recorded = pd.DataFrame()
        none_recorded.attrs["status"] = "empty"

        problem = money_problem(
            summarise(_account(), _positions(), funding=none_recorded)
        )

        assert problem and "records no deposits" in problem
        assert "refused" not in problem

    def test_nothing_is_reported_when_the_figure_is_known(self):
        from dashboard.money import summarise
        from dashboard.views.today import money_problem

        summary = summarise(_account(), _positions(),
                            funding=_funding({"net_amount": 800.0}))

        assert money_problem(summary) is None

    def test_the_captions_claim_nothing_when_paid_in_is_missing(self):
        """No "estimated", no "approximate", no stand-in wording at all."""
        from dashboard.money import summarise
        from dashboard.views.today import money_lines

        refused = pd.DataFrame()
        refused.attrs["status"] = "error"

        lines = " ".join(money_lines(
            summarise(_account(), _positions(), funding=refused)
        )).lower()

        for word in ("estimate", "approximate", "rough", "break-even"):
            assert word not in lines

    def test_no_label_carries_an_estimate_caveat_any_more(self):
        import dashboard.views.today as today

        assert not hasattr(today, "_ESTIMATE_SUFFIX")


# ── 12. Picking up new code, and saying things in plain words ─────
#
# The hosted dashboard confirmed the cause of the blank "paid in": the container
# kept the src modules it already had in memory while serving the new dashboard
# files, so new pages asked an old client for reads it did not have. A reboot
# from the Streamlit menu cleared it. These pin the process noticing for itself,
# and the wording pass that went with it.


class TestPickingUpNewCode:

    def _fake_package(self, monkeypatch, tmp_path, names=("alpha", "beta")):
        """A throwaway package standing in for src, with files on disk."""
        import types

        import dashboard.data_access as data_access

        monkeypatch.setattr(data_access, "_SOURCE_PREFIX", "stockai_fake_src")
        monkeypatch.setattr(data_access, "_SOURCE_STAMPS", {})

        made = {}
        for name in names:
            path = tmp_path / f"{name}.py"
            path.write_text("# first release\n")
            module = types.ModuleType(f"stockai_fake_src.{name}")
            module.__file__ = str(path)
            monkeypatch.setitem(sys.modules, module.__name__, module)
            made[module.__name__] = path
        return data_access, made

    def test_nothing_is_reloaded_before_a_baseline_exists(
        self, monkeypatch, tmp_path,
    ):
        """With nothing recorded there is no evidence, and guessing reloads for
        nothing — which would clear the caches on every single rerun."""
        data_access, _ = self._fake_package(monkeypatch, tmp_path)

        assert data_access.stale_source_modules() == []

    def test_an_unchanged_module_is_not_stale(self, monkeypatch, tmp_path):
        data_access, _ = self._fake_package(monkeypatch, tmp_path)

        data_access.record_source_versions()

        assert data_access.stale_source_modules() == []

    def test_a_released_file_is_seen_as_stale(self, monkeypatch, tmp_path):
        import os

        data_access, made = self._fake_package(monkeypatch, tmp_path)
        data_access.record_source_versions()

        path = made["stockai_fake_src.alpha"]
        path.write_text("# second release\n")
        stamp = path.stat().st_mtime + 10  # a release lands a moment later
        os.utime(path, (stamp, stamp))

        assert data_access.stale_source_modules() == ["stockai_fake_src.alpha"]

    def test_a_reload_drops_the_whole_package_not_just_the_changed_file(
        self, monkeypatch, tmp_path,
    ):
        """
        A module that imported a name from a stale one still holds the old
        object, so leaving it loaded keeps the old code alive.
        """
        data_access, _ = self._fake_package(monkeypatch, tmp_path)
        data_access.record_source_versions()

        data_access.reload_source_modules(["stockai_fake_src.alpha"])

        assert "stockai_fake_src.alpha" not in sys.modules
        assert "stockai_fake_src.beta" not in sys.modules

    def test_a_reload_clears_the_caches_it_invalidates(
        self, monkeypatch, tmp_path,
    ):
        """Cached values came from the old code; cached resources are its
        instances. Either one surviving makes the reload pointless."""
        cleared = []
        data_access, _ = self._fake_package(monkeypatch, tmp_path)
        data_access.record_source_versions()

        import streamlit as st

        monkeypatch.setattr(st.cache_data, "clear",
                            lambda *a, **k: cleared.append("data"))
        monkeypatch.setattr(st.cache_resource, "clear",
                            lambda *a, **k: cleared.append("resource"))

        data_access.reload_source_modules(["stockai_fake_src.alpha"])

        assert cleared == ["data", "resource"]

    def test_refresh_reports_what_it_reloaded(self, monkeypatch, tmp_path):
        import os

        data_access, made = self._fake_package(monkeypatch, tmp_path)
        data_access.record_source_versions()
        path = made["stockai_fake_src.beta"]
        stamp = path.stat().st_mtime + 10
        os.utime(path, (stamp, stamp))

        note = data_access.refresh_stale_source()

        assert note and "without a reboot" in note

    def test_refresh_says_nothing_when_there_is_nothing_to_do(
        self, monkeypatch, tmp_path,
    ):
        data_access, _ = self._fake_package(monkeypatch, tmp_path)
        data_access.record_source_versions()

        assert data_access.refresh_stale_source() is None

    def test_a_failed_reload_leaves_the_dashboard_standing(self, monkeypatch):
        """The reboot message is the backstop; a crash here is not acceptable."""
        import dashboard.data_access as data_access

        monkeypatch.setattr(data_access, "stale_source_modules",
                            lambda: (_ for _ in ()).throw(RuntimeError("no")))

        assert data_access.refresh_stale_source() is None

    def test_the_stale_client_message_is_still_there_as_a_backstop(self):
        """When a reload cannot fix it, the page must still say what to do."""
        import src.ingestion.alpaca_client as alpaca_module
        from dashboard.data_access import broker_module_mismatch

        original = alpaca_module.AlpacaClient
        try:
            class _Old:
                def get_account(self): ...

            alpaca_module.AlpacaClient = _Old
            message = broker_module_mismatch()
        finally:
            alpaca_module.AlpacaClient = original

        assert message and "Reboot the app" in message


class TestTheChartShowsTheShapeOfTheWindow:

    def _points(self, *values):
        return pd.DataFrame({
            "date": pd.date_range("2026-12-01", periods=len(values)),
            "equity": list(values),
        })

    def test_the_axis_is_scaled_to_the_window_not_to_zero(self):
        """
        Anchored at zero, a real account's moves are a flat line: the whole
        range sits in the top few percent of the chart.
        """
        from dashboard.views.today import equity_axis_range

        bottom, top = equity_axis_range(self._points(1000.0, 1060.0, 980.0))

        assert bottom > 900.0, "an axis at zero is what made the line flat"
        assert bottom < 980.0 and top > 1060.0, "the line must fit inside"

    def test_a_flat_window_still_gets_a_band(self):
        from dashboard.views.today import equity_axis_range

        bottom, top = equity_axis_range(self._points(1000.0, 1000.0))

        assert bottom < 1000.0 < top, "a flat line must not sit on the axis"

    def test_the_axis_never_goes_negative(self):
        from dashboard.views.today import equity_axis_range

        bottom, _top = equity_axis_range(self._points(0.5, 1.0))

        assert bottom >= 0.0

    def test_no_points_means_no_axis(self):
        from dashboard.views.today import equity_axis_range

        assert equity_axis_range(None) is None
        assert equity_axis_range(pd.DataFrame()) is None
        assert equity_axis_range(pd.DataFrame({"equity": [None]})) is None

    def test_the_figure_carries_the_scaled_axis(self):
        """The axis is the fix; a figure built without it is the old bug back."""
        from dashboard.views.today import equity_figure

        points = pd.DataFrame({
            "date": pd.date_range("2026-12-01", periods=3),
            "equity": [1000.0, 1060.0, 980.0],
        })

        figure = equity_figure(points)
        low, high = figure.layout.yaxis.range

        assert low > 900.0 and high > 1060.0
        assert figure.layout.yaxis.tickprefix == "$", "labels stay real money"

    def test_no_figure_without_points(self):
        from dashboard.views.today import equity_figure

        assert equity_figure(pd.DataFrame()) is None


class TestTheMarketComparisonReadsAsEnglish:

    def test_doing_better_is_said_as_a_sentence(self):
        from dashboard.views.today import market_comparison

        said = market_comparison(-8.0, -12.5)

        assert "4.5% better than the market" in said
        assert "fell 12.5%" in said
        assert "pts" not in said and "SPY" not in said

    def test_doing_worse_is_said_as_a_sentence(self):
        from dashboard.views.today import market_comparison

        said = market_comparison(5.0, 9.0)

        assert "4.0% worse than the market" in said
        assert "rose 9.0%" in said

    def test_a_hair_apart_is_a_match_not_a_win(self):
        from dashboard.views.today import market_comparison

        assert "matched the market" in market_comparison(7.02, 7.0)

    def test_a_missing_figure_says_nothing(self):
        from dashboard.views.today import market_comparison

        assert market_comparison(None, -12.5) is None
        assert market_comparison(-8.0, None) is None

    def test_the_label_names_the_market_not_the_ticker(self):
        from dashboard.views.today import BENCHMARK, MARKET_LABEL

        assert BENCHMARK == "SPY", "the data is still fetched under the ticker"
        assert "S&P 500" in MARKET_LABEL and "SPY" not in MARKET_LABEL


class TestTheMarketIsMeasuredOverTheSameDays:
    """
    The yardstick has to cover the account's own days.

    A year-to-date window on an account funded in June measured the account
    from June and the market from 1 January: a flat market read as a
    double-digit gain the account had failed to keep up with, and the two
    figures side by side invited exactly that comparison.
    """

    def _funded_midyear(self):
        """An account with no record before the day it was funded."""
        return _history(
            ("2026-03-05", 1000.0),
            ("2026-07-20", 940.0),
            ("2026-11-30", 910.0),
        )

    def test_the_window_reports_the_day_it_measures_from(self):
        import datetime as dt

        from dashboard.money import window_performance

        window = window_performance(
            self._funded_midyear(), _funding(),
            dt.date(2026, 1, 1), dt.date(2026, 12, 20),
        )

        assert window["opened_on"] == dt.date(2026, 3, 5), (
            "year-to-date, but the account's record starts in March"
        )
        assert window["as_of"] == dt.date(2026, 11, 30)

    def test_the_opening_day_is_the_one_before_the_window_when_there_is_one(self):
        import datetime as dt

        from dashboard.money import window_performance

        window = window_performance(
            _history(("2026-12-11", 1000.0), ("2026-12-14", 1100.0)),
            _funding(), dt.date(2026, 12, 12), dt.date(2026, 12, 14),
        )

        assert window["opened_on"] == dt.date(2026, 12, 11)
        assert window["opened"] == 1000.0, "and it is that day's value"

    def test_an_unusable_history_reports_no_opening_day(self):
        from dashboard.money import window_performance

        assert window_performance(pd.DataFrame())["opened_on"] is None

    def test_the_market_is_asked_for_the_accounts_own_dates(self, monkeypatch):
        """The fix: the benchmark gets opened_on and as_of, not the picked dates."""
        import datetime as dt

        import dashboard.views.today as today

        asked = []
        monkeypatch.setattr(
            today, "_load_history",
            lambda start, end: (self._funded_midyear(), "ok", None))
        monkeypatch.setattr(
            today, "_load_benchmark_window_pct",
            lambda start, end, ticker: asked.append((start, end)) or 0.2)
        monkeypatch.setattr(
            today, "_period_choice",
            lambda: ("Year to date", dt.date(2026, 1, 1), dt.date(2026, 12, 20)))

        today._render_period(_funding())

        assert asked == [(dt.date(2026, 3, 5), dt.date(2026, 11, 30))], (
            "the market must cover the days the account's figure covers"
        )

    def test_the_reader_is_told_the_stretch_is_shorter_than_the_label(self):
        import datetime as dt

        from dashboard.money import window_performance
        from dashboard.views.today import period_lines

        window = window_performance(
            self._funded_midyear(), _funding(),
            dt.date(2026, 1, 1), dt.date(2026, 12, 20),
        )
        lines = " ".join(
            period_lines(window, "Year to date", asked_from=dt.date(2026, 1, 1))
        )

        assert "05 Mar 2026" in lines and "01 Jan 2026" in lines
        assert "no record before" in lines
        assert "same days" in lines, "and that the market figure matches it"

    def test_nothing_is_said_when_the_window_starts_where_it_was_asked_to(self):
        import datetime as dt

        from dashboard.money import window_performance
        from dashboard.views.today import period_lines

        window = window_performance(
            _history(("2026-12-11", 1000.0), ("2026-12-14", 1100.0)),
            _funding(), dt.date(2026, 12, 12), dt.date(2026, 12, 14),
        )
        lines = " ".join(
            period_lines(window, "7 days", asked_from=dt.date(2026, 12, 12))
        )

        assert "no record before" not in lines

    def test_the_lines_still_read_without_the_asked_date(self):
        """period_lines is called elsewhere; the new argument is optional."""
        from dashboard.views.today import period_lines

        from dashboard.money import window_performance

        window = window_performance(self._funded_midyear(), _funding())
        assert "no record before" not in " ".join(period_lines(window, "All time"))


class TestAStalePriceIsNotAnAnswer:
    """
    A stored file that stopped months ago must not answer for today.

    The stored SPY history ends wherever the last data sync left it. Taking its
    final row as the close for any later date returned a July price as a
    December one — a number from the wrong season, shown as the market's answer.
    """

    def _bars(self, *days):
        return pd.DataFrame([
            {"timestamp": pd.Timestamp(day, tz="UTC"), "close": close}
            for day, close in days
        ])

    def test_a_close_months_old_is_refused(self):
        import datetime as dt

        from dashboard.views.today import _price_on

        bars = self._bars(("2026-07-14", 100.0), ("2026-07-15", 101.0))

        assert _price_on(bars, dt.date(2026, 12, 18)) is None

    def test_the_friday_close_answers_for_the_weekend(self):
        import datetime as dt

        from dashboard.views.today import _price_on

        bars = self._bars(("2026-12-17", 100.0), ("2026-12-18", 101.0))

        assert _price_on(bars, dt.date(2026, 12, 20)) == 101.0

    def test_the_days_own_close_is_used_when_it_is_there(self):
        import datetime as dt

        from dashboard.views.today import _price_on

        bars = self._bars(("2026-12-17", 100.0), ("2026-12-18", 101.0))

        assert _price_on(bars, dt.date(2026, 12, 17)) == 100.0

    def test_a_day_before_the_history_starts_is_none(self):
        import datetime as dt

        from dashboard.views.today import _price_on

        bars = self._bars(("2026-12-17", 100.0))

        assert _price_on(bars, dt.date(2026, 1, 5)) is None

    def test_no_bars_and_no_date_are_both_none(self):
        import datetime as dt

        from dashboard.views.today import _price_on

        assert _price_on(None, dt.date(2026, 12, 18)) is None
        assert _price_on(pd.DataFrame(), dt.date(2026, 12, 18)) is None
        assert _price_on(self._bars(("2026-12-18", 101.0)), None) is None
