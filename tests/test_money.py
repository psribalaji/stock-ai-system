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

    def test_it_splits_banked_from_still_riding(self):
        from dashboard.views.today import money_lines

        lines = " ".join(money_lines(self._summary()))

        assert "banked" in lines and "open positions" in lines

    def test_it_explains_a_missing_funding_history(self):
        from dashboard.views.today import money_lines

        lines = " ".join(money_lines(self._summary(funding=None)))

        assert "funding history" in lines
        assert "Everything else is live" in lines

    def test_it_says_the_market_is_closed_rather_than_showing_a_flat_day(self):
        from dashboard.views.today import money_lines

        lines = " ".join(money_lines(self._summary(market_open=False)))

        assert "Markets are closed" in lines

    def test_an_open_market_adds_no_such_line(self):
        from dashboard.views.today import money_lines

        lines = " ".join(money_lines(self._summary(market_open=True)))

        assert "Markets are closed" not in lines

    def test_it_states_the_benchmark_and_the_gap(self):
        from dashboard.views.today import money_lines

        lines = " ".join(money_lines(self._summary(benchmark_pct=8.0)))

        assert "SPY" in lines
        assert "ahead of" in lines

    def test_being_behind_the_benchmark_is_said_plainly(self):
        from dashboard.views.today import money_lines

        lines = " ".join(money_lines(self._summary(benchmark_pct=40.0)))

        assert "behind" in lines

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
        client, _ = self._client([[]])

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
        client, trading = self._client([[]])

        client.get_funding_history()

        _path, params = trading.get.call_args[0]
        assert "CSD" in params["activity_types"]
        assert "CSW" in params["activity_types"]
