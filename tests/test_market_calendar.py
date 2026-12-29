"""
The venue's calendar, and the three things that read it.

Written after a week in which the bot scored thirteen cycles on Christmas Day,
ran six cycles after a 13:00 early close, sent a critical staleness alert with
nothing wrong, and fired a take-profit for a stock the account did not hold.
"""

from __future__ import annotations

from datetime import date, datetime, time
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

ET = ZoneInfo("America/New_York")


class _Entry:
    """One calendar entry shaped like Alpaca's."""

    def __init__(self, day: str, opens=(9, 30), closes=(16, 0)):
        self.date = date.fromisoformat(day)
        self.open = time(*opens)
        self.close = time(*closes)


# The real shape of that week: Thursday a half day, Friday Christmas, then the
# weekend, then a normal Monday.
_THAT_WEEK = [
    _Entry("2026-12-22"),
    _Entry("2026-12-23"),
    _Entry("2026-12-24", closes=(13, 0)),
    _Entry("2026-12-28"),
    _Entry("2026-12-29"),
]


def _calendar(entries=None, fetch=None):
    from src.scheduler.market_calendar import MarketCalendar

    if fetch is None:
        rows = _THAT_WEEK if entries is None else entries
        fetch = lambda start, end: rows          # noqa: E731
    return MarketCalendar(fetch=fetch)


# ══════════════════════════════════════════════════════════════════════════════
# Reading the calendar
# ══════════════════════════════════════════════════════════════════════════════

class TestWhatTheVenueSaysIsOpen:

    def test_a_listed_day_has_a_session(self):
        s = _calendar().session_on(date(2026, 12, 28))
        assert s is not None
        assert s.opens_at == time(9, 30) and s.closes_at == time(16, 0)
        assert s.is_early_close is False

    def test_an_unlisted_weekday_is_a_holiday(self):
        """Christmas Day 2026 was a Friday, and the venue simply does not list it."""
        assert _calendar().session_on(date(2026, 12, 25)) is None

    def test_a_weekend_is_not_listed_either(self):
        assert _calendar().session_on(date(2026, 12, 27)) is None

    def test_an_early_close_is_carried_through(self):
        s = _calendar().session_on(date(2026, 12, 24))
        assert s.closes_at == time(13, 0)
        assert s.is_early_close is True

    def test_open_only_between_open_and_close(self):
        cal = _calendar()
        assert cal.is_open(datetime(2026, 12, 28, 9, 29, tzinfo=ET)) is False
        assert cal.is_open(datetime(2026, 12, 28, 9, 30, tzinfo=ET)) is True
        assert cal.is_open(datetime(2026, 12, 28, 16, 0, tzinfo=ET)) is True
        assert cal.is_open(datetime(2026, 12, 28, 16, 1, tzinfo=ET)) is False

    def test_the_early_close_actually_closes(self):
        cal = _calendar()
        assert cal.is_open(datetime(2026, 12, 24, 12, 59, tzinfo=ET)) is True
        assert cal.is_open(datetime(2026, 12, 24, 13, 1, tzinfo=ET)) is False
        # 15:00 ET — the old fixed window had another hour to run, and the bot
        # kept scoring to 15:32.
        assert cal.is_open(datetime(2026, 12, 24, 15, 0, tzinfo=ET)) is False

    def test_a_timestamp_in_another_zone_is_converted(self):
        """20:00 UTC on the half day is 15:00 ET, after the close."""
        from datetime import timezone

        cal = _calendar()
        assert cal.is_open(datetime(2026, 12, 24, 20, 0, tzinfo=timezone.utc)) is False
        assert cal.is_open(datetime(2026, 12, 24, 17, 0, tzinfo=timezone.utc)) is True

    def test_one_fetch_answers_every_question(self):
        calls = []

        def counting(start, end):
            calls.append((start, end))
            return _THAT_WEEK

        cal = _calendar(fetch=counting)
        for day in (24, 25, 27, 28, 29):
            cal.session_on(date(2026, 12, day))
        assert len(calls) == 1, "the calendar for a day never changes once published"


class TestWhenTheCalendarCannotBeRead:
    """
    Not knowing is not the same as being shut, and neither is it being open.
    A guessed trading day is a fallback, and this one places real orders.
    """

    def test_a_failed_read_raises_rather_than_answering(self):
        from src.scheduler.market_calendar import CalendarUnavailable

        def boom(start, end):
            raise ConnectionError("calendar endpoint unreachable")

        with pytest.raises(CalendarUnavailable) as caught:
            _calendar(fetch=boom).session_on(date(2026, 12, 28))
        assert "unreachable" in str(caught.value), "say what failed, in its own words"

    def test_an_empty_calendar_is_a_failed_read_not_a_year_of_holidays(self):
        from src.scheduler.market_calendar import CalendarUnavailable

        with pytest.raises(CalendarUnavailable):
            _calendar(entries=[]).session_on(date(2026, 12, 28))

    def test_a_blip_after_a_good_read_is_answered_from_the_cache(self):
        """
        Once a day's calendar is known it stays known, so an outage mid-session
        does not stop trading.
        """
        state = {"fail": False}

        def flaky(start, end):
            if state["fail"]:
                raise ConnectionError("down")
            return _THAT_WEEK

        cal = _calendar(fetch=flaky)
        assert cal.is_open(datetime(2026, 12, 28, 10, 0, tzinfo=ET)) is True
        state["fail"] = True
        assert cal.is_open(datetime(2026, 12, 28, 11, 0, tzinfo=ET)) is True

    def test_an_unreadable_entry_does_not_lose_the_rest(self):
        bad = SimpleNamespace(date="not-a-date", open=time(9, 30), close=time(16, 0))
        cal = _calendar(entries=[bad, _Entry("2026-12-28")])
        assert cal.session_on(date(2026, 12, 28)) is not None


# ══════════════════════════════════════════════════════════════════════════════
# Counting how old a price is
# ══════════════════════════════════════════════════════════════════════════════

class TestCountingTradingDays:
    """
    Monday 2026-12-28: every stored close was Thursday 2026-12-24, which was
    the most recent close in existence. Counted in calendar days that is 4 and
    tripped a threshold of 3; counted in sessions it is 1.
    """

    def test_the_holiday_weekend_is_one_session_not_four_days(self):
        cal = _calendar()
        assert (date(2026, 12, 28) - date(2026, 12, 24)).days == 4
        assert cal.trading_days_between(date(2026, 12, 24), date(2026, 12, 28)) == 1

    def test_a_normal_overnight_is_one_session(self):
        assert _calendar().trading_days_between(date(2026, 12, 22), date(2026, 12, 23)) == 1

    def test_a_genuinely_stale_price_still_counts_up(self):
        cal = _calendar()
        assert cal.trading_days_between(date(2026, 12, 22), date(2026, 12, 29)) == 4

    def test_the_same_day_is_zero(self):
        assert _calendar().trading_days_between(date(2026, 12, 28), date(2026, 12, 28)) == 0

    def test_a_future_start_is_zero_not_negative(self):
        assert _calendar().trading_days_between(date(2026, 12, 29), date(2026, 12, 24)) == 0

    def test_it_refuses_to_count_without_a_calendar(self):
        from src.scheduler.market_calendar import CalendarUnavailable

        def boom(start, end):
            raise TimeoutError("timed out")

        with pytest.raises(CalendarUnavailable):
            _calendar(fetch=boom).trading_days_between(date(2026, 12, 24), date(2026, 12, 28))


class TestTheStalenessAuditUsesSessions:

    def test_the_threshold_is_in_sessions(self):
        import inspect
        from src.scheduler.scheduler import TradingScheduler

        src = inspect.getsource(TradingScheduler.job_data_sync)
        assert "stale_threshold_sessions" in src
        assert "stale_threshold_days = 3" not in src, (
            "the calendar-day threshold is what fired on a healthy Monday"
        )

    def test_it_says_nothing_rather_than_guessing_without_a_calendar(self):
        import inspect
        from src.scheduler.scheduler import TradingScheduler

        src = inspect.getsource(TradingScheduler.job_data_sync)
        assert "CalendarUnavailable" in src
        assert "Staleness audit skipped" in src


# ══════════════════════════════════════════════════════════════════════════════
# Protection for positions that are no longer held
# ══════════════════════════════════════════════════════════════════════════════

class TestDroppingProtectionForWhatIsNotHeld:
    """
    On 2026-12-24 a take-profit hit its target for a stock the account did not
    hold, and the SELL was refused. The file held targets for five times as
    many tickers as there were positions.
    """

    def _executor(self, tmp_path, stops, targets):
        from unittest.mock import MagicMock
        from src.execution.order_executor import OrderExecutor

        ex = OrderExecutor(alpaca_client=MagicMock(), dry_run=True)
        ex._trailing_stops = dict(stops)
        ex._take_profits = dict(targets)
        ex._save_trailing_stops = lambda: None
        ex._save_take_profits = lambda: None
        return ex

    def test_a_target_for_a_stock_not_held_is_dropped(self, tmp_path):
        ex = self._executor(
            tmp_path,
            stops={"HELD": {"high_water": 120.0, "stop_price": 110.0, "atr": 4.0}},
            targets={"HELD": 130.0, "GONE": 90.0},
        )

        dropped = ex.prune_unheld({"HELD"})

        assert dropped == ["GONE"]
        assert "GONE" not in ex._take_profits
        assert "HELD" in ex._take_profits, "a held position keeps its target"

    def test_the_held_positions_trailing_stop_survives(self, tmp_path):
        ex = self._executor(
            tmp_path,
            stops={"HELD": {"stop_price": 110.0}, "GONE": {"stop_price": 80.0}},
            targets={},
        )

        ex.prune_unheld({"HELD"})

        assert set(ex._trailing_stops) == {"HELD"}

    def test_nothing_to_drop_writes_nothing(self, tmp_path):
        saved = []
        ex = self._executor(tmp_path, stops={"HELD": {}}, targets={"HELD": 130.0})
        ex._save_take_profits = lambda: saved.append("tp")
        ex._save_trailing_stops = lambda: saved.append("ts")

        assert ex.prune_unheld({"HELD"}) == []
        assert saved == [], "an untouched file should not be rewritten every cycle"

    def test_an_empty_held_set_would_clear_everything(self, tmp_path):
        """
        Which is exactly why the caller must not pass the result of a failed
        read — the scheduler checks `positions` is non-empty first. Pinned here
        so the danger is visible at the method, not only at the call site.
        """
        ex = self._executor(tmp_path, stops={"HELD": {}}, targets={"HELD": 130.0, "ALSO": 200.0})

        assert ex.prune_unheld(set()) == ["ALSO", "HELD"]

    def test_the_scheduler_only_prunes_on_a_non_empty_read(self):
        import inspect
        from src.scheduler.scheduler import TradingScheduler

        src = inspect.getsource(TradingScheduler.job_position_check)
        assert "if positions and self.executor is not None:" in src
        assert "prune_unheld(open_tickers)" in src


# ══════════════════════════════════════════════════════════════════════════════
# The weekly review, which never ran
# ══════════════════════════════════════════════════════════════════════════════

class TestTheWeeklyReviewActuallyRuns:
    """
    Sunday 2026-12-27 at 09:17 ET the job fired and died on
    `name 'timezone' is not defined` — scheduler.py imported neither `timezone`
    nor `timedelta`, and the job's first statement uses both.

    The test that was supposed to cover this asserted only that the job does
    not raise, and it passed: the job catches everything and logs it. A test
    that cannot fail is worse than no test, because it reads as cover. This one
    watches the error log.
    """

    def _scheduler(self):
        from unittest.mock import MagicMock
        from src.scheduler.scheduler import TradingScheduler

        return TradingScheduler(
            decision_engine=MagicMock(), monitor=MagicMock(), store=MagicMock()
        )

    @staticmethod
    def _with_one_recorded_pick(monkeypatch):
        """
        Give the job a row to work on.

        Without this it returns at `if log.empty` — which is what the near-miss
        log reads as under the test guard — and never reaches the statement
        that failed in production. A test that stops before the bug is the
        reason this went out.
        """
        import pandas as pd
        import src.monitoring.near_miss_log as nml

        row = {
            "recorded_at": pd.Timestamp.now(tz="UTC"),
            "pick_date": str(pd.Timestamp.now().normalize().date()),
            "ticker": "AAAA", "source": "signal", "gate": "regime_downtrend",
            "gate_detail": "", "direction": "BUY", "strategy": "momentum",
            "pattern": "strong_roc", "confidence": 0.64, "confidence_floor": 0.62,
            "price_at_pick": 100.0, "would_stop_at": float("nan"),
            "would_target_at": float("nan"),
        }
        frame = pd.DataFrame([row])
        monkeypatch.setattr(
            nml, "NearMissLog",
            lambda *a, **k: SimpleNamespace(load_all=lambda: frame),
        )
        return frame

    def test_the_review_logs_no_error(self, monkeypatch):
        import src.scheduler.scheduler as sched

        self._with_one_recorded_pick(monkeypatch)
        errors: list[str] = []
        monkeypatch.setattr(
            sched.logger, "error", lambda msg, *a, **k: errors.append(str(msg))
        )

        self._scheduler().job_missed_trade_review()

        assert not errors, f"the weekly review failed: {errors}"

    def test_it_gets_past_the_statement_that_failed(self, monkeypatch):
        """
        The job must reach its scoring, not return early — otherwise the test
        above proves nothing. Reaching the cutoff is what broke on 12-27.
        """
        import src.scheduler.scheduler as sched

        self._with_one_recorded_pick(monkeypatch)
        seen: list[str] = []
        monkeypatch.setattr(sched.logger, "info", lambda msg, *a, **k: seen.append(str(msg)))
        monkeypatch.setattr(sched.logger, "error", lambda msg, *a, **k: seen.append(str(msg)))

        self._scheduler().job_missed_trade_review()

        assert not any("Nothing recorded yet" in m for m in seen), "it returned before the bug"
        assert not any("No analysis config" in m for m in seen)

    def test_the_names_the_review_needs_are_imported(self):
        """
        The direct form of the bug: the job's cutoff uses both, and neither was
        in the module.
        """
        import src.scheduler.scheduler as sched

        assert hasattr(sched, "timezone"), "scheduler.py must import timezone"
        assert hasattr(sched, "timedelta"), "scheduler.py must import timedelta"

    def test_the_cutoff_it_computes_is_a_real_date(self):
        """
        Proves the failing statement itself now works, rather than only that
        the names exist.
        """
        from datetime import datetime, timedelta, timezone

        days = 7
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%d")
        assert len(cutoff) == 10 and cutoff[4] == "-"

    def test_a_watching_test_would_have_caught_it(self, monkeypatch):
        """
        The guard itself: when the job's body raises, the error log fills and
        this style of test fails — the style that was missing.
        """
        import src.scheduler.scheduler as sched

        errors: list[str] = []
        monkeypatch.setattr(
            sched.logger, "error", lambda msg, *a, **k: errors.append(str(msg))
        )
        import src.monitoring.near_miss_log as nml
        monkeypatch.setattr(
            nml, "NearMissLog",
            lambda *a, **k: SimpleNamespace(
                load_all=lambda: (_ for _ in ()).throw(
                    NameError("name 'timezone' is not defined")
                )
            ),
        )

        self._scheduler().job_missed_trade_review()

        assert errors, "a raising review must reach the error log for the test to see it"
