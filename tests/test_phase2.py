"""
tests/test_phase2.py — Phase 2 test suite.

Covers:
  - ModelMonitor: trade recording, metrics computation, drift detection
  - TradingScheduler: initialisation, job registration, job execution
  - Dashboard: importability and helper functions (no Streamlit server needed)

Run with:
    py -3.12 -m pytest tests/test_phase2.py -v
"""
from __future__ import annotations

import math
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from types import SimpleNamespace

from src.monitoring.model_monitor import (
    DriftAlert,
    DriftReport,
    ModelMonitor,
    StrategyMetrics,
)
from src.scheduler.scheduler import ET, TradingScheduler, _is_market_hours, _is_weekend


# ══════════════════════════════════════════════════════════════════════════════
# Fixtures
# ══════════════════════════════════════════════════════════════════════════════

@pytest.fixture
def monitor() -> ModelMonitor:
    return ModelMonitor()


@pytest.fixture
def monitor_with_trades(monitor: ModelMonitor) -> ModelMonitor:
    """Monitor pre-loaded with 20 winning / 10 losing trades per strategy."""
    for strategy in ["momentum", "trend_following", "volatility_breakout"]:
        for i in range(20):
            monitor.record_trade(strategy, "TEST", pnl_pct=0.03, won=True)
        for i in range(10):
            monitor.record_trade(strategy, "TEST", pnl_pct=-0.02, won=False)
    return monitor


@pytest.fixture
def scheduler() -> TradingScheduler:
    """Scheduler with mocked engine, monitor, and store — does NOT start."""
    engine  = MagicMock()
    mon     = ModelMonitor()
    store   = MagicMock()
    store.load_ohlcv.return_value  = pd.DataFrame()
    store.load_audit.return_value  = pd.DataFrame()
    store.save_signals.return_value = None
    return TradingScheduler(
        decision_engine=engine,
        monitor=mon,
        store=store,
    )


# ══════════════════════════════════════════════════════════════════════════════
# ModelMonitor — trade recording
# ══════════════════════════════════════════════════════════════════════════════

class TestModelMonitorRecording:

    def test_record_trade_stores_entry(self, monitor):
        monitor.record_trade("momentum", "NVDA", pnl_pct=0.05, won=True)
        assert len(monitor._trades["momentum"]) == 1

    def test_record_trade_fields(self, monitor):
        monitor.record_trade("momentum", "NVDA", pnl_pct=0.05, won=True)
        t = monitor._trades["momentum"][0]
        assert t["ticker"]  == "NVDA"
        assert t["pnl_pct"] == pytest.approx(0.05)
        assert t["won"]     is True
        assert isinstance(t["ts"], datetime)

    def test_record_multiple_strategies(self, monitor):
        monitor.record_trade("momentum",        "NVDA", pnl_pct=0.03, won=True)
        monitor.record_trade("trend_following", "AAPL", pnl_pct=-0.01, won=False)
        assert len(monitor._trades["momentum"])        == 1
        assert len(monitor._trades["trend_following"]) == 1

    def test_record_trades_from_df(self, monitor):
        df = pd.DataFrame([
            {"strategy": "momentum", "ticker": "NVDA", "pnl_pct": 0.04, "won": True},
            {"strategy": "momentum", "ticker": "MSFT", "pnl_pct": -0.01, "won": False},
        ])
        count = monitor.record_trades_from_df(df)
        assert count == 2
        assert len(monitor._trades["momentum"]) == 2

    def test_record_trades_from_empty_df(self, monitor):
        count = monitor.record_trades_from_df(pd.DataFrame())
        assert count == 0

    def test_record_trades_from_df_missing_columns(self, monitor):
        df = pd.DataFrame([{"ticker": "NVDA"}])
        count = monitor.record_trades_from_df(df)
        assert count == 0


# ══════════════════════════════════════════════════════════════════════════════
# ModelMonitor — metrics computation
# ══════════════════════════════════════════════════════════════════════════════

class TestModelMonitorMetrics:

    def test_get_metrics_returns_none_below_threshold(self, monitor):
        monitor.record_trade("momentum", "NVDA", pnl_pct=0.02, won=True)
        assert monitor.get_metrics("momentum") is None

    def test_get_metrics_returns_object_with_enough_trades(self, monitor):
        for _ in range(10):
            monitor.record_trade("momentum", "NVDA", pnl_pct=0.02, won=True)
        m = monitor.get_metrics("momentum")
        assert isinstance(m, StrategyMetrics)

    def test_win_rate_correct(self, monitor):
        for _ in range(6):
            monitor.record_trade("momentum", "NVDA", pnl_pct=0.03, won=True)
        for _ in range(4):
            monitor.record_trade("momentum", "NVDA", pnl_pct=-0.02, won=False)
        m = monitor.get_metrics("momentum")
        assert m.live_win_rate == pytest.approx(0.6)

    def test_win_rate_is_property_alias(self, monitor_with_trades):
        m = monitor_with_trades.get_metrics("momentum")
        assert m.live_win_rate == pytest.approx(2/3, abs=0.01)

    def test_sharpe_is_finite(self, monitor_with_trades):
        m = monitor_with_trades.get_metrics("momentum")
        assert math.isfinite(m.live_sharpe)

    def test_drawdown_is_between_0_and_1(self, monitor_with_trades):
        m = monitor_with_trades.get_metrics("momentum")
        assert 0.0 <= m.live_drawdown <= 1.0

    def test_trade_count_correct(self, monitor_with_trades):
        m = monitor_with_trades.get_metrics("momentum")
        assert m.trade_count == 30

    def test_get_all_metrics_returns_list(self, monitor_with_trades):
        metrics = monitor_with_trades.get_all_metrics()
        assert len(metrics) == 3
        strategies = {m.strategy for m in metrics}
        assert strategies == {"momentum", "trend_following", "volatility_breakout"}

    def test_unknown_strategy_returns_empty_list(self, monitor):
        assert monitor.get_all_metrics() == []


# ══════════════════════════════════════════════════════════════════════════════
# ModelMonitor — drift detection
# ══════════════════════════════════════════════════════════════════════════════

class TestModelMonitorDrift:

    def test_check_drift_returns_report(self, monitor_with_trades):
        report = monitor_with_trades.check_drift()
        assert isinstance(report, DriftReport)

    def test_report_has_checked_at(self, monitor_with_trades):
        report = monitor_with_trades.check_drift()
        assert isinstance(report.checked_at, datetime)

    def test_no_alerts_when_healthy(self, monitor):
        """Nominal trades: high win-rate, good returns — should not trigger drift."""
        for _ in range(30):
            monitor.record_trade("momentum", "NVDA", pnl_pct=0.03, won=True)
        report = monitor.check_drift()
        momentum_alerts = [a for a in report.alerts if a.strategy == "momentum"]
        # Win-rate will be 1.0, which is above all baselines — no WIN_RATE_DROP
        assert not any(a.alert_type == "WIN_RATE_DROP" for a in momentum_alerts)

    def test_win_rate_drop_triggers_alert(self, monitor):
        """Win-rate significantly below baseline should fire WIN_RATE_DROP."""
        # Baseline for momentum is 0.55; push live win-rate to 0.20
        for _ in range(4):
            monitor.record_trade("momentum", "TEST", pnl_pct=0.02, won=True)
        for _ in range(16):
            monitor.record_trade("momentum", "TEST", pnl_pct=-0.02, won=False)
        report = monitor.check_drift()
        types = [a.alert_type for a in report.alerts if a.strategy == "momentum"]
        assert "WIN_RATE_DROP" in types

    def test_drawdown_pause_triggers_critical(self, monitor):
        """Severe drawdown (>15%) should trigger CRITICAL DRAWDOWN_PAUSE."""
        # All losses of 5% each — cumulative drawdown will exceed 15%
        for _ in range(20):
            monitor.record_trade("momentum", "TEST", pnl_pct=-0.05, won=False)
        report = monitor.check_drift()
        critical = [a for a in report.alerts
                    if a.strategy == "momentum" and a.severity == "CRITICAL"]
        assert len(critical) >= 1

    def test_paused_after_critical_drawdown(self, monitor):
        for _ in range(20):
            monitor.record_trade("trend_following", "TEST", pnl_pct=-0.05, won=False)
        report = monitor.check_drift()
        assert monitor.is_paused("trend_following") or report.any_paused

    def test_resume_clears_pause(self, monitor):
        monitor._paused.add("momentum")
        monitor.resume("momentum")
        assert not monitor.is_paused("momentum")

    def test_benchmark_lag_triggers_alert(self, monitor):
        """Strategy underperforming SPY by >10% should fire BENCHMARK_LAG."""
        for _ in range(10):
            monitor.record_trade("momentum", "TEST", pnl_pct=-0.01, won=False)
        # Pass benchmark_return of +0.15 (strategy is -0.10 → 25pp lag)
        report = monitor.check_drift(benchmark_return=0.15)
        types  = [a.alert_type for a in report.alerts if a.strategy == "momentum"]
        assert "BENCHMARK_LAG" in types

    def test_report_summary_string(self, monitor_with_trades):
        report = monitor_with_trades.check_drift()
        assert isinstance(report.summary(), str)
        assert len(report.summary()) > 0

    def test_has_alerts_property(self, monitor):
        report = DriftReport(
            checked_at=datetime.now(timezone.utc),
            alerts=[],
            strategy_metrics=[],
            any_paused=False,
            paused_strategies=[],
        )
        assert not report.has_alerts

    def test_recalibrate_updates_baselines(self, monitor):
        monitor.recalibrate({"momentum": 0.62})
        assert monitor._baselines["momentum"] == pytest.approx(0.62)

    def test_recalibrate_rejects_out_of_range(self, monitor):
        original = monitor._baselines["momentum"]
        monitor.recalibrate({"momentum": 1.5})   # invalid — should be ignored
        assert monitor._baselines["momentum"] == original

    def test_sharpe_floor_alert(self, monitor):
        """Negative Sharpe (all losses) should trigger SHARPE_FLOOR."""
        for _ in range(10):
            monitor.record_trade("volatility_breakout", "TEST", pnl_pct=-0.03, won=False)
        report = monitor.check_drift()
        types  = [a.alert_type for a in report.alerts
                  if a.strategy == "volatility_breakout"]
        assert "SHARPE_FLOOR" in types


# ══════════════════════════════════════════════════════════════════════════════
# ModelMonitor — static helpers
# ══════════════════════════════════════════════════════════════════════════════

class TestModelMonitorHelpers:

    def test_compute_sharpe_positive_mean(self):
        # Varying positive returns → positive Sharpe
        pnl = [0.02, 0.03, 0.01, 0.04, 0.02] * 4
        sharpe = ModelMonitor._compute_sharpe(pnl)
        assert sharpe > 0

    def test_compute_sharpe_negative_mean(self):
        # Varying negative returns → negative Sharpe
        pnl = [-0.02, -0.03, -0.01, -0.04, -0.02] * 4
        sharpe = ModelMonitor._compute_sharpe(pnl)
        assert sharpe < 0

    def test_compute_sharpe_zero_std(self):
        # All same value → std ≈ 0 → sharpe returned as 0
        pnl = [0.01] * 20
        sharpe = ModelMonitor._compute_sharpe(pnl)
        assert sharpe == pytest.approx(0.0, abs=1e-6)

    def test_compute_sharpe_insufficient_data(self):
        assert ModelMonitor._compute_sharpe([0.01]) == 0.0

    def test_compute_max_drawdown_no_drawdown(self):
        pnl = [0.01] * 10
        dd = ModelMonitor._compute_max_drawdown(pnl)
        assert dd == pytest.approx(0.0, abs=1e-9)

    def test_compute_max_drawdown_severe(self):
        pnl = [-0.1, -0.1, -0.1, -0.1, 0.05]
        dd = ModelMonitor._compute_max_drawdown(pnl)
        assert dd > 0.25   # at least 25% drawdown

    def test_compute_max_drawdown_empty(self):
        assert ModelMonitor._compute_max_drawdown([]) == 0.0


# ══════════════════════════════════════════════════════════════════════════════
# TradingScheduler — initialisation
# ══════════════════════════════════════════════════════════════════════════════

class TestSchedulerInit:

    def test_scheduler_creates_without_error(self, scheduler):
        assert scheduler is not None

    def test_scheduler_not_running_on_init(self, scheduler):
        assert not scheduler.is_running

    def test_four_jobs_registered(self, scheduler):
        jobs = scheduler.get_jobs()
        # At minimum the 5 core jobs are always registered.
        # Discovery jobs may also be present when discovery.enabled is True.
        assert len(jobs) >= 5

    def test_job_ids_correct(self, scheduler):
        jobs = set(scheduler.get_jobs())
        core_jobs = {"data_sync", "signal_pipeline", "position_check", "drift_check", "recalibrate"}
        assert core_jobs.issubset(jobs)

    def test_start_background_sets_running(self, scheduler):
        scheduler.start_background()
        assert scheduler.is_running
        scheduler.stop()

    def test_stop_sets_not_running(self, scheduler):
        scheduler.start_background()
        scheduler.stop()
        assert not scheduler.is_running

    def test_double_start_does_not_crash(self, scheduler):
        scheduler.start_background()
        scheduler.start_background()  # second call should be no-op
        scheduler.stop()

    def test_callbacks_accepted(self):
        cb_decisions = MagicMock()
        cb_drift     = MagicMock()
        s = TradingScheduler(
            decision_engine=MagicMock(),
            monitor=ModelMonitor(),
            store=MagicMock(),
            on_decisions=cb_decisions,
            on_drift=cb_drift,
        )
        assert s.on_decisions is cb_decisions
        assert s.on_drift is cb_drift


# ══════════════════════════════════════════════════════════════════════════════
# TradingScheduler — job logic
# ══════════════════════════════════════════════════════════════════════════════

class TestSchedulerJobs:

    def test_signal_pipeline_skips_outside_market_hours(self, scheduler):
        """job_signal_pipeline should be a no-op outside market hours."""
        with patch("src.scheduler.scheduler._is_market_hours", return_value=False):
            scheduler.job_signal_pipeline()
        # Engine should NOT have been called
        scheduler.engine.decide_all.assert_not_called()

    def test_signal_pipeline_runs_during_market_hours(self, scheduler):
        """job_signal_pipeline should call engine.decide_all during market hours."""
        scheduler.store.load_ohlcv.return_value = pd.DataFrame({
            "timestamp": pd.date_range("2024-01-01", periods=5, freq="D", tz="UTC"),
            "open":  [100.0]*5, "high":  [105.0]*5,
            "low":   [98.0]*5,  "close": [102.0]*5,
            "volume":[1_000_000]*5, "ticker": ["TEST"]*5,
        })
        scheduler.engine.decide_all.return_value = []

        with patch("src.scheduler.scheduler._is_market_hours", return_value=True), \
             patch.object(scheduler, "_build_portfolio_state", return_value=MagicMock()):
            scheduler.job_signal_pipeline()

        scheduler.engine.decide_all.assert_called_once()

    def test_signal_pipeline_saves_decisions(self, scheduler):
        """Approved decisions should be saved to the store."""
        ohlcv = pd.DataFrame({
            "timestamp": pd.date_range("2024-01-01", periods=5, freq="D", tz="UTC"),
            "open":  [100.0]*5, "high":  [105.0]*5,
            "low":   [98.0]*5,  "close": [102.0]*5,
            "volume":[1_000_000]*5, "ticker": ["TEST"]*5,
        })
        scheduler.store.load_ohlcv.return_value = ohlcv

        mock_decision = MagicMock()
        scheduler.engine.decide_all.return_value = [mock_decision]
        scheduler.engine.decisions_to_dataframe.return_value = pd.DataFrame(
            [{"ticker": "TEST", "direction": "BUY"}]
        )

        with patch("src.scheduler.scheduler._is_market_hours", return_value=True), \
             patch.object(scheduler, "_build_portfolio_state", return_value=MagicMock()):
            scheduler.job_signal_pipeline()

        scheduler.store.save_signals.assert_called_once()

    def test_signal_pipeline_calls_on_decisions_callback(self, scheduler):
        cb = MagicMock()
        scheduler.on_decisions = cb

        ohlcv = pd.DataFrame({
            "timestamp": pd.date_range("2024-01-01", periods=5, freq="D", tz="UTC"),
            "open":  [100.0]*5, "high":  [105.0]*5,
            "low":   [98.0]*5,  "close": [102.0]*5,
            "volume":[1_000_000]*5, "ticker": ["TEST"]*5,
        })
        scheduler.store.load_ohlcv.return_value = ohlcv
        scheduler.engine.decide_all.return_value = [MagicMock()]
        scheduler.engine.decisions_to_dataframe.return_value = pd.DataFrame([{"ticker": "TEST"}])

        with patch("src.scheduler.scheduler._is_market_hours", return_value=True), \
             patch.object(scheduler, "_build_portfolio_state", return_value=MagicMock()):
            scheduler.job_signal_pipeline()

        cb.assert_called_once()

    def test_data_sync_skips_on_weekend(self, scheduler):
        """data_sync should skip on Saturday/Sunday."""
        with patch("src.scheduler.scheduler._is_weekend", return_value=True):
            scheduler.job_data_sync()
        # MarketDataService should NOT have been imported or called
        # (we just verify no exception is raised)

    def test_drift_check_job_runs(self, scheduler):
        """job_drift_check should produce a DriftReport without error."""
        scheduler.job_drift_check()   # monitor has no trades → no alerts

    def test_drift_check_calls_on_drift_callback(self, scheduler):
        cb = MagicMock()
        scheduler.on_drift = cb
        scheduler.job_drift_check()
        cb.assert_called_once()
        report = cb.call_args[0][0]
        assert isinstance(report, DriftReport)

    def test_signal_pipeline_no_data_is_no_op(self, scheduler):
        """If store has no data, pipeline should be a no-op."""
        scheduler.store.load_ohlcv.return_value = pd.DataFrame()
        with patch("src.scheduler.scheduler._is_market_hours", return_value=True), \
             patch.object(scheduler, "_build_portfolio_state", return_value=MagicMock()):
            scheduler.job_signal_pipeline()
        scheduler.engine.decide_all.assert_not_called()


# ══════════════════════════════════════════════════════════════════════════════
# Market hours helper
# ══════════════════════════════════════════════════════════════════════════════

class TestMarketHoursHelper:
    """
    The gate now asks the venue instead of assuming weekday + 9:30-16:00.

    The three tests that mocked the clock and asserted on weekday numbers were
    pinning that assumption, which is the bug: Christmas Day is a weekday and
    2026-12-24 shut at 13:00 ET. They are replaced by tests of the contract —
    open only inside a session the venue lists — against an injected calendar,
    so the suite still opens no socket.
    """

    @staticmethod
    def _calendar_with(sessions):
        """A MarketCalendar answering from a fixed list of (day, open, close)."""
        from datetime import date as _date, time as _time
        from src.scheduler.market_calendar import MarketCalendar

        class _Entry:
            def __init__(self, day, o, c):
                self.date, self.open, self.close = day, o, c

        entries = [
            _Entry(_date.fromisoformat(d), _time(*o), _time(*c))
            for d, o, c in sessions
        ]
        return MarketCalendar(fetch=lambda start, end: entries)

    @staticmethod
    def _at(moment, calendar, monkeypatch, force=False):
        """Run _is_market_hours() as if it were `moment`, against `calendar`."""
        from datetime import datetime as _datetime
        import src.scheduler.scheduler as sched

        class _Frozen(_datetime):
            @classmethod
            def now(cls, tz=None):
                return moment.astimezone(tz) if tz else moment

        monkeypatch.setattr(sched, "datetime", _Frozen)
        monkeypatch.setattr(sched, "_CALENDAR", calendar)
        monkeypatch.setattr(
            sched, "get_config",
            lambda *a, **k: SimpleNamespace(schedule=SimpleNamespace(force_market_hours=force)),
        )
        return sched._is_market_hours()

    def test_is_market_hours_returns_bool(self):
        result = _is_market_hours()
        assert isinstance(result, bool)

    def test_inside_a_listed_session_is_market_hours(self, monkeypatch):
        from datetime import datetime
        from zoneinfo import ZoneInfo

        cal = self._calendar_with([("2026-12-28", (9, 30), (16, 0))])
        at = datetime(2026, 12, 28, 10, 0, tzinfo=ZoneInfo("America/New_York"))

        assert self._at(at, cal, monkeypatch) is True

    def test_a_weekend_is_not_market_hours(self, monkeypatch):
        """Sunday the 27th: the venue lists no session, so neither do we."""
        from datetime import datetime
        from zoneinfo import ZoneInfo

        cal = self._calendar_with([("2026-12-28", (9, 30), (16, 0))])
        at = datetime(2026, 12, 27, 12, 0, tzinfo=ZoneInfo("America/New_York"))

        assert self._at(at, cal, monkeypatch) is False

    def test_a_holiday_on_a_weekday_is_not_market_hours(self, monkeypatch):
        """
        Christmas Day 2026 was a Friday. The old check saw a weekday inside the
        window and ran thirteen scoring cycles against a shut market.
        """
        from datetime import datetime
        from zoneinfo import ZoneInfo

        cal = self._calendar_with([
            ("2026-12-24", (9, 30), (13, 0)),
            ("2026-12-28", (9, 30), (16, 0)),
        ])
        at = datetime(2026, 12, 25, 11, 0, tzinfo=ZoneInfo("America/New_York"))

        assert self._at(at, cal, monkeypatch) is False

    def test_after_an_early_close_is_not_market_hours(self, monkeypatch):
        """
        2026-12-24 shut at 13:00 ET. The old check kept going to 16:00, and the
        bot ran six more cycles after the close.
        """
        from datetime import datetime
        from zoneinfo import ZoneInfo

        cal = self._calendar_with([("2026-12-24", (9, 30), (13, 0))])
        ET_ = ZoneInfo("America/New_York")

        assert self._at(datetime(2026, 12, 24, 12, 30, tzinfo=ET_), cal, monkeypatch) is True
        assert self._at(datetime(2026, 12, 24, 14, 30, tzinfo=ET_), cal, monkeypatch) is False

    def test_an_unreadable_calendar_stands_down(self, monkeypatch):
        """
        Not knowing is not the same as being open. Assuming a session places
        real orders on a holiday, so the unknown answer is False.
        """
        from datetime import datetime
        from zoneinfo import ZoneInfo
        from src.scheduler.market_calendar import MarketCalendar

        def _boom(start, end):
            raise ConnectionError("calendar endpoint unreachable")

        cal = MarketCalendar(fetch=_boom)
        at = datetime(2026, 12, 28, 10, 0, tzinfo=ZoneInfo("America/New_York"))

        assert self._at(at, cal, monkeypatch) is False

    def test_force_market_hours_bypasses_check(self, monkeypatch):
        """The one deliberate override, for simulation: it ignores the calendar."""
        from datetime import datetime
        from zoneinfo import ZoneInfo

        cal = self._calendar_with([("2026-12-28", (9, 30), (16, 0))])
        at = datetime(2026, 12, 27, 3, 0, tzinfo=ZoneInfo("America/New_York"))

        assert self._at(at, cal, monkeypatch, force=True) is True

    def test_force_market_hours_false_respects_the_calendar(self, monkeypatch):
        from datetime import datetime
        from zoneinfo import ZoneInfo

        cal = self._calendar_with([("2026-12-28", (9, 30), (16, 0))])
        at = datetime(2026, 12, 27, 3, 0, tzinfo=ZoneInfo("America/New_York"))

        assert self._at(at, cal, monkeypatch, force=False) is False


class TestDashboardImport:

    def test_dashboard_module_importable(self):
        """dashboard/app.py should be importable without launching a server."""
        import importlib, sys
        # Prevent Streamlit from executing set_page_config on import
        with patch("streamlit.set_page_config"):
            # Clear cached module if already imported
            sys.modules.pop("dashboard.app", None)
            sys.modules.pop("app", None)
            import importlib.util, pathlib
            spec = importlib.util.spec_from_file_location(
                "dashboard.app",
                str(pathlib.Path(__file__).parent.parent / "dashboard" / "app.py"),
            )
            mod = importlib.util.module_from_spec(spec)
            # Should not raise
            assert mod is not None

    def test_fmt_pct_positive(self):
        with patch("streamlit.set_page_config"):
            import importlib.util, pathlib
            spec = importlib.util.spec_from_file_location(
                "dashboard_app_test",
                str(pathlib.Path(__file__).parent.parent / "dashboard" / "app.py"),
            )
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            assert mod._fmt_pct(0.05)  == "+5.0%"
            assert mod._fmt_pct(-0.10) == "-10.0%"
            assert mod._fmt_pct(float("nan")) == "—"

    def test_fmt_num(self):
        with patch("streamlit.set_page_config"):
            import importlib.util, pathlib
            spec = importlib.util.spec_from_file_location(
                "dashboard_app_test2",
                str(pathlib.Path(__file__).parent.parent / "dashboard" / "app.py"),
            )
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            assert mod._fmt_num(1.234) == "1.23"
            assert mod._fmt_num(float("inf")) == "—"

    def test_direction_color(self):
        with patch("streamlit.set_page_config"):
            import importlib.util, pathlib
            spec = importlib.util.spec_from_file_location(
                "dashboard_app_test3",
                str(pathlib.Path(__file__).parent.parent / "dashboard" / "app.py"),
            )
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            assert "🟢" in mod._direction_color("BUY")
            assert "🔴" in mod._direction_color("SELL")


# ══════════════════════════════════════════════════════════════════════════════
# TradingScheduler — exits are only recorded when the broker confirms a fill
# ══════════════════════════════════════════════════════════════════════════════

def _fake_position(symbol: str, qty: float = 2.0, entry: float = 100.0,
                   current: float = 100.0, plpc: float = 0.0):
    """Minimal stand-in for an Alpaca position object (all fields are strings)."""
    p = MagicMock()
    p.symbol = symbol
    p.qty = str(qty)
    p.avg_entry_price = str(entry)
    p.current_price = str(current)
    p.unrealized_plpc = str(plpc)
    return p


@pytest.fixture
def scheduler_with_executor():
    """Scheduler wired to a real OrderExecutor, with disk writes stubbed out."""
    from src.execution.order_executor import OrderExecutor

    store = MagicMock()
    store.get_open_trade_entries.return_value = {}
    executor = OrderExecutor(dry_run=True)
    executor._save_trailing_stops = MagicMock()
    executor._save_take_profits   = MagicMock()
    executor._save_cooldowns      = MagicMock()
    executor._trailing_stops.clear()
    executor._take_profits.clear()
    return TradingScheduler(
        decision_engine=MagicMock(),
        monitor=ModelMonitor(),
        store=store,
        executor=executor,
    )


def _run_position_check(scheduler, alpaca):
    with patch("src.scheduler.scheduler._is_market_hours", return_value=True), \
         patch("src.ingestion.alpaca_client.AlpacaClient", return_value=alpaca), \
         patch("src.notifications.notify"):
        scheduler.job_position_check()


class TestPositionCheckExitConfirmation:
    """Regression tests: phantom exits (logged sells that never happened).

    An exit may only be written once Alpaca confirms the SELL filled, and at the
    real fill price. If it does not fill, the position is still held, so the
    trailing stop must be re-armed rather than silently dropped.
    """

    def _arm_and_trigger(self, scheduler, ticker="NVDA"):
        """Arm a trailing stop and return a price that triggers it."""
        scheduler.executor.register_trailing_stop(ticker, entry_price=100.0, atr=0.0)
        stop_price = scheduler.executor.get_trailing_stop(ticker)["stop_price"]
        return stop_price - 1.0

    def _alpaca(self, trigger_price, fill_price=None, positions=None):
        alpaca = MagicMock()
        alpaca._trading_client.get_all_positions.return_value = (
            positions if positions is not None else [_fake_position("NVDA")]
        )
        alpaca.get_latest_price.return_value = trigger_price
        alpaca.submit_market_order.return_value = {"order_id": "order-abc"}
        alpaca.wait_for_fill.return_value = fill_price
        return alpaca

    def test_exit_recorded_at_confirmed_fill_price(self, scheduler_with_executor):
        s = scheduler_with_executor
        trigger = self._arm_and_trigger(s)
        alpaca = self._alpaca(trigger, fill_price=91.23)

        _run_position_check(s, alpaca)

        alpaca.submit_market_order.assert_called_once_with("NVDA", 2.0, "sell")
        # Recorded at the broker's fill price, not the quote that tripped the stop
        s.store.close_open_trade.assert_called_once_with("NVDA", 91.23, "trailing_stop")
        assert s.executor.get_trailing_stop("NVDA") is None

    def test_no_exit_recorded_when_sell_does_not_fill(self, scheduler_with_executor):
        s = scheduler_with_executor
        trigger = self._arm_and_trigger(s)
        alpaca = self._alpaca(trigger, fill_price=None)  # accepted but never filled

        _run_position_check(s, alpaca)

        alpaca.submit_market_order.assert_called_once()
        s.store.close_open_trade.assert_not_called()

    def test_unfilled_sell_rearms_the_trailing_stop(self, scheduler_with_executor):
        s = scheduler_with_executor
        trigger = self._arm_and_trigger(s)
        alpaca = self._alpaca(trigger, fill_price=None)

        _run_position_check(s, alpaca)

        # Position is still held, so it must still be protected and retried
        assert s.executor.get_trailing_stop("NVDA") is not None

    def test_rejected_sell_records_nothing_and_rearms(self, scheduler_with_executor):
        s = scheduler_with_executor
        trigger = self._arm_and_trigger(s)
        alpaca = self._alpaca(trigger)
        alpaca.submit_market_order.side_effect = RuntimeError("alpaca rejected the order")

        _run_position_check(s, alpaca)

        s.store.close_open_trade.assert_not_called()
        assert s.executor.get_trailing_stop("NVDA") is not None

    def test_take_profit_exit_requires_a_confirmed_fill(self, scheduler_with_executor):
        s = scheduler_with_executor
        s.executor.register_take_profit("NVDA", 110.0)
        alpaca = self._alpaca(120.0, fill_price=None)

        _run_position_check(s, alpaca)

        s.store.close_open_trade.assert_not_called()
        assert s.executor.get_take_profit("NVDA") == 110.0  # re-armed

    def test_hard_stop_exit_recorded_at_confirmed_fill(self, scheduler_with_executor):
        s = scheduler_with_executor  # no trailing stops armed → hard-stop path only
        position = _fake_position("NVDA", qty=2.0, entry=100.0, current=50.0, plpc=-0.50)
        alpaca = self._alpaca(50.0, fill_price=50.25, positions=[position])

        _run_position_check(s, alpaca)

        alpaca.submit_market_order.assert_called_once_with("NVDA", 2.0, "sell")
        s.store.close_open_trade.assert_called_once_with("NVDA", 50.25, "stop_loss")

    def test_hard_stop_records_nothing_when_sell_does_not_fill(self, scheduler_with_executor):
        s = scheduler_with_executor
        position = _fake_position("NVDA", qty=2.0, entry=100.0, current=50.0, plpc=-0.50)
        alpaca = self._alpaca(50.0, fill_price=None, positions=[position])

        _run_position_check(s, alpaca)

        alpaca.submit_market_order.assert_called_once()
        s.store.close_open_trade.assert_not_called()


class TestBrokerClosedExitBlocksReEntry:
    """
    A late-confirming exit must cool off like any other.

    The stop-loss path sets a 4-hour re-entry block when it sees the fill. When
    the fill confirms after the wait has given up, that path records nothing and
    the broker-closed reconciliation writes the exit instead — and it used to
    write no cooldown with it. The effect was backwards: the exits slowest to
    confirm, which in practice were the largest losses, were the only ones the
    bot could buy straight back on the next cycle.
    """

    def _held_elsewhere(self, scheduler, ticker="NVDA", exit_price=50.25):
        """An audit entry for a position Alpaca no longer reports."""
        import datetime as dt

        scheduler.store.get_open_trade_entries.return_value = {
            ticker: dt.datetime(2026, 12, 21, 14, 0, tzinfo=dt.timezone.utc)
        }
        alpaca = MagicMock()
        alpaca._trading_client.get_all_positions.return_value = []
        alpaca.get_last_filled_sell.return_value = exit_price
        alpaca.get_latest_price.return_value = exit_price
        return alpaca

    def test_the_exit_is_written_for_a_position_the_broker_has_closed(
            self, scheduler_with_executor):
        s = scheduler_with_executor
        alpaca = self._held_elsewhere(s)

        _run_position_check(s, alpaca)

        s.store.close_open_trade.assert_called_once_with("NVDA", 50.25, "broker_closed")

    def test_it_now_blocks_re_entry_too(self, scheduler_with_executor):
        s = scheduler_with_executor
        alpaca = self._held_elsewhere(s)

        _run_position_check(s, alpaca)

        assert "NVDA" in s.executor._cooldown_exits, (
            "a position closed this way can otherwise be bought straight back"
        )
        s.executor._save_cooldowns.assert_called()

    def test_the_block_is_the_same_gate_the_stop_loss_path_uses(
            self, scheduler_with_executor):
        """Not a second rule: the existing BUY gate, reached by the other path."""
        import datetime as dt

        s = scheduler_with_executor
        _run_position_check(s, self._held_elsewhere(s))

        decision = MagicMock()
        decision.direction = "BUY"
        decision.ticker = "NVDA"
        decision.confidence = 0.99
        decision.entry_price = 100.0
        decision.quantity = 1.0

        # The gate is skipped wholesale in dry run, so exercise it for real
        # against a broker that holds nothing and quotes the signal price.
        client = MagicMock()
        client.get_positions.return_value = pd.DataFrame()
        client.get_latest_price.return_value = 100.0
        s.executor.dry_run = False
        s.executor._get_client = MagicMock(return_value=client)

        now = dt.datetime.now(dt.timezone.utc)

        s.executor._cooldown_exits["NVDA"] = now - dt.timedelta(hours=3, minutes=59)
        blocked = s.executor._check_position(decision)
        assert "cooldown" in blocked.lower(), blocked

        s.executor._cooldown_exits["NVDA"] = now - dt.timedelta(hours=4, minutes=1)
        assert "cooldown" not in s.executor._check_position(decision).lower(), (
            "four hours on, the block lifts — the same window as a stop-loss exit"
        )

    def test_a_position_still_held_is_not_cooled_off(self, scheduler_with_executor):
        """The reconciliation only fires for positions the broker has let go."""
        s = scheduler_with_executor
        import datetime as dt
        s.store.get_open_trade_entries.return_value = {
            "NVDA": dt.datetime(2026, 12, 21, 14, 0, tzinfo=dt.timezone.utc)
        }
        alpaca = MagicMock()
        alpaca._trading_client.get_all_positions.return_value = [_fake_position("NVDA")]
        alpaca.get_last_filled_sell.return_value = 50.25
        alpaca.get_latest_price.return_value = 100.0

        _run_position_check(s, alpaca)

        assert "NVDA" not in s.executor._cooldown_exits
        s.store.close_open_trade.assert_not_called()

    def test_no_cooldown_when_no_sell_fill_can_be_found(self, scheduler_with_executor):
        """No confirmed sell means no exit, so nothing to cool off from."""
        s = scheduler_with_executor
        alpaca = self._held_elsewhere(s, exit_price=None)

        _run_position_check(s, alpaca)

        s.store.close_open_trade.assert_not_called()
        assert "NVDA" not in s.executor._cooldown_exits


class TestTheScheduleIsOnTheClock:
    """
    A deploy restart must not push the next run back.

    The recurring jobs used IntervalTrigger, which counts from the moment the
    process starts. Every deploy restarted the clock, so on a day of frequent
    deploys the scoring cycles drifted and thinned out — a restart at :45 moved
    the next 30-minute cycle from :00 to :15, and the next deploy moved it
    again. Anchored to the hour, a restart costs at most the one run that was
    due while the process was down.
    """

    _ON_THE_CLOCK = ("signal_pipeline", "position_check", "discovery_intraday")

    def test_the_recurring_jobs_do_not_measure_from_process_start(self, scheduler):
        from apscheduler.triggers.interval import IntervalTrigger

        for job_id in self._ON_THE_CLOCK:
            job = scheduler._scheduler.get_job(job_id)
            if job is None:
                continue  # discovery is off in this config
            assert not isinstance(job.trigger, IntervalTrigger), (
                f"{job_id} still counts from process start"
            )

    def test_a_restart_does_not_move_the_next_run(self, scheduler):
        """The point of the change, stated as the property it guarantees."""
        import datetime as dt

        job = scheduler._scheduler.get_job("signal_pipeline")
        before = dt.datetime(2026, 12, 21, 11, 45, 0, tzinfo=ET)

        # Two processes that started at different moments agree on the next run,
        # because the trigger is a function of the clock, not of start time.
        first = job.trigger.get_next_fire_time(None, before)
        after_restart = job.trigger.get_next_fire_time(
            None, before + dt.timedelta(seconds=12)
        )

        assert first == after_restart
        assert first.minute % scheduler.config.schedule.signal_interval_min == 0

    def test_the_stop_check_lands_on_the_clock_too(self, scheduler):
        import datetime as dt

        job = scheduler._scheduler.get_job("position_check")
        nxt = job.trigger.get_next_fire_time(
            None, dt.datetime(2026, 12, 21, 11, 2, 30, tzinfo=ET)
        )

        gap = scheduler.config.schedule.position_check_interval_min
        assert nxt.minute % gap == 0 and nxt.second == 0

    def test_lateness_inside_the_process_is_tolerated_once(self, scheduler):
        """
        coalesce collapses several late fires into one; the grace window allows
        a short delay at all.

        These settings do NOT make up a run lost to a restart: the job store is
        MemoryJobStore, so each start registers the jobs afresh and computes the
        next fire from now. A run due during downtime is skipped — deliberately,
        since a catch-up cycle would recompute from current prices anyway and so
        would just be an extra cycle at an arbitrary minute.
        """
        for job_id in self._ON_THE_CLOCK:
            job = scheduler._scheduler.get_job(job_id)
            if job is None:
                continue
            assert job.coalesce is True, f"{job_id} would burst after an outage"
            assert job.misfire_grace_time >= 60, (
                f"{job_id} would silently skip a run missed across a restart"
            )

    def test_an_interval_that_divides_the_hour_becomes_clock_times(self):
        from src.scheduler.scheduler import clock_aligned_trigger

        for minutes in (1, 5, 15, 30):
            trigger = clock_aligned_trigger(minutes)
            assert trigger is not None
            assert str(minutes) in str(trigger)

    def test_hourly_is_the_top_of_the_hour_not_an_invalid_step(self):
        """"*/60" is rejected by APScheduler, so 60 has to mean minute zero."""
        from src.scheduler.scheduler import clock_aligned_trigger

        trigger = clock_aligned_trigger(60)

        assert trigger is not None and "minute='0'" in str(trigger)

    def test_an_interval_that_does_not_divide_the_hour_keeps_the_interval(self):
        """
        "*/7" fires at :00..:56 then waits 11 minutes — worse than what it
        replaces, so those keep the old trigger and say so.
        """
        from src.scheduler.scheduler import clock_aligned_trigger

        for minutes in (7, 45, 90, 0, -5):
            assert clock_aligned_trigger(minutes) is None

    def test_an_inexpressible_interval_is_announced_not_silently_kept(self, scheduler):
        from loguru import logger

        said: list[str] = []
        sink = logger.add(said.append, level="WARNING")
        try:
            trigger = scheduler._every(7, "signal_pipeline")
        finally:
            logger.remove(sink)

        from apscheduler.triggers.interval import IntervalTrigger
        assert isinstance(trigger, IntervalTrigger)
        joined = " ".join(said)
        assert "does not divide the hour" in joined and "signal_pipeline" in joined

    def test_the_fixed_time_jobs_are_untouched(self, scheduler):
        """data_sync, drift and recalibration were already on the clock."""
        from apscheduler.triggers.cron import CronTrigger

        for job_id in ("data_sync", "drift_check", "recalibrate"):
            job = scheduler._scheduler.get_job(job_id)
            assert isinstance(job.trigger, CronTrigger)


# ══════════════════════════════════════════════════════════════════════════════
# The discovery scan's alert — it runs every 30 minutes, so it only speaks up
# when a stock is newly on the watchlist, and then it names the stock.
# ══════════════════════════════════════════════════════════════════════════════

class TestTheDiscoveryScanOnlyAlertsOnSomethingNew:

    def _run_scan(self, scheduler, monkeypatch, outcome: dict, passed_tickers: list[str]):
        """
        Run job_discovery_scan with the scanners stubbed out.

        Args:
            scheduler: The scheduler fixture.
            monkeypatch: pytest monkeypatch.
            outcome: What UniverseManager.add_candidates should report.
            passed_tickers: Tickers that passed screening.

        Returns:
            (sent, manager): the (message, level) pairs passed to notify(), and
            the UniverseManager stub, so a caller can check how it was called.
        """
        from unittest.mock import MagicMock
        import src.notifications as notifications
        import src.discovery.trend_scanner as trend_scanner
        import src.discovery.stock_screener as stock_screener
        import src.discovery.universe_manager as universe_manager
        import src.ingestion.market_data_service as mds_mod
        import src.scheduler.scheduler as sched_mod

        sent: list[tuple[str, str]] = []
        monkeypatch.setattr(
            notifications, "notify",
            lambda message, level="info", ticker="", data=None: sent.append((message, level)),
        )

        # Always inside the scan's window, whatever day the suite runs on.
        monkeypatch.setattr(sched_mod, "_is_weekend", lambda: False)
        monkeypatch.setattr(sched_mod, "_is_market_hours", lambda: True)

        screened = []
        for ticker in passed_tickers:
            st = MagicMock()
            st.ticker = ticker
            st.passed = True
            screened.append(st)

        scanner = MagicMock()
        scanner.scan.return_value = ["one"] * 20       # 20 trending
        screener = MagicMock()
        screener.screen.return_value = screened

        manager = MagicMock()
        manager.add_candidates.return_value = len(outcome)
        manager.last_outcome = outcome

        monkeypatch.setattr(trend_scanner, "TrendScanner", lambda *a, **k: scanner)
        monkeypatch.setattr(stock_screener, "StockScreener", lambda *a, **k: screener)
        monkeypatch.setattr(universe_manager, "UniverseManager", lambda *a, **k: manager)

        # The job fetches a year of bars for any added ticker it has no history
        # for. Left alone this test calls Polygon for real and builds a
        # live-mode broker client. The job swallows exceptions, so the stub has
        # to be inert rather than raising: it returns no bars and records that
        # it was asked.
        self.fetched = mds = MagicMock()
        mds.polygon.fetch_daily_bars.return_value = pd.DataFrame()
        monkeypatch.setattr(mds_mod, "MarketDataService", lambda *a, **k: mds)

        scheduler.job_discovery_scan()
        return sent, manager

    def test_a_scan_that_added_nothing_stays_silent(self, scheduler, monkeypatch):
        """
        This is the message the owner called misleading: it arrived every 30
        minutes saying "20 trending, 3 passed, 0 new" and nothing had happened.
        """
        from src.discovery.universe_manager import OUTCOME_REFRESHED

        sent, _ = self._run_scan(
            scheduler, monkeypatch,
            outcome={"AAAA": OUTCOME_REFRESHED},
            passed_tickers=["AAAA"],
        )

        assert sent == []

    def test_a_scan_that_added_a_stock_names_it(self, scheduler, monkeypatch):
        from src.discovery.universe_manager import OUTCOME_AUTO_APPROVED

        sent, _ = self._run_scan(
            scheduler, monkeypatch,
            outcome={"AAAA": OUTCOME_AUTO_APPROVED},
            passed_tickers=["AAAA"],
        )

        assert len(sent) == 1
        message, level = sent[0]
        assert "AAAA" in message
        assert level == "discovery"

    def test_the_alert_says_nothing_was_bought(self, scheduler, monkeypatch):
        from src.discovery.universe_manager import OUTCOME_ADDED

        sent, _ = self._run_scan(
            scheduler, monkeypatch,
            outcome={"AAAA": OUTCOME_ADDED},
            passed_tickers=["AAAA"],
        )

        assert "bought or sold" in sent[0][0]

    def test_one_alert_covers_several_stocks(self, scheduler, monkeypatch):
        """Not one message per ticker, which is what the old code sent."""
        from src.discovery.universe_manager import OUTCOME_ADDED

        sent, _ = self._run_scan(
            scheduler, monkeypatch,
            outcome={t: OUTCOME_ADDED for t in ("AAAA", "BBBB", "CCCC")},
            passed_tickers=["AAAA", "BBBB", "CCCC"],
        )

        assert len(sent) == 1
        for ticker in ("AAAA", "BBBB", "CCCC"):
            assert ticker in sent[0][0]

    def test_the_old_count_only_message_is_gone(self, scheduler, monkeypatch):
        """
        The exact shape of the complaint: "20 trending, 3 passed, 0 new" with no
        ticker in it must not be sendable any more.
        """
        from src.discovery.universe_manager import OUTCOME_HELD_BACK

        sent, _ = self._run_scan(
            scheduler, monkeypatch,
            outcome={t: OUTCOME_HELD_BACK for t in ("AAAA", "BBBB", "CCCC")},
            passed_tickers=["AAAA", "BBBB", "CCCC"],
        )

        assert sent == []

    def test_the_scan_asks_add_candidates_not_to_double_alert(self, scheduler, monkeypatch):
        """
        add_candidates sends its own per-ticker notifications; with the grouped
        alert they would announce the same event twice.
        """
        from src.discovery.universe_manager import OUTCOME_ADDED

        _, manager = self._run_scan(
            scheduler, monkeypatch,
            outcome={"AAAA": OUTCOME_ADDED},
            passed_tickers=["AAAA"],
        )

        assert manager.add_candidates.call_args.kwargs["per_ticker_alerts"] is False
