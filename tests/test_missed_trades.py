"""
tests/test_missed_trades.py — What the bot turned down, and how it went.

Two things are being pinned here, and they fail in different ways.

The arithmetic: a horizon that cannot be measured must come back as None with a
reason, never as 0.0. A 0.0 reads as "it went nowhere" and would quietly become
a verdict on a gate that has not been judged yet.

The wiring: recording a declined pick must never change a decision. The gates
decide first and the log is told afterwards, so a log that raises, or no log at
all, leaves every decision exactly as it was.
"""
from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

_ROOT = Path(__file__).parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


# ── Helpers ───────────────────────────────────────────────────────────────────

def _log(tmp_path: Path, **kwargs):
    """A NearMissLog writing under tmp_path, recording switched on."""
    from src.monitoring.near_miss_log import NearMissLog
    kwargs.setdefault("sync_to_s3", False)
    kwargs.setdefault("enabled", True)
    return NearMissLog(base_path=str(tmp_path), **kwargs)


def _closes(start: str, values: list[float]) -> pd.Series:
    """
    Closes on consecutive business days from start.

    Args:
        start: First date, YYYY-MM-DD.
        values: Closes, oldest first.

    Returns:
        A Series indexed by date.
    """
    idx = pd.bdate_range(start=start, periods=len(values))
    return pd.Series(values, index=idx)


def _row(**kwargs) -> pd.Series:
    """One near-miss row, with sensible defaults."""
    from src.monitoring.near_miss_log import GATE_REGIME_DOWNTREND, SOURCE_SIGNAL
    base = {
        "recorded_at": datetime(2026, 12, 1, tzinfo=timezone.utc),
        "pick_date": "2026-12-01",
        "ticker": "AAAA",
        "source": SOURCE_SIGNAL,
        "gate": GATE_REGIME_DOWNTREND,
        "gate_detail": "",
        "direction": "BUY",
        "strategy": "momentum",
        "pattern": "strong_roc",
        "confidence": 0.70,
        "confidence_floor": 0.62,
        "price_at_pick": 100.0,
        "would_stop_at": float("nan"),
        "would_target_at": float("nan"),
    }
    base.update(kwargs)
    return pd.Series(base)


# ══════════════════════════════════════════════════════════════════════════════
# Recording
# ══════════════════════════════════════════════════════════════════════════════

class TestRecordingADeclinedPick:

    def test_a_pick_is_written(self, tmp_path: Path):
        from src.monitoring.near_miss_log import GATE_REGIME_DOWNTREND

        log = _log(tmp_path)
        assert log.record("AAAA", GATE_REGIME_DOWNTREND, direction="BUY", price_at_pick=10.0)

        df = log.load_all()
        assert len(df) == 1
        assert df.iloc[0]["ticker"] == "AAAA"
        assert df.iloc[0]["gate"] == GATE_REGIME_DOWNTREND

    def test_nothing_is_written_when_recording_is_off(self, tmp_path: Path):
        from src.monitoring.near_miss_log import GATE_REGIME_DOWNTREND

        log = _log(tmp_path, enabled=False)
        assert log.record("AAAA", GATE_REGIME_DOWNTREND) is False
        assert log.load_all().empty

    def test_the_same_pick_on_the_same_day_is_one_row(self, tmp_path: Path):
        """
        The pipeline runs every 30 minutes and declines the same stock for the
        same reason each time. Without this a quiet day writes hundreds of rows
        that all say one thing.
        """
        from src.monitoring.near_miss_log import GATE_CONFIDENCE_FLOOR

        log = _log(tmp_path)
        for _ in range(5):
            log.record("AAAA", GATE_CONFIDENCE_FLOOR, direction="BUY", price_at_pick=10.0)

        assert len(log.load_all()) == 1

    def test_the_first_price_of_the_day_is_the_one_kept(self, tmp_path: Path):
        """
        The forward return is measured from the price the bot declined at. A
        later cycle is the same decision repeated, not a new pick.
        """
        from src.monitoring.near_miss_log import GATE_CONFIDENCE_FLOOR

        log = _log(tmp_path)
        log.record("AAAA", GATE_CONFIDENCE_FLOOR, direction="BUY", price_at_pick=10.0)
        log.record("AAAA", GATE_CONFIDENCE_FLOOR, direction="BUY", price_at_pick=99.0)

        assert float(log.load_all().iloc[0]["price_at_pick"]) == 10.0

    def test_two_gates_on_one_day_are_two_rows(self, tmp_path: Path):
        from src.monitoring.near_miss_log import GATE_CONFIDENCE_FLOOR, GATE_COOLDOWN

        log = _log(tmp_path)
        log.record("AAAA", GATE_CONFIDENCE_FLOOR, direction="BUY")
        log.record("AAAA", GATE_COOLDOWN, direction="BUY")

        assert len(log.load_all()) == 2

    def test_an_unscored_pick_is_not_recorded_as_a_zero_score(self, tmp_path: Path):
        """
        A watchlist name was never scored. 0.0 would read as "it scored nothing".
        """
        from src.monitoring.near_miss_log import SOURCE_WATCHLIST

        log = _log(tmp_path)
        log.record("AAAA", "watchlist", source=SOURCE_WATCHLIST, confidence=None)

        assert pd.isna(log.load_all().iloc[0]["confidence"])

    def test_a_pick_with_no_price_is_still_recorded(self, tmp_path: Path):
        """
        Dropping the row would make the stock look like it was never followed.
        The scoring reports it as unmeasurable instead.
        """
        log = _log(tmp_path)
        log.record("AAAA", "watchlist", price_at_pick=None)

        df = log.load_all()
        assert len(df) == 1
        assert pd.isna(df.iloc[0]["price_at_pick"])

    def test_recording_never_raises(self, tmp_path: Path, monkeypatch):
        """A logging failure must not reach the trading path."""
        log = _log(tmp_path)
        monkeypatch.setattr(log, "_load", lambda _p: (_ for _ in ()).throw(OSError("disk gone")))

        assert log.record("AAAA", "whatever") is False


class TestClassifyingASkipReason:

    @pytest.mark.parametrize("reason,expected", [
        ("AAAA in cooldown — 150m until re-entry allowed", "cooldown"),
        ("AAAA stopped out 3d ago — confidence 0.65 below re-entry bar (0.70 required for 30d after a stop)",
         "reentry_bar"),
        ("already holding AAAA — skipping duplicate BUY", "already_holding"),
        ("AAAA price drifted 3.1% from signal (signal=$10.00, now=$10.31) — stale signal",
         "stale_price"),
        ("no position in AAAA — skipping SELL (would be short)", "no_position"),
        ("Computed qty=0.0000 — position too small to trade", "position_too_small"),
    ])
    def test_each_known_reason_is_classified(self, reason: str, expected: str):
        from src.monitoring.near_miss_log import gate_for_reason
        assert gate_for_reason(reason) == expected

    def test_an_unknown_reason_is_still_recorded(self):
        """A new skip reason must land somewhere, not vanish."""
        from src.monitoring.near_miss_log import GATE_OTHER, gate_for_reason
        assert gate_for_reason("some reason nobody has written yet") == GATE_OTHER

    def test_an_empty_reason_does_not_crash(self):
        from src.monitoring.near_miss_log import GATE_OTHER, gate_for_reason
        assert gate_for_reason("") == GATE_OTHER


# ══════════════════════════════════════════════════════════════════════════════
# What happened next
# ══════════════════════════════════════════════════════════════════════════════

class TestScoringOnePick:

    def test_a_rise_is_measured_from_the_price_it_was_declined_at(self):
        from src.monitoring.missed_trades import score_pick

        prices = _closes("2026-12-01", [100.0, 110.0, 120.0, 130.0, 140.0])
        pick = score_pick(_row(), prices)

        assert pick.at(1).return_pct == pytest.approx(10.0)
        assert pick.at(3).return_pct == pytest.approx(30.0)

    def test_the_pick_day_itself_is_not_counted_as_day_one(self):
        """Day 1 is the first trading day AFTER the pick."""
        from src.monitoring.missed_trades import score_pick

        prices = _closes("2026-12-01", [100.0, 105.0])
        pick = score_pick(_row(pick_date="2026-12-01"), prices)

        assert pick.at(1).price == pytest.approx(105.0)

    def test_a_pick_too_recent_to_measure_is_none_not_zero(self):
        """
        The failure this guards: 0.0 reads as "it went nowhere" and would be
        counted as a loss for the gate.
        """
        from src.monitoring.missed_trades import score_pick

        prices = _closes("2026-12-01", [100.0, 110.0])
        pick = score_pick(_row(), prices)

        assert pick.at(1).return_pct == pytest.approx(10.0)
        assert pick.at(10).return_pct is None
        assert "too recent" in pick.at(10).error

    def test_a_missing_price_history_is_an_error_not_a_guess(self):
        from src.monitoring.missed_trades import score_pick

        pick = score_pick(_row(), None)

        assert pick.error is not None
        assert "could not be read" in pick.error
        assert pick.too_recent is False, "a failed read is not the same as waiting"
        assert pick.horizons == []

    def test_a_pick_with_no_recorded_price_says_so(self):
        from src.monitoring.missed_trades import score_pick

        pick = score_pick(_row(price_at_pick=float("nan")), _closes("2026-12-01", [1.0] * 20))

        assert "no price was recorded" in pick.error

    def test_the_benchmark_is_measured_over_the_same_days(self):
        """
        The bug this mirrors, from the year-to-date fix: comparing a stock over
        its own days against a benchmark over a different stretch.
        """
        from src.monitoring.missed_trades import score_pick

        prices = _closes("2026-12-01", [100.0, 110.0, 120.0])
        bench  = _closes("2026-12-01", [200.0, 202.0, 204.0])
        pick = score_pick(_row(), prices, bench)

        assert pick.at(1).benchmark_pct == pytest.approx(1.0)
        assert pick.at(1).excess_pct == pytest.approx(9.0)

    def test_no_benchmark_leaves_excess_unknown_not_zero(self):
        from src.monitoring.missed_trades import score_pick

        prices = _closes("2026-12-01", [100.0, 110.0])
        pick = score_pick(_row(), prices, None)

        assert pick.at(1).return_pct == pytest.approx(10.0)
        assert pick.at(1).benchmark_pct is None
        assert pick.at(1).excess_pct is None
        assert "benchmark" in pick.at(1).error

    def test_a_shorter_benchmark_does_not_silently_shift_the_window(self):
        from src.monitoring.missed_trades import score_pick

        prices = _closes("2026-12-01", [100.0, 101.0, 102.0, 103.0])
        bench  = _closes("2026-12-01", [200.0, 201.0])
        pick = score_pick(_row(), prices, bench)

        assert pick.at(1).excess_pct is not None
        assert pick.at(3).excess_pct is None
        assert "fewer than 3" in pick.at(3).error

    def test_the_confidence_is_carried_through(self):
        from src.monitoring.missed_trades import score_pick

        pick = score_pick(_row(confidence=0.61), _closes("2026-12-01", [100.0, 101.0]))
        assert pick.confidence == pytest.approx(0.61)

    def test_an_unscored_pick_has_no_confidence(self):
        from src.monitoring.missed_trades import score_pick

        pick = score_pick(_row(confidence=float("nan")), _closes("2026-12-01", [100.0, 101.0]))
        assert pick.confidence is None


class TestWhatTheBotsOwnStopWouldHaveDone:

    def test_the_target_firing_first_is_reported(self):
        from src.monitoring.missed_trades import score_pick

        prices = _closes("2026-12-01", [100.0, 105.0, 125.0, 130.0])
        pick = score_pick(_row(would_stop_at=93.0, would_target_at=120.0), prices)

        assert pick.simulated_outcome == "target"
        assert pick.target_hit_day == 2

    def test_the_stop_firing_first_is_reported(self):
        from src.monitoring.missed_trades import score_pick

        prices = _closes("2026-12-01", [100.0, 95.0, 90.0, 150.0])
        pick = score_pick(_row(would_stop_at=93.0, would_target_at=120.0), prices)

        assert pick.simulated_outcome == "stop"
        assert pick.stop_hit_day == 2

    def test_neither_firing_reads_as_still_open(self):
        from src.monitoring.missed_trades import score_pick

        prices = _closes("2026-12-01", [100.0, 101.0, 102.0])
        pick = score_pick(_row(would_stop_at=90.0, would_target_at=130.0), prices)

        assert pick.simulated_outcome == "open"
        assert pick.stop_hit_day is None
        assert pick.target_hit_day is None

    def test_no_stop_or_target_recorded_means_no_claim_is_made(self):
        from src.monitoring.missed_trades import score_pick

        pick = score_pick(_row(), _closes("2026-12-01", [100.0, 50.0]))

        assert pick.simulated_outcome is None

    def test_a_sell_is_not_simulated_as_if_it_were_a_buy(self):
        """The bot only sizes long entries this way; pretending otherwise lies."""
        from src.monitoring.missed_trades import score_pick

        prices = _closes("2026-12-01", [100.0, 80.0])
        pick = score_pick(
            _row(direction="SELL", would_stop_at=90.0, would_target_at=130.0), prices
        )

        assert pick.simulated_outcome is None


# ══════════════════════════════════════════════════════════════════════════════
# Is a gate too tight?
# ══════════════════════════════════════════════════════════════════════════════

class TestJudgingAGate:

    def _picks(self, moves: list[float], gate: str = "regime_downtrend", **row_kwargs):
        from src.monitoring.missed_trades import score_pick

        picks = []
        for i, move in enumerate(moves):
            prices = _closes("2026-12-01", [100.0] + [100.0 * (1 + move / 100)] * 12)
            picks.append(score_pick(_row(ticker=f"T{i}", gate=gate, **row_kwargs), prices))
        return picks

    def test_winners_and_losers_are_counted(self):
        from src.monitoring.missed_trades import summarise_by_gate

        picks = self._picks([5.0, 7.0, -3.0])
        v = summarise_by_gate(picks, horizon=10)[0]

        assert v.blocked == 3
        assert v.scored == 3
        assert (v.winners, v.losers) == (2, 1)
        assert v.win_rate == pytest.approx(2 / 3)

    def test_picks_too_recent_to_judge_are_counted_apart(self):
        """
        They must not be averaged in, and they must not disappear — a gate whose
        rejections are all too recent has to look different from one with none.
        """
        from src.monitoring.missed_trades import score_pick, summarise_by_gate

        recent = score_pick(_row(ticker="T9"), _closes("2026-12-01", [100.0, 101.0]))
        v = summarise_by_gate(self._picks([5.0]) + [recent], horizon=10)[0]

        assert v.blocked == 2
        assert v.scored == 1
        assert v.unscored == 1

    def test_nothing_scored_yet_gives_no_win_rate_rather_than_zero(self):
        from src.monitoring.missed_trades import score_pick, summarise_by_gate

        recent = score_pick(_row(), _closes("2026-12-01", [100.0, 101.0]))
        v = summarise_by_gate([recent], horizon=10)[0]

        assert v.scored == 0
        assert v.win_rate is None
        assert v.median_excess_pct is None

    def test_a_gate_the_bot_could_not_have_traded_through_is_excluded(self):
        """
        A SELL it could not place is not a missed opportunity, and counting it
        would make a gate look better or worse than it is.
        """
        from src.monitoring.missed_trades import summarise_by_gate

        picks = self._picks([5.0, 5.0], gate="no_position")
        assert summarise_by_gate(picks, horizon=10) == []

    def test_a_watchlist_name_is_not_evidence_about_a_gate(self):
        from src.monitoring.near_miss_log import SOURCE_WATCHLIST
        from src.monitoring.missed_trades import summarise_by_gate

        picks = self._picks([9.0, 9.0], source=SOURCE_WATCHLIST)
        assert summarise_by_gate(picks, horizon=10) == []

    def test_a_gate_turning_down_winners_is_flagged(self):
        from src.monitoring.missed_trades import summarise_by_gate

        bench = _closes("2026-12-01", [200.0] * 13)
        from src.monitoring.missed_trades import score_pick
        picks = [
            score_pick(
                _row(ticker=f"T{i}"),
                _closes("2026-12-01", [100.0] + [108.0] * 12),
                bench,
            )
            for i in range(12)
        ]
        v = summarise_by_gate(picks, horizon=10)[0]

        assert v.win_rate == 1.0
        assert v.reads_as_too_tight is True

    def test_too_few_picks_is_not_enough_to_flag_a_gate(self):
        """Nine winners is noise. This number starts a look, it does not win an argument."""
        from src.monitoring.missed_trades import score_pick, summarise_by_gate

        bench = _closes("2026-12-01", [200.0] * 13)
        picks = [
            score_pick(_row(ticker=f"T{i}"), _closes("2026-12-01", [100.0] + [108.0] * 12), bench)
            for i in range(9)
        ]
        v = summarise_by_gate(picks, horizon=10)[0]

        assert v.win_rate == 1.0
        assert v.reads_as_too_tight is False

    def test_a_gate_that_saved_money_is_not_flagged(self):
        from src.monitoring.missed_trades import score_pick, summarise_by_gate

        bench = _closes("2026-12-01", [200.0] * 13)
        picks = [
            score_pick(_row(ticker=f"T{i}"), _closes("2026-12-01", [100.0] + [88.0] * 12), bench)
            for i in range(12)
        ]
        v = summarise_by_gate(picks, horizon=10)[0]

        assert v.win_rate == 0.0
        assert v.reads_as_too_tight is False

    def test_an_unknown_horizon_is_refused(self):
        from src.monitoring.missed_trades import summarise_by_gate

        with pytest.raises(ValueError, match="horizon must be one of"):
            summarise_by_gate([], horizon=7)


class TestTheWeeklySummary:

    def test_a_quiet_week_says_so(self):
        from src.monitoring.missed_trades import weekly_summary
        assert "nothing was turned down" in weekly_summary([], [])

    def test_it_says_nothing_was_traded(self):
        from src.monitoring.missed_trades import score_pick, summarise_by_gate, weekly_summary

        picks = [score_pick(_row(), _closes("2026-12-01", [100.0] + [110.0] * 12))]
        text = weekly_summary(summarise_by_gate(picks, horizon=10), picks)

        assert "Nothing here was traded" in text

    def test_unmeasured_picks_are_named_not_dropped(self):
        from src.monitoring.missed_trades import score_pick, summarise_by_gate, weekly_summary

        picks = [score_pick(_row(), _closes("2026-12-01", [100.0, 101.0]))]
        text = weekly_summary(summarise_by_gate(picks, horizon=10), picks)

        assert "too recent" in text


class TestShadowPicksJoinTheReview:

    def _shadow(self, held_back: bool) -> pd.DataFrame:
        return pd.DataFrame([{
            "picked_at": datetime(2026, 12, 1, tzinfo=timezone.utc),
            "pick_date": "2026-12-01",
            "ticker": "AAAA",
            "primary_source": "strength",
            "sources": "strength",
            "discovery_score": 9.0,
            "mention_spike": 1.0,
            "avg_sentiment": 0.0,
            "price_at_pick": 100.0,
            "market_cap": 1e9,
            "held_back": held_back,
        }])

    def test_a_held_back_pick_is_included(self):
        from src.monitoring.missed_trades import shadow_picks_as_rows

        rows = shadow_picks_as_rows(self._shadow(held_back=True))
        assert len(rows) == 1
        assert rows.iloc[0]["source"] == "shadow"
        assert rows.iloc[0]["price_at_pick"] == 100.0

    def test_a_pick_a_live_source_also_found_is_not_a_miss(self):
        from src.monitoring.missed_trades import shadow_picks_as_rows
        assert shadow_picks_as_rows(self._shadow(held_back=False)).empty

    def test_an_empty_shadow_log_is_handled(self):
        from src.monitoring.missed_trades import shadow_picks_as_rows
        assert shadow_picks_as_rows(pd.DataFrame()).empty

    def test_a_shadow_pick_carries_no_invented_score(self):
        from src.monitoring.missed_trades import shadow_picks_as_rows

        rows = shadow_picks_as_rows(self._shadow(held_back=True))
        assert pd.isna(rows.iloc[0]["confidence"])


# ══════════════════════════════════════════════════════════════════════════════
# Recording must not change a decision
# ══════════════════════════════════════════════════════════════════════════════

class TestTheLogNeverChangesADecision:

    def _engine(self, near_miss=None):
        from unittest.mock import MagicMock
        from src.execution.decision_engine import DecisionEngine

        engine = DecisionEngine(
            risk_manager=MagicMock(),
            news_service=MagicMock(),
            near_miss_log=near_miss,
        )
        engine.news.get_sentiment_summary.return_value = {"article_count": 0}
        return engine

    def test_a_regime_block_is_recorded(self, tmp_path: Path):
        from unittest.mock import MagicMock
        from src.signals.confidence_scorer import ScoredSignal

        log = _log(tmp_path)
        engine = self._engine(log)
        signal = ScoredSignal(
            ticker="AAAA", direction="BUY", strategy="momentum", pattern="strong_roc",
            strength=0.7, confidence=0.80, base_confidence=0.80,
            regime_multiplier=1.0, volume_multiplier=1.0, sentiment_multiplier=1.0,
            reason="", blocked=False, block_reason="", features_snapshot={},
        )
        engine.detector = MagicMock()
        engine.detector.detect_actionable.return_value = [MagicMock()]
        engine.scorer = MagicMock()
        engine.scorer.score_all.return_value = [signal]

        engine.decide("AAAA", pd.DataFrame(), entry_price=10.0,
                      portfolio=MagicMock(), market_bullish=False)

        df = log.load_all()
        assert list(df["gate"]) == ["regime_downtrend"]
        assert float(df.iloc[0]["price_at_pick"]) == 10.0
        assert float(df.iloc[0]["confidence"]) == pytest.approx(0.80)

    def test_a_score_far_below_the_floor_is_not_recorded(self, tmp_path: Path):
        """Recording every weak signal would bury the ones that nearly made it."""
        from unittest.mock import MagicMock
        from src.signals.confidence_scorer import ScoredSignal

        log = _log(tmp_path)
        engine = self._engine(log)
        weak = ScoredSignal(
            ticker="AAAA", direction="BUY", strategy="momentum", pattern="p",
            strength=0.3, confidence=0.20, base_confidence=0.20,
            regime_multiplier=1.0, volume_multiplier=1.0, sentiment_multiplier=1.0,
            reason="", blocked=True, block_reason="low", features_snapshot={},
        )
        engine.detector = MagicMock()
        engine.detector.detect_actionable.return_value = [MagicMock()]
        engine.scorer = MagicMock()
        engine.scorer.score_all.return_value = [weak]

        engine.decide("AAAA", pd.DataFrame(), entry_price=10.0, portfolio=MagicMock())

        assert log.load_all().empty

    def test_a_score_just_under_the_floor_is_recorded(self, tmp_path: Path):
        from unittest.mock import MagicMock
        from src.signals.confidence_scorer import ScoredSignal

        log = _log(tmp_path)
        engine = self._engine(log)
        floor = float(engine.config.effective_risk.min_confidence)
        near = ScoredSignal(
            ticker="AAAA", direction="BUY", strategy="momentum", pattern="p",
            strength=0.6, confidence=floor - 0.01, base_confidence=floor,
            regime_multiplier=1.0, volume_multiplier=1.0, sentiment_multiplier=1.0,
            reason="", blocked=True, block_reason="low", features_snapshot={},
        )
        engine.detector = MagicMock()
        engine.detector.detect_actionable.return_value = [MagicMock()]
        engine.scorer = MagicMock()
        engine.scorer.score_all.return_value = [near]

        engine.decide("AAAA", pd.DataFrame(), entry_price=10.0, portfolio=MagicMock())

        df = log.load_all()
        assert list(df["gate"]) == ["confidence_floor"]

    def test_the_same_decision_is_reached_with_no_log_at_all(self, tmp_path: Path):
        """The gate decides; the log is only told. Removing it changes nothing."""
        from unittest.mock import MagicMock
        from src.signals.confidence_scorer import ScoredSignal

        def run(near_miss):
            engine = self._engine(near_miss)
            signal = ScoredSignal(
                ticker="AAAA", direction="BUY", strategy="momentum", pattern="p",
                strength=0.7, confidence=0.80, base_confidence=0.80,
                regime_multiplier=1.0, volume_multiplier=1.0, sentiment_multiplier=1.0,
                reason="", blocked=False, block_reason="", features_snapshot={},
            )
            engine.detector = MagicMock()
            engine.detector.detect_actionable.return_value = [MagicMock()]
            engine.scorer = MagicMock()
            engine.scorer.score_all.return_value = [signal]
            return engine.decide("AAAA", pd.DataFrame(), entry_price=10.0,
                                 portfolio=MagicMock(), market_bullish=False)

        assert run(None) == run(_log(tmp_path)) == []

    def test_a_log_that_raises_does_not_break_the_decision(self):
        from unittest.mock import MagicMock
        from src.signals.confidence_scorer import ScoredSignal

        exploding = MagicMock()
        exploding.record.side_effect = RuntimeError("disk gone")
        engine = self._engine(exploding)
        signal = ScoredSignal(
            ticker="AAAA", direction="BUY", strategy="momentum", pattern="p",
            strength=0.7, confidence=0.80, base_confidence=0.80,
            regime_multiplier=1.0, volume_multiplier=1.0, sentiment_multiplier=1.0,
            reason="", blocked=False, block_reason="", features_snapshot={},
        )
        engine.detector = MagicMock()
        engine.detector.detect_actionable.return_value = [MagicMock()]
        engine.scorer = MagicMock()
        engine.scorer.score_all.return_value = [signal]

        assert engine.decide("AAAA", pd.DataFrame(), entry_price=10.0,
                             portfolio=MagicMock(), market_bullish=False) == []


class TestTheWatchlistIsNeverTraded:

    def test_a_watchlist_name_is_not_in_the_tradeable_universe(self):
        """
        The comparison list is a measuring stick, and the one way this feature
        could cost money is by quietly becoming a universe.

        It also catches the redundant case: PANW, the first name asked for, is
        already in assets.stocks, so it is scored every cycle and a gate that
        turns it down is already recorded with its real confidence. Watching it
        from outside as well would record the same stock twice a day under two
        sources and make it look like it was never tradeable.
        """
        from src.config import get_config

        cfg = get_config()
        for ticker in cfg.analysis.missed_trade_watchlist:
            assert ticker not in cfg.assets.all_tradeable, (
                f"{ticker} is on the comparison watchlist AND tradeable in config"
            )

    def test_a_watchlist_row_is_marked_as_comparison_only(self, tmp_path: Path):
        from src.monitoring.near_miss_log import SOURCE_WATCHLIST

        log = _log(tmp_path)
        log.record("PANW", "watchlist", source=SOURCE_WATCHLIST, price_at_pick=100.0)

        assert log.load_all().iloc[0]["source"] == SOURCE_WATCHLIST

    def test_a_watchlist_pick_is_never_counted_as_tradeable(self, tmp_path: Path):
        from src.monitoring.missed_trades import score_pick
        from src.monitoring.near_miss_log import SOURCE_WATCHLIST

        pick = score_pick(
            _row(source=SOURCE_WATCHLIST, gate="watchlist"),
            _closes("2026-12-01", [100.0] + [150.0] * 12),
        )

        assert pick.could_have_traded is False


class TestTheDashboardRows:

    def test_an_unmeasured_move_is_blank_not_zero(self):
        from dashboard.views.missed_trades import pick_rows
        from src.monitoring.missed_trades import score_pick

        picks = [score_pick(_row(), _closes("2026-12-01", [100.0, 101.0]))]
        row = pick_rows(picks, horizon=10)[0]

        assert row["Move after 10 days"] is None
        assert "too recent" in row["Not measured"]

    def test_the_newest_pick_is_first(self):
        from dashboard.views.missed_trades import pick_rows
        from src.monitoring.missed_trades import score_pick

        prices = _closes("2026-12-01", [100.0] * 20)
        picks = [
            score_pick(_row(pick_date="2026-12-01", ticker="OLD"), prices),
            score_pick(_row(pick_date="2026-12-03", ticker="NEW"), prices),
        ]
        rows = pick_rows(picks, horizon=1)

        assert rows[0]["Stock"] == "NEW"

    def test_a_pick_that_could_not_be_read_says_why(self):
        from dashboard.views.missed_trades import pick_rows
        from src.monitoring.missed_trades import score_pick

        rows = pick_rows([score_pick(_row(), None)], horizon=10)

        assert "could not be read" in rows[0]["Not measured"]


class TestBarsWithATimeOfDay:
    """
    Stored bars carry a time (a daily bar is stamped 02:00 or 05:00, sometimes
    with a timezone). Comparing those to a bare pick date counted the pick day's
    OWN bar as the day after the pick, so day 1 read back the price the pick was
    made at and every move came out as exactly 0.00%. Checking the live data is
    what found it; these keep it found.
    """

    def _stamped(self, start: str, values: list[float], hour: int, tz: str | None):
        idx = pd.bdate_range(start=start, periods=len(values)) + pd.Timedelta(hours=hour)
        if tz:
            idx = idx.tz_localize(tz)
        return pd.Series(values, index=idx)

    @pytest.mark.parametrize("hour,tz", [(5, None), (2, "UTC"), (0, None), (21, None)])
    def test_day_one_is_the_day_after_the_pick(self, hour: int, tz):
        from src.monitoring.missed_trades import score_pick

        prices = self._stamped("2026-12-01", [100.0, 110.0, 120.0], hour, tz)
        pick = score_pick(_row(pick_date="2026-12-01"), prices)

        assert pick.at(1).price == pytest.approx(110.0)
        assert pick.at(1).return_pct == pytest.approx(10.0), (
            "a 0.00% move here means the pick day's own bar was counted as day 1"
        )

    def test_the_benchmark_starts_on_the_pick_day_not_the_day_before(self):
        from src.monitoring.missed_trades import score_pick

        prices = self._stamped("2026-12-01", [100.0, 110.0], 5, None)
        bench  = self._stamped("2026-12-01", [200.0, 210.0], 5, None)
        pick = score_pick(_row(pick_date="2026-12-01"), prices, bench)

        assert pick.at(1).benchmark_pct == pytest.approx(5.0)
        assert pick.at(1).excess_pct == pytest.approx(5.0)

    def test_a_timezone_aware_benchmark_still_lines_up(self):
        from src.monitoring.missed_trades import score_pick

        prices = self._stamped("2026-12-01", [100.0, 110.0], 5, None)
        bench  = self._stamped("2026-12-01", [200.0, 210.0], 2, "UTC")
        pick = score_pick(_row(pick_date="2026-12-01"), prices, bench)

        assert pick.at(1).benchmark_pct == pytest.approx(5.0)

    def test_the_stop_simulation_also_skips_the_pick_day(self):
        from src.monitoring.missed_trades import score_pick

        # The pick day closes below the stop; only later days should be walked.
        prices = self._stamped("2026-12-01", [90.0, 101.0, 102.0], 5, None)
        pick = score_pick(
            _row(pick_date="2026-12-01", price_at_pick=100.0, would_stop_at=93.0,
                 would_target_at=130.0),
            prices,
        )

        assert pick.simulated_outcome == "open"
        assert pick.stop_hit_day is None


# ══════════════════════════════════════════════════════════════════════════════
# The page must survive a config that predates its own section
#
# Streamlit Cloud serves new dashboard files against the src modules the
# container already holds, and a module it has never loaded is read from disk
# regardless — so "new page, old src.config" is a real state. In it
# get_config() returns an AppConfig with no `analysis` attribute, and the page
# took the whole app down with
#     AttributeError: 'AppConfig' object has no attribute 'analysis'
# The smoke suite cannot catch this: it renders against the current config,
# where the section always exists.
# ══════════════════════════════════════════════════════════════════════════════

class _ConfigWithoutAnalysis:
    """An AppConfig as it was before the analysis section shipped."""

    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, name):
        if name == "analysis":
            raise AttributeError("'AppConfig' object has no attribute 'analysis'")
        return getattr(self._inner, name)


@pytest.fixture
def config_without_analysis(monkeypatch):
    """
    Make get_config() return a config with no analysis section.

    Each module does `from src.config import get_config` at import, so it holds
    its OWN reference to the function and patching src.config alone reaches
    none of them. Every module under test here is patched by name — which is
    also the shape of the production bug: the modules a container already
    holds keep whatever they imported.
    """
    import importlib
    import src.config as srccfg

    stale = _ConfigWithoutAnalysis(srccfg.get_config())
    fake = lambda *a, **k: stale                                  # noqa: E731

    monkeypatch.setattr(srccfg, "get_config", fake)
    for name in (
        "src.monitoring.near_miss_log",
        "src.scheduler.scheduler",
        "src.execution.decision_engine",
    ):
        monkeypatch.setattr(importlib.import_module(name), "get_config", fake)
    return stale


class TestAnOlderConfigDoesNotTakeThePageDown:

    def test_the_page_helper_falls_back_to_the_default_benchmark(self, config_without_analysis):
        from dashboard.views.missed_trades import _analysis_config

        assert _analysis_config() is None
        assert getattr(_analysis_config(), "benchmark", "SPY") == "SPY"

    def test_the_near_miss_log_still_constructs(self, config_without_analysis, tmp_path: Path):
        """
        Reading the log must not depend on the section: the enabled flag only
        gates writes, and the dashboard only ever reads.
        """
        from src.monitoring.near_miss_log import NearMissLog

        log = NearMissLog(base_path=str(tmp_path), sync_to_s3=False)
        assert log.enabled is False
        assert log.load_all().empty

    def test_reading_a_recorded_log_still_works(self, tmp_path: Path, config_without_analysis):
        from src.monitoring.near_miss_log import NearMissLog

        NearMissLog(base_path=str(tmp_path), sync_to_s3=False, enabled=True).record(
            "AAAA", "regime_downtrend", direction="BUY", price_at_pick=10.0
        )
        assert len(NearMissLog(base_path=str(tmp_path), sync_to_s3=False).load_all()) == 1

    def test_the_weekly_review_says_so_instead_of_crashing(self, config_without_analysis):
        from unittest.mock import MagicMock
        from src.scheduler.scheduler import TradingScheduler

        sched = TradingScheduler(
            decision_engine=MagicMock(), monitor=MagicMock(), store=MagicMock()
        )
        sched.job_missed_trade_review()   # must not raise

    def test_the_watchlist_recorder_does_not_crash(self, config_without_analysis):
        from unittest.mock import MagicMock
        from src.scheduler.scheduler import TradingScheduler

        sched = TradingScheduler(
            decision_engine=MagicMock(), monitor=MagicMock(), store=MagicMock()
        )
        sched._record_watchlist_picks()   # must not raise


class TestADisabledPatternIsNotAConfidenceFailure:
    """
    13 of the first 18 rows the live bot recorded scored 0.637-0.669 — above the
    0.62 floor — and were filed as confidence-floor misses. They were all
    full_ma_alignment_adx, a pattern switched off after four live losses. The
    scorer's log line said "confidence=0.669 < 0.6", which is not even
    arithmetically possible, and the recorder believed it.
    """

    def _engine(self, near_miss, disabled: list[str]):
        from unittest.mock import MagicMock
        from src.execution.decision_engine import DecisionEngine

        engine = DecisionEngine(
            risk_manager=MagicMock(), news_service=MagicMock(), near_miss_log=near_miss
        )
        engine.news.get_sentiment_summary.return_value = {"article_count": 0}
        engine.config = _ConfigWithDisabled(engine.config, disabled)
        engine.detector = MagicMock()
        engine.detector.detect_actionable.return_value = [MagicMock()]
        engine.scorer = MagicMock()
        return engine

    def _blocked(self, pattern: str, confidence: float):
        from src.signals.confidence_scorer import ScoredSignal
        return ScoredSignal(
            ticker="AAAA", direction="BUY", strategy="trend_following", pattern=pattern,
            strength=0.72, confidence=confidence, base_confidence=confidence,
            regime_multiplier=1.0, volume_multiplier=1.0, sentiment_multiplier=1.0,
            reason="", blocked=True,
            block_reason=f"Pattern '{pattern}' is disabled in config",
            features_snapshot={},
        )

    def test_a_disabled_pattern_gets_its_own_gate(self, tmp_path: Path):
        log = _log(tmp_path)
        engine = self._engine(log, ["full_ma_alignment_adx"])
        engine.scorer.score_all.return_value = [
            self._blocked("full_ma_alignment_adx", 0.669)
        ]

        engine.decide("AAAA", pd.DataFrame(), entry_price=46.70, portfolio=None)

        row = log.load_all().iloc[0]
        assert row["gate"] == "pattern_disabled"
        assert "switched off" in row["gate_detail"]

    def test_it_is_recorded_even_though_it_scored_above_the_floor(self, tmp_path: Path):
        """
        The near-miss margin must not apply: the score had nothing to do with it,
        and a 0.669 setup being turned down is the most interesting row on the page.
        """
        log = _log(tmp_path)
        engine = self._engine(log, ["full_ma_alignment_adx"])
        engine.scorer.score_all.return_value = [
            self._blocked("full_ma_alignment_adx", 0.669)
        ]

        engine.decide("AAAA", pd.DataFrame(), entry_price=46.70, portfolio=None)

        row = log.load_all().iloc[0]
        assert float(row["confidence"]) == pytest.approx(0.669)
        assert float(row["confidence"]) > float(row["confidence_floor"])

    def test_a_genuine_near_floor_miss_keeps_the_floor_gate(self, tmp_path: Path):
        log = _log(tmp_path)
        engine = self._engine(log, ["full_ma_alignment_adx"])
        floor = float(engine.config.effective_risk.min_confidence)
        engine.scorer.score_all.return_value = [self._blocked("death_cross", floor - 0.01)]

        engine.decide("AAAA", pd.DataFrame(), entry_price=10.0, portfolio=None)

        assert log.load_all().iloc[0]["gate"] == "confidence_floor"

    def test_a_disabled_pattern_still_counts_toward_its_gate_verdict(self):
        """
        It was switched off on evidence; whether that still holds is exactly what
        this page is for, so it must not be excluded from the win rate.
        """
        from src.monitoring.missed_trades import GATES_THAT_COULD_HAVE_TRADED
        from src.monitoring.near_miss_log import GATE_PATTERN_DISABLED

        assert GATE_PATTERN_DISABLED in GATES_THAT_COULD_HAVE_TRADED

    def test_the_gate_reads_in_plain_words(self):
        from src.monitoring.missed_trades import GATE_LABELS
        from src.monitoring.near_miss_log import GATE_PATTERN_DISABLED

        label = GATE_LABELS[GATE_PATTERN_DISABLED]
        assert "switched off" in label
        assert "pattern" not in label.lower(), "jargon — say what it means"


class _ConfigWithDisabled:
    """Config wrapper pinning signals.disabled_patterns for a test."""

    def __init__(self, inner, disabled: list[str]):
        self._inner = inner
        self._disabled = disabled

    def __getattr__(self, name):
        if name == "signals":
            class _S:
                disabled_patterns = self._disabled
            return _S()
        return getattr(self._inner, name)


class TestTheScorerGatesOnTheFloorInForce:
    """
    The scorer blocked at risk.min_confidence (0.60) while the bot runs live on
    live_risk (0.62), so its log line disagreed with the floor actually in force
    and a 0.60-0.62 signal was stopped one step later by RiskManager instead —
    the same outcome under the wrong reason.
    """

    def test_the_scorer_reads_the_effective_floor(self):
        import inspect
        from src.signals import confidence_scorer

        src = inspect.getsource(confidence_scorer.ConfidenceScorer.score)
        assert "self.config.effective_risk.min_confidence" in src
        assert "self.config.risk.min_confidence" not in src

    def test_risk_manager_already_enforced_that_floor(self):
        """
        Why this is a relabelling and not a new restriction: the same floor was
        already being applied one step later.
        """
        import inspect
        from src.risk.risk_manager import RiskManager

        src = inspect.getsource(RiskManager.validate)
        assert "cfg = self.config.effective_risk" in src
        assert "signal.confidence < cfg.min_confidence" in src


# ══════════════════════════════════════════════════════════════════════════════
# Waiting is not failing
#
# Every pick made today hit the one "no price history for X after <date>"
# message, because a forward close cannot exist yet. On the page's first real
# day that was every row, and it read as though the price feed were down on the
# one day nothing was wrong with it.
# ══════════════════════════════════════════════════════════════════════════════

class TestAPickTooRecentToMeasure:

    def test_a_pick_made_today_reads_as_waiting_not_broken(self):
        from src.monitoring.missed_trades import score_pick

        prices = _closes("2026-12-14", [100.0] * 8)      # ends before today
        pick = score_pick(
            _row(pick_date="2026-12-23"), prices, as_of=pd.Timestamp("2026-12-23")
        )

        assert pick.too_recent is True
        assert "too recent" in pick.error
        assert "no price history" not in pick.error

    def test_it_says_when_a_figure_will_appear(self):
        from src.monitoring.missed_trades import score_pick

        pick = score_pick(
            _row(pick_date="2026-12-23"),
            _closes("2026-12-14", [100.0] * 8),
            as_of=pd.Timestamp("2026-12-23"),
        )

        assert "next trading day" in pick.error

    def test_a_pick_on_the_last_recorded_day_is_waiting(self):
        """
        Yesterday's pick with yesterday's close as the newest on record: no day
        has closed since, which is waiting, whatever today's date is.
        """
        from src.monitoring.missed_trades import score_pick

        prices = _closes("2026-12-16", [100.0] * 5)      # last business day 2026-12-22
        pick = score_pick(
            _row(pick_date="2026-12-22"), prices, as_of=pd.Timestamp("2026-12-23")
        )

        assert pick.too_recent is True

    def test_a_failed_price_read_is_still_reported_as_a_failure(self):
        from src.monitoring.missed_trades import score_pick

        pick = score_pick(_row(), None, as_of=pd.Timestamp("2026-12-23"))

        assert pick.too_recent is False
        assert "could not be read" in pick.error
        assert pick.at(1) is None, "no figure may be invented for it"

    def test_history_that_stops_before_an_older_pick_is_a_real_gap(self):
        """
        The one case the failure wording is for: the pick is weeks old and the
        stored bars do not reach it. Name the last day actually held so it can
        be chased.
        """
        from src.monitoring.missed_trades import score_pick

        prices = _closes("2026-11-02", [100.0] * 5)      # stops early in November
        pick = score_pick(
            _row(pick_date="2026-12-01"), prices, as_of=pd.Timestamp("2026-12-23")
        )

        assert pick.too_recent is False
        assert "stops at" in pick.error and "sync" in pick.error
        assert "2026-11-06" in pick.error

    def test_a_measurable_pick_is_untouched(self):
        from src.monitoring.missed_trades import score_pick

        pick = score_pick(
            _row(pick_date="2026-12-01"),
            _closes("2026-12-01", [100.0, 110.0] + [110.0] * 18),
            as_of=pd.Timestamp("2026-12-23"),
        )

        assert pick.too_recent is False
        assert pick.error is None
        assert pick.at(1).return_pct == pytest.approx(10.0)

    def test_as_of_defaults_to_today_so_production_needs_no_argument(self):
        """
        score_picks must not need the caller to know the date; the dashboard
        passes nothing.
        """
        from src.monitoring.missed_trades import score_picks
        from src.monitoring.near_miss_log import empty_log

        today = str(pd.Timestamp.now().normalize().date())
        log = pd.concat([empty_log(), pd.DataFrame([_row(pick_date=today).to_dict()])],
                        ignore_index=True)

        picks = score_picks(log, lambda t: _closes("2026-12-01", [100.0] * 3))

        assert picks[0].too_recent is True


class TestTheTableShowsBlanksNotTheWordNone:
    """
    pick_rows is right to put None where a figure is unknown, but a column of
    all-None lands as dtype object and Streamlit prints the literal "None" in
    every cell — which reads as a value, beside a reason that read as a fault.
    """

    def _rows(self):
        from dashboard.views.missed_trades import pick_rows
        from src.monitoring.missed_trades import score_pick

        pick = score_pick(
            _row(pick_date="2026-12-23"),
            _closes("2026-12-14", [100.0] * 8),
            as_of=pd.Timestamp("2026-12-23"),
        )
        return pick_rows([pick], 1)

    def test_an_unknown_move_renders_as_an_empty_cell(self):
        from dashboard.views.missed_trades import pick_table

        frame = pick_table(self._rows())

        for column in ("Move after 1 days", "The market", "Better by"):
            assert frame[column].isna().all()
            assert str(frame[column].dtype) != "object", (
                "object dtype is what Streamlit prints as the word None"
            )

    def test_the_reason_column_says_too_recent(self):
        rows = self._rows()

        assert "too recent" in rows[0]["Not measured"]
        assert "no price history" not in rows[0]["Not measured"]

    def test_a_known_figure_survives_the_conversion(self):
        from dashboard.views.missed_trades import pick_rows, pick_table
        from src.monitoring.missed_trades import score_pick

        pick = score_pick(
            _row(pick_date="2026-12-01"),
            _closes("2026-12-01", [100.0, 110.0] + [110.0] * 18),
            as_of=pd.Timestamp("2026-12-23"),
        )
        frame = pick_table(pick_rows([pick], 1))

        assert frame["Move after 1 days"].iloc[0] == pytest.approx(10.0)
        assert frame["Price then"].iloc[0] == pytest.approx(100.0)

    def test_no_rows_stays_empty(self):
        from dashboard.views.missed_trades import pick_table

        assert pick_table([]).empty
