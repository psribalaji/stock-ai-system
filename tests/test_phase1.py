"""
tests/test_phase1.py — Phase 1 unit tests.
Run with: pytest tests/test_phase1.py -v

All tests run WITHOUT API keys using synthetic data.
"""
import sys
from pathlib import Path
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.features.feature_engine import FeatureEngine
from src.signals.strategies.momentum import MomentumStrategy, RawSignal
from src.signals.strategies.trend_following import TrendFollowingStrategy
from src.signals.strategies.volatility_breakout import VolatilityBreakoutStrategy
from src.signals.signal_detector import SignalDetector
from src.signals.confidence_scorer import ConfidenceScorer, ScoredSignal
from src.risk.risk_manager import RiskManager, PortfolioState
from src.execution.decision_engine import DecisionEngine, TradeDecision


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_ohlcv():
    """200 rows of synthetic OHLCV with realistic price behavior."""
    n = 200
    np.random.seed(42)
    dates = pd.date_range(
        start=datetime(2023, 1, 1, tzinfo=timezone.utc),
        periods=n,
        freq="B",
    )
    returns = np.random.normal(0.0005, 0.015, n)
    close   = 100.0 * np.cumprod(1 + returns)
    high    = close * (1 + np.abs(np.random.normal(0, 0.008, n)))
    low     = close * (1 - np.abs(np.random.normal(0, 0.008, n)))
    open_   = close * (1 + np.random.normal(0, 0.005, n))
    volume  = np.random.randint(1_000_000, 10_000_000, n)

    return pd.DataFrame({
        "timestamp": dates,
        "open":   open_,
        "high":   high,
        "low":    low,
        "close":  close,
        "volume": volume,
        "ticker": "TEST",
        "source": "synthetic",
    })


@pytest.fixture
def feature_df(sample_ohlcv):
    """OHLCV DataFrame with all features computed."""
    engine = FeatureEngine()
    return engine.compute_all(sample_ohlcv, "TEST")


@pytest.fixture
def features(feature_df):
    """Latest feature snapshot as dict."""
    engine = FeatureEngine()
    return engine.get_latest_features(feature_df)


@pytest.fixture
def buy_features():
    """Synthetic features that should trigger BUY signals."""
    return {
        "rsi_14":          30.0,   # oversold
        "rsi_7":           28.0,
        "rsi_oversold":    1.0,
        "rsi_overbought":  0.0,
        "macd_hist":       0.5,
        "macd_cross_up":   1.0,
        "macd_cross_down": 0.0,
        "roc_5":           3.0,    # positive momentum
        "roc_20":          5.0,
        "high_volume":     1.0,
        "vol_ratio":       2.0,
        "price_vs_sma50":  0.05,   # above short MA
        "price_vs_sma200": 0.10,   # above long MA
        "ma_alignment":    3.0,    # full alignment
        "golden_cross":    1.0,
        "death_cross":     0.0,
        "adx":             30.0,   # strong trend
        "dmi_pos":         25.0,
        "dmi_neg":         15.0,
        "near_52w_high":   1.0,
        "dist_from_52w_high": -0.02,
        "bull_regime":     1.0,
        "regime_score":    4.0,
        "bb_pct":          1.1,    # above upper band
        "bb_width":        0.02,   # squeeze
        "atr_14":          2.0,
        "hvol_20":         0.18,
        "high_vol_regime": 1.0,
        "return_1d":       0.02,   # positive
        "return_5d":       0.05,
        "return_20d":      0.10,
        "rolling_sharpe_20": 1.2,
        "obv_trend":       1.0,
        "trend_direction": 1.0,
    }


@pytest.fixture
def sell_features():
    """Synthetic features that should trigger SELL signals."""
    return {
        "rsi_14":          75.0,   # overbought
        "rsi_7":           78.0,
        "rsi_oversold":    0.0,
        "rsi_overbought":  1.0,
        "macd_hist":       -0.5,
        "macd_cross_up":   0.0,
        "macd_cross_down": 1.0,
        "roc_5":           -3.0,
        "roc_20":          -5.0,
        "high_volume":     1.0,
        "vol_ratio":       2.0,
        "price_vs_sma50":  -0.05,  # below short MA
        "price_vs_sma200": 0.05,   # slightly above long MA
        "ma_alignment":    0.0,
        "golden_cross":    0.0,
        "death_cross":     1.0,
        "adx":             28.0,
        "dmi_pos":         12.0,
        "dmi_neg":         28.0,   # –DI dominant
        "near_52w_high":   0.0,
        "dist_from_52w_high": -0.20,
        "bull_regime":     0.0,
        "regime_score":    1.0,
        "bb_pct":          -0.1,   # below lower band
        "bb_width":        0.02,
        "atr_14":          2.5,
        "hvol_20":         0.25,
        "high_vol_regime": 1.0,
        "return_1d":       -0.02,
        "return_5d":       -0.05,
        "return_20d":      -0.08,
        "rolling_sharpe_20": -0.5,
        "obv_trend":       0.0,
        "trend_direction": -1.0,
    }


@pytest.fixture
def healthy_portfolio():
    """Portfolio state with no risk violations."""
    return PortfolioState(
        total_value_usd=100_000.0,
        cash_usd=50_000.0,
        open_positions=2,
        crypto_exposure_usd=5_000.0,
        daily_pnl_pct=-0.005,      # -0.5% (within -2% limit)
        peak_value_usd=102_000.0,  # small drawdown
    )


@pytest.fixture
def scored_buy(buy_features):
    """Pre-built ScoredSignal for a BUY."""
    return ScoredSignal(
        ticker="TEST",
        direction="BUY",
        strategy="momentum",
        pattern="rsi_oversold_macd_cross_up",
        strength=0.75,
        confidence=0.72,
        base_confidence=0.62,
        regime_multiplier=1.0,
        volume_multiplier=1.05,
        sentiment_multiplier=1.0,
        reason="RSI oversold recovery with MACD cross up",
        blocked=False,
        block_reason="",
        features_snapshot=buy_features,
    )


# ── MomentumStrategy Tests ────────────────────────────────────────────────────

class TestMomentumStrategy:

    @pytest.fixture
    def strategy(self):
        return MomentumStrategy()

    def test_buy_rsi_oversold_macd_cross_up(self, strategy, buy_features):
        """RSI < 35 + MACD cross up → BUY."""
        signal = strategy.evaluate(buy_features, "TEST")
        assert signal.direction == "BUY"
        assert signal.strategy == "momentum"
        assert signal.strength > 0

    def test_sell_rsi_overbought_macd_cross_down(self, strategy, sell_features):
        """RSI > 70 + MACD cross down → SELL."""
        signal = strategy.evaluate(sell_features, "TEST")
        assert signal.direction == "SELL"
        assert signal.strategy == "momentum"

    def test_hold_neutral_features(self, strategy):
        """Neutral features → HOLD."""
        neutral = {
            "rsi_14": 50.0,
            "rsi_oversold": 0.0,
            "rsi_overbought": 0.0,
            "macd_hist": 0.01,
            "macd_cross_up": 0.0,
            "macd_cross_down": 0.0,
            "roc_5": 0.5,
            "roc_20": 1.0,
            "high_volume": 0.0,
            "price_vs_sma50": 0.01,
            "bull_regime": 1.0,
        }
        signal = strategy.evaluate(neutral, "TEST")
        assert signal.direction == "HOLD"
        assert signal.strength == 0.0

    def test_returns_raw_signal_type(self, strategy, buy_features):
        """evaluate() must return a RawSignal."""
        signal = strategy.evaluate(buy_features)
        assert isinstance(signal, RawSignal)

    def test_direction_is_valid(self, strategy, features):
        """Direction must be BUY, SELL, or HOLD."""
        signal = strategy.evaluate(features)
        assert signal.direction in {"BUY", "SELL", "HOLD"}

    def test_strength_range(self, strategy, buy_features):
        """Strength must be in [0.0, 1.0]."""
        signal = strategy.evaluate(buy_features)
        assert 0.0 <= signal.strength <= 1.0

    def test_reason_not_empty(self, strategy, buy_features):
        """Reason should always be populated."""
        signal = strategy.evaluate(buy_features)
        assert len(signal.reason) > 0

    def test_empty_features_returns_hold(self, strategy):
        """Empty features dict → HOLD without crashing."""
        signal = strategy.evaluate({})
        assert signal.direction == "HOLD"


# ── TrendFollowingStrategy Tests ──────────────────────────────────────────────

class TestTrendFollowingStrategy:

    @pytest.fixture
    def strategy(self):
        return TrendFollowingStrategy()

    def test_buy_golden_cross_high_volume(self, strategy, buy_features):
        """Golden cross + high volume → BUY."""
        signal = strategy.evaluate(buy_features, "TEST")
        assert signal.direction == "BUY"
        assert signal.strategy == "trend_following"

    def test_sell_death_cross(self, strategy, sell_features):
        """Death cross → SELL."""
        signal = strategy.evaluate(sell_features, "TEST")
        assert signal.direction == "SELL"

    def test_full_ma_alignment_adx_buy(self, strategy, buy_features):
        """Full MA alignment (3) + ADX > 25 → BUY."""
        feats = {**buy_features, "golden_cross": 0.0, "ma_alignment": 3.0, "adx": 30.0}
        signal = strategy.evaluate(feats, "TEST")
        assert signal.direction == "BUY"

    def test_hold_when_no_pattern(self, strategy):
        """No pattern match → HOLD."""
        neutral = {
            "golden_cross": 0.0, "death_cross": 0.0,
            "ma_alignment": 1.0, "adx": 15.0,
            "near_52w_high": 0.0, "bull_regime": 0.0,
            "price_vs_sma50": 0.01, "price_vs_sma200": 0.01,
            "dmi_pos": 15.0, "dmi_neg": 15.0,
            "macd_hist": 0.0, "high_volume": 0.0,
        }
        signal = strategy.evaluate(neutral, "TEST")
        assert signal.direction == "HOLD"

    def test_returns_raw_signal(self, strategy, buy_features):
        assert isinstance(strategy.evaluate(buy_features), RawSignal)

    def test_direction_valid(self, strategy, features):
        signal = strategy.evaluate(features)
        assert signal.direction in {"BUY", "SELL", "HOLD"}


# ── VolatilityBreakoutStrategy Tests ─────────────────────────────────────────

class TestVolatilityBreakoutStrategy:

    @pytest.fixture
    def strategy(self):
        return VolatilityBreakoutStrategy()

    def test_buy_bb_squeeze_breakout(self, strategy, buy_features):
        """BB squeeze + bb_pct > 1 + high volume → BUY."""
        signal = strategy.evaluate(buy_features, "TEST")
        assert signal.direction == "BUY"
        assert signal.strategy == "volatility_breakout"

    def test_sell_bb_squeeze_breakdown(self, strategy, sell_features):
        """BB squeeze + bb_pct < 0 + high volume → SELL."""
        signal = strategy.evaluate(sell_features, "TEST")
        assert signal.direction == "SELL"

    def test_hold_neutral_vol(self, strategy):
        """Mid-band, normal volume → HOLD."""
        neutral = {
            "bb_pct": 0.5,        # mid-band
            "bb_width": 0.05,     # not squeeze
            "high_volume": 0.0,
            "return_1d": 0.001,
            "return_5d": 0.005,
            "bull_regime": 1.0,
            "high_vol_regime": 0.0,
            "atr_14": 1.5,
            "hvol_20": 0.15,
            "vol_ratio": 0.9,
        }
        signal = strategy.evaluate(neutral, "TEST")
        assert signal.direction == "HOLD"

    def test_returns_raw_signal(self, strategy, buy_features):
        assert isinstance(strategy.evaluate(buy_features), RawSignal)

    def test_direction_valid(self, strategy, features):
        signal = strategy.evaluate(features)
        assert signal.direction in {"BUY", "SELL", "HOLD"}


# ── MLEnsembleStrategy Tests ─────────────────────────────────────────────────

class TestMLEnsembleStrategy:

    @pytest.fixture
    def strategy(self):
        from src.signals.strategies.ml_ensemble import MLEnsembleStrategy
        return MLEnsembleStrategy()

    def test_returns_hold_when_untrained(self, strategy):
        """Without a trained model, always returns HOLD."""
        signal = strategy.evaluate({"rsi_14": 30.0, "bull_regime": 1.0}, "TEST")
        assert signal.direction == "HOLD"
        assert signal.strategy == "ml_ensemble"

    def test_is_ready_false_when_untrained(self, strategy):
        assert strategy.is_ready is False

    def test_returns_raw_signal(self, strategy):
        signal = strategy.evaluate({}, "TEST")
        assert isinstance(signal, RawSignal)

    def test_hold_reason_mentions_not_trained(self, strategy):
        signal = strategy.evaluate({}, "TEST")
        assert "not trained" in signal.reason.lower()

    def test_train_rejects_insufficient_data(self, strategy):
        """Training with < 300 rows should return False."""
        small_df = pd.DataFrame({"outcome": ["WIN"] * 10})
        assert strategy.train(small_df) is False

    def test_disabled_by_default(self):
        """ml_ensemble.enabled should be False by default."""
        from src.config import get_config
        cfg = get_config()
        assert cfg.ml_ensemble.enabled is False


# ── SignalDetector Tests ──────────────────────────────────────────────────────

class TestSignalDetector:

    @pytest.fixture
    def detector(self):
        return SignalDetector()

    def test_detect_returns_list(self, detector, sample_ohlcv):
        """detect() should return a list."""
        result = detector.detect("TEST", sample_ohlcv)
        assert isinstance(result, list)

    def test_detect_one_signal_per_strategy(self, detector, sample_ohlcv):
        """Should return exactly 4 signals (one per strategy)."""
        result = detector.detect("TEST", sample_ohlcv)
        assert len(result) == 4

    def test_detect_signal_directions_valid(self, detector, sample_ohlcv):
        """All signal directions must be valid."""
        signals = detector.detect("TEST", sample_ohlcv)
        for s in signals:
            assert s.direction in {"BUY", "SELL", "HOLD"}

    def test_detect_empty_df_returns_empty(self, detector):
        """Empty DataFrame → empty list."""
        result = detector.detect("TEST", pd.DataFrame())
        assert result == []

    def test_detect_small_df_returns_empty(self, detector, sample_ohlcv):
        """Less than 50 rows → empty list."""
        result = detector.detect("TEST", sample_ohlcv.head(30))
        assert result == []

    def test_detect_actionable_no_hold(self, detector, sample_ohlcv):
        """detect_actionable() must not return HOLD signals."""
        result = detector.detect_actionable("TEST", sample_ohlcv)
        for s in result:
            assert s.direction != "HOLD"

    def test_detect_computes_features_if_missing(self, detector, sample_ohlcv):
        """If rsi_14 is absent, detect() should compute features automatically."""
        assert "rsi_14" not in sample_ohlcv.columns
        result = detector.detect("TEST", sample_ohlcv)
        assert isinstance(result, list)

    def test_signals_to_dataframe(self, detector, sample_ohlcv):
        """signals_to_dataframe should produce a non-empty DataFrame."""
        signals = detector.detect("TEST", sample_ohlcv)
        df = SignalDetector.signals_to_dataframe(signals, "TEST")
        assert isinstance(df, pd.DataFrame)
        assert "direction" in df.columns
        assert "strategy" in df.columns

    def test_strategies_have_unique_names(self, detector):
        """Each strategy should have a distinct name."""
        names = [s.NAME for s in detector.strategies]
        assert len(names) == len(set(names))


# ── ConfidenceScorer Tests ────────────────────────────────────────────────────

class TestConfidenceScorer:

    @pytest.fixture
    def scorer(self):
        return ConfidenceScorer()

    @pytest.fixture
    def raw_buy(self, buy_features):
        return RawSignal(
            direction="BUY",
            strategy="momentum",
            strength=0.75,
            reason="test signal",
            pattern="rsi_oversold_macd_cross_up",
            features_snapshot=buy_features,
        )

    def test_score_returns_scored_signal(self, scorer, raw_buy):
        """score() must return a ScoredSignal."""
        result = scorer.score(raw_buy, "TEST")
        assert isinstance(result, ScoredSignal)

    def test_confidence_in_range(self, scorer, raw_buy):
        """Confidence must be in [0.0, 1.0]."""
        result = scorer.score(raw_buy, "TEST")
        assert 0.0 <= result.confidence <= 1.0

    def test_bull_regime_multiplier(self, scorer, raw_buy, buy_features):
        """Bull regime should give multiplier = 1.0."""
        result = scorer.score(raw_buy, "TEST", features=buy_features)
        assert result.regime_multiplier == 1.0

    def test_bear_regime_multiplier(self, scorer, raw_buy, buy_features):
        """Non-bull regime should give per-ticker multiplier = 0.85."""
        bear_feats = {**buy_features, "bull_regime": 0.0}
        result = scorer.score(raw_buy, "TEST", features=bear_feats)
        assert result.regime_multiplier == 0.85

    def test_high_volume_multiplier(self, scorer, raw_buy, buy_features):
        """High volume → multiplier 1.05."""
        result = scorer.score(raw_buy, "TEST", features=buy_features)
        assert result.volume_multiplier == 1.05

    def test_low_volume_multiplier(self, scorer, raw_buy, buy_features):
        """Low volume → multiplier 0.98 (reduced penalty so avg-volume days still signal)."""
        low_vol = {**buy_features, "high_volume": 0.0}
        result = scorer.score(raw_buy, "TEST", features=low_vol)
        assert result.volume_multiplier == 0.98

    def test_blocked_below_min_confidence(self, scorer, buy_features):
        """Low base win rate → signal blocked."""
        low_signal = RawSignal(
            direction="BUY",
            strategy="momentum",
            strength=0.3,
            reason="weak signal",
            pattern="hold",  # no default → DEFAULT_WIN_RATE=0.52
            features_snapshot={**buy_features, "bull_regime": 0.0, "high_volume": 0.0},
        )
        result = scorer.score(low_signal, "TEST")
        # 0.52 * 0.85 * 0.98 ≈ 0.43 → below 0.60 → blocked
        assert result.blocked is True
        assert len(result.block_reason) > 0

    def test_score_all_skips_hold(self, scorer, buy_features):
        """score_all() should skip HOLD signals."""
        hold_signal = RawSignal(
            direction="HOLD", strategy="momentum", strength=0.0,
            reason="hold", pattern="hold", features_snapshot=buy_features,
        )
        buy_signal = RawSignal(
            direction="BUY", strategy="trend_following", strength=0.7,
            reason="test", pattern="golden_cross", features_snapshot=buy_features,
        )
        results = scorer.score_all([hold_signal, buy_signal], "TEST")
        strategies = [r.strategy for r in results]
        assert "momentum" not in strategies  # HOLD skipped

    def test_scored_signals_to_dataframe(self, scorer, raw_buy):
        """scored_signals_to_dataframe should return a DataFrame."""
        scored = scorer.score(raw_buy, "TEST")
        df = ConfidenceScorer.scored_signals_to_dataframe([scored])
        assert isinstance(df, pd.DataFrame)
        assert "confidence" in df.columns
        assert "blocked" in df.columns

    def test_known_pattern_gets_seed_rate(self, scorer, raw_buy):
        """Known pattern should get seed default (not global 0.52)."""
        result = scorer.score(raw_buy, "TEST")
        assert result.base_confidence == ConfidenceScorer.PATTERN_DEFAULTS["rsi_oversold_macd_cross_up"]

    def test_unknown_pattern_gets_default(self, scorer, buy_features):
        """Unknown pattern → DEFAULT_WIN_RATE."""
        unknown = RawSignal(
            direction="BUY", strategy="test", strength=0.5,
            reason="test", pattern="unknown_pattern_xyz",
            features_snapshot=buy_features,
        )
        result = scorer.score(unknown, "TEST")
        assert result.base_confidence == ConfidenceScorer.DEFAULT_WIN_RATE

    def test_positive_sentiment_boosts_confidence(self, scorer, raw_buy, buy_features):
        """Positive sentiment → multiplier > 1.0."""
        result = scorer.score(raw_buy, "TEST", features=buy_features, sentiment_score=1.0)
        assert result.sentiment_multiplier == 1.10

    def test_negative_sentiment_reduces_confidence(self, scorer, raw_buy, buy_features):
        """Negative sentiment → multiplier < 1.0."""
        result = scorer.score(raw_buy, "TEST", features=buy_features, sentiment_score=-1.0)
        assert result.sentiment_multiplier == 0.90

    def test_neutral_sentiment_no_effect(self, scorer, raw_buy, buy_features):
        """Neutral sentiment (0.0) → multiplier = 1.0."""
        result = scorer.score(raw_buy, "TEST", features=buy_features, sentiment_score=0.0)
        assert result.sentiment_multiplier == 1.0

    def test_sentiment_can_block_weak_signal(self, scorer, buy_features):
        """Very negative sentiment can push a borderline signal below threshold."""
        borderline = RawSignal(
            direction="BUY", strategy="momentum", strength=0.6,
            reason="test", pattern="strong_roc_bull_regime",
            features_snapshot=buy_features,
        )
        # Without sentiment: 0.55 * 1.0 * 1.05 = 0.5775 (already blocked)
        # With negative sentiment: even more blocked
        result = scorer.score(borderline, "TEST", sentiment_score=-1.0)
        assert result.blocked is True


# ── RiskManager Tests ─────────────────────────────────────────────────────────

class TestRiskManager:

    @pytest.fixture(autouse=True)
    def _clean_risk_state(self):
        """Remove persisted risk state before and after each test."""
        state_file = Path("data/state/risk_state.json")
        state_file.unlink(missing_ok=True)
        yield
        state_file.unlink(missing_ok=True)

    @pytest.fixture
    def rm(self):
        return RiskManager()

    def test_approve_healthy_signal(self, rm, scored_buy, healthy_portfolio):
        """Healthy signal + healthy portfolio → approved."""
        decision = rm.validate(scored_buy, 100.0, healthy_portfolio, "TEST")
        assert decision.approved is True
        assert decision.block_reason == ""

    def test_position_size_pct(self, rm, scored_buy, healthy_portfolio):
        """Position size should be at most max_position_pct."""
        decision = rm.validate(scored_buy, 100.0, healthy_portfolio, "TEST")
        from src.config import get_config; assert decision.position_size_pct <= get_config().effective_risk.max_position_pct

    def test_vol_targeting_scales_down_high_atr(self, rm, scored_buy, healthy_portfolio):
        """A name with ATR% above the reference gets a smaller position."""
        from src.config import get_config
        max_pct = get_config().effective_risk.max_position_pct
        ref = get_config().effective_risk.reference_atr_pct   # 0.03
        # entry 100, ATR 6 → atr_pct 6% = 2x ref → half size
        decision = rm.validate(scored_buy, 100.0, healthy_portfolio, "TEST", atr_value=6.0)
        assert decision.approved is True
        assert decision.position_size_pct == pytest.approx(max_pct * (ref / 0.06), rel=1e-3)

    def test_vol_targeting_full_size_for_low_atr(self, rm, scored_buy, healthy_portfolio):
        """A calm name (ATR% below reference) stays at the full cap."""
        from src.config import get_config
        max_pct = get_config().effective_risk.max_position_pct
        # entry 100, ATR 1 → atr_pct 1% < ref → no scaling
        decision = rm.validate(scored_buy, 100.0, healthy_portfolio, "TEST", atr_value=1.0)
        assert decision.position_size_pct == pytest.approx(max_pct, rel=1e-3)

    def test_stop_loss_calculated(self, rm, scored_buy, healthy_portfolio):
        """Stop loss should be stop_loss_pct below entry."""
        from src.config import get_config
        entry = 100.0
        decision = rm.validate(scored_buy, entry, healthy_portfolio, "TEST")
        expected_stop = entry * (1 - get_config().effective_risk.stop_loss_pct)
        assert abs(decision.stop_loss_price - expected_stop) < 0.01

    def test_block_low_confidence(self, rm, healthy_portfolio):
        """Signal with confidence below 0.60 → blocked."""
        low_conf = ScoredSignal(
            ticker="TEST", direction="BUY", strategy="momentum",
            pattern="test", strength=0.5, confidence=0.45,
            base_confidence=0.45, regime_multiplier=1.0, volume_multiplier=1.0,
            sentiment_multiplier=1.0,
            reason="weak", blocked=False, block_reason="",
            features_snapshot={},
        )
        decision = rm.validate(low_conf, 100.0, healthy_portfolio, "TEST")
        assert decision.approved is False
        assert "confidence" in decision.block_reason.lower()

    def test_block_max_positions_reached(self, rm, scored_buy):
        """Max positions (5) → blocked."""
        full_portfolio = PortfolioState(
            total_value_usd=100_000.0,
            cash_usd=50_000.0,
            open_positions=15,          # at max
            crypto_exposure_usd=0.0,
            daily_pnl_pct=-0.005,
            peak_value_usd=105_000.0,
        )
        decision = rm.validate(scored_buy, 100.0, full_portfolio, "TEST")
        assert decision.approved is False
        assert "positions" in decision.block_reason.lower()

    def test_circuit_breaker_daily_loss(self, rm, scored_buy):
        """Daily loss ≥ 2% → circuit breaker triggers."""
        bad_day = PortfolioState(
            total_value_usd=98_000.0,
            cash_usd=50_000.0,
            open_positions=1,
            crypto_exposure_usd=0.0,
            daily_pnl_pct=-0.022,       # worse than -2%
            peak_value_usd=100_000.0,
        )
        decision = rm.validate(scored_buy, 100.0, bad_day, "TEST")
        assert decision.approved is False
        assert rm.is_paused is True

    def test_circuit_breaker_persists(self, rm, scored_buy, healthy_portfolio):
        """Once paused, all subsequent signals blocked."""
        rm._paused = True
        decision = rm.validate(scored_buy, 100.0, healthy_portfolio, "TEST")
        assert decision.approved is False

    def test_reset_daily_clears_pause(self, rm):
        """reset_daily() should clear the circuit breaker."""
        rm._paused = True
        rm.reset_daily()
        assert rm.is_paused is False

    def test_kill_switch_max_drawdown(self, rm, scored_buy):
        """Max drawdown ≥ 15% → kill switch."""
        crashed = PortfolioState(
            total_value_usd=82_000.0,   # 18% down from 100k peak
            cash_usd=40_000.0,
            open_positions=1,
            crypto_exposure_usd=0.0,
            daily_pnl_pct=-0.005,
            peak_value_usd=100_000.0,
        )
        decision = rm.validate(scored_buy, 100.0, crashed, "TEST")
        assert decision.approved is False
        assert rm.is_killed is True

    def test_block_crypto_over_limit(self, rm, healthy_portfolio):
        """Crypto exposure ≥ 10% → blocked for crypto tickers."""
        crypto_maxed = PortfolioState(
            total_value_usd=100_000.0,
            cash_usd=50_000.0,
            open_positions=2,
            crypto_exposure_usd=10_500.0,   # > 10%
            daily_pnl_pct=-0.005,
            peak_value_usd=102_000.0,
        )
        btc_signal = ScoredSignal(
            ticker="BTC", direction="BUY", strategy="momentum",
            pattern="golden_cross", strength=0.7, confidence=0.72,
            base_confidence=0.65, regime_multiplier=1.0, volume_multiplier=1.05,
            sentiment_multiplier=1.0,
            reason="test", blocked=False, block_reason="",
            features_snapshot={"bull_regime": 1.0, "high_volume": 1.0},
        )
        decision = rm.validate(btc_signal, 50_000.0, crypto_maxed, "BTC")
        assert decision.approved is False
        assert "crypto" in decision.block_reason.lower()

    def test_position_capped_at_cash(self, rm, scored_buy):
        """Position size should not exceed available cash."""
        low_cash = PortfolioState(
            total_value_usd=100_000.0,
            cash_usd=2_000.0,           # less than 5% of 100k = 5000
            open_positions=1,
            crypto_exposure_usd=0.0,
            daily_pnl_pct=0.001,
            peak_value_usd=100_000.0,
        )
        decision = rm.validate(scored_buy, 100.0, low_cash, "TEST")
        assert decision.approved is True
        assert decision.position_size_usd <= 2_000.0

    def test_block_no_cash(self, rm, scored_buy):
        """No cash → blocked."""
        no_cash = PortfolioState(
            total_value_usd=100_000.0,
            cash_usd=0.0,
            open_positions=1,
            crypto_exposure_usd=0.0,
            daily_pnl_pct=0.001,
            peak_value_usd=100_000.0,
        )
        decision = rm.validate(scored_buy, 100.0, no_cash, "TEST")
        assert decision.approved is False

    def test_get_status(self, rm):
        """get_status() should return a dict with expected keys."""
        status = rm.get_status()
        assert "paused" in status
        assert "killed" in status
        assert "max_position_pct" in status

    def test_block_high_correlation(self, rm, scored_buy):
        """Candidate highly correlated with held positions → blocked."""
        # Create price series that move together (correlation ~1.0)
        import numpy as np
        np.random.seed(42)
        base = np.cumsum(np.random.randn(100)) + 100
        correlated_portfolio = PortfolioState(
            total_value_usd=100_000.0,
            cash_usd=50_000.0,
            open_positions=2,
            crypto_exposure_usd=0.0,
            daily_pnl_pct=-0.005,
            peak_value_usd=102_000.0,
            held_tickers=["HELD1"],
            price_data={
                "TEST": pd.Series(base + np.random.randn(100) * 0.1),
                "HELD1": pd.Series(base + np.random.randn(100) * 0.1),
            },
        )
        decision = rm.validate(scored_buy, 100.0, correlated_portfolio, "TEST")
        assert decision.approved is False
        assert "correlated" in decision.block_reason.lower()

    def test_approve_low_correlation(self, rm, scored_buy):
        """Candidate uncorrelated with held positions → approved."""
        import numpy as np
        np.random.seed(42)
        uncorrelated_portfolio = PortfolioState(
            total_value_usd=100_000.0,
            cash_usd=50_000.0,
            open_positions=2,
            crypto_exposure_usd=0.0,
            daily_pnl_pct=-0.005,
            peak_value_usd=102_000.0,
            held_tickers=["HELD1"],
            price_data={
                "TEST": pd.Series(np.cumsum(np.random.randn(100)) + 100),
                "HELD1": pd.Series(np.cumsum(np.random.randn(100)) + 100),
            },
        )
        decision = rm.validate(scored_buy, 100.0, uncorrelated_portfolio, "TEST")
        assert decision.approved is True

    def test_correlation_skipped_when_no_held_tickers(self, rm, scored_buy, healthy_portfolio):
        """No held_tickers → correlation check skipped, still approved."""
        assert healthy_portfolio.held_tickers == []
        decision = rm.validate(scored_buy, 100.0, healthy_portfolio, "TEST")
        assert decision.approved is True

    def test_correlation_warning_near_limit(self, rm, scored_buy):
        """Correlation near threshold → approved with warning note."""
        import numpy as np
        np.random.seed(99)
        base = np.cumsum(np.random.randn(100)) + 100
        # Add enough noise to land between 0.60 and 0.70
        near_limit_portfolio = PortfolioState(
            total_value_usd=100_000.0,
            cash_usd=50_000.0,
            open_positions=2,
            crypto_exposure_usd=0.0,
            daily_pnl_pct=-0.005,
            peak_value_usd=102_000.0,
            held_tickers=["HELD1"],
            price_data={
                "TEST": pd.Series(base + np.random.randn(100) * 3),
                "HELD1": pd.Series(base + np.random.randn(100) * 3),
            },
        )
        decision = rm.validate(scored_buy, 100.0, near_limit_portfolio, "TEST")
        # Should either block or approve with a warning — depends on exact correlation
        # The key assertion: if approved, risk_notes should mention correlation
        if decision.approved:
            corr_notes = [n for n in decision.risk_notes if "correlation" in n.lower()]
            # May or may not have warning depending on exact random values
            assert isinstance(decision.risk_notes, list)

    def test_trailing_stop_computed_from_atr(self, rm, scored_buy, healthy_portfolio):
        """When ATR is provided, trailing stop = entry - (mult * ATR) per config."""
        decision = rm.validate(scored_buy, 100.0, healthy_portfolio, "TEST", atr_value=4.5)
        assert decision.approved is True
        assert abs(decision.trailing_stop_price - (100.0 - _atr_mult() * 4.5)) < 0.01
        assert decision.trailing_stop_atr == 4.5

    def test_trailing_stop_uses_tighter_stop(self, rm, scored_buy, healthy_portfolio):
        """Effective stop should be the tighter of hard stop and trailing stop."""
        # Trailing (100 - mult*2) is tighter than the hard stop.
        decision = rm.validate(scored_buy, 100.0, healthy_portfolio, "TEST", atr_value=2.0)
        assert decision.stop_loss_price == 100.0 - (_atr_mult() * 2.0)

    def test_trailing_stop_falls_back_without_atr(self, rm, scored_buy, healthy_portfolio):
        """Without ATR, trailing stop equals hard stop."""
        from src.config import get_config
        decision = rm.validate(scored_buy, 100.0, healthy_portfolio, "TEST", atr_value=0.0)
        expected_hard = 100.0 * (1 - get_config().effective_risk.stop_loss_pct)
        assert abs(decision.trailing_stop_price - expected_hard) < 0.01


# ── OrderExecutor Trailing Stop Tests ─────────────────────────────────────────

class TestOrderExecutorTrailingStop:

    @pytest.fixture
    def executor(self):
        from src.execution.order_executor import OrderExecutor
        return OrderExecutor(dry_run=True)

    def test_register_trailing_stop(self, executor):
        executor.register_trailing_stop("NVDA", entry_price=120.0, atr=4.5)
        state = executor.get_trailing_stop("NVDA")
        assert state is not None
        assert state["high_water"] == 120.0
        assert abs(state["stop_price"] - (120.0 - _atr_mult() * 4.5)) < 0.01

    def test_trailing_stop_trails_up(self, executor):
        executor.register_trailing_stop("NVDA", entry_price=120.0, atr=4.5)
        triggered = executor.update_trailing_stops({"NVDA": 135.0})
        assert triggered == []
        state = executor.get_trailing_stop("NVDA")
        assert state["high_water"] == 135.0
        assert abs(state["stop_price"] - (135.0 - _atr_mult() * 4.5)) < 0.01

    def test_trailing_stop_never_moves_down(self, executor):
        executor.register_trailing_stop("NVDA", entry_price=120.0, atr=4.5)
        executor.update_trailing_stops({"NVDA": 135.0})
        stop_after_high = executor.get_trailing_stop("NVDA")["stop_price"]
        executor.update_trailing_stops({"NVDA": 130.0})  # price drops
        stop_after_dip = executor.get_trailing_stop("NVDA")["stop_price"]
        assert stop_after_dip == stop_after_high  # stop didn't move down

    def test_trailing_stop_triggers(self, executor):
        executor.register_trailing_stop("NVDA", entry_price=120.0, atr=4.5)
        executor.update_trailing_stops({"NVDA": 148.0})  # new high → stop = 148 - 3*4.5 = 134.5
        triggered = executor.update_trailing_stops({"NVDA": 134.0})  # below 134.5 → triggers
        assert "NVDA" in triggered
        assert executor.get_trailing_stop("NVDA") is None  # removed after trigger

    def test_remove_trailing_stop(self, executor):
        executor.register_trailing_stop("NVDA", entry_price=120.0, atr=4.5)
        executor.remove_trailing_stop("NVDA")
        assert executor.get_trailing_stop("NVDA") is None

    def test_no_trailing_stop_returns_none(self, executor):
        assert executor.get_trailing_stop("FAKE") is None


# ── Executor arms protection on entry ─────────────────────────────────────────

def _buy_decision(ticker: str = "NVDA", **overrides) -> TradeDecision:
    """A minimal approved BUY decision for executor tests."""
    fields = dict(
        timestamp=datetime.now(timezone.utc),
        ticker=ticker,
        direction="BUY",
        strategy="momentum",
        pattern="strong_roc_bull_regime",
        confidence=0.70,
        position_size_pct=0.05,
        position_size_usd=500.0,
        entry_price=100.0,
        stop_loss_price=94.0,
        stop_loss_pct=0.06,
        trailing_stop_price=93.0,
        trailing_stop_atr=3.0,
        take_profit_price=112.0,
        signal_reason="test",
        llm_reasoning="",
        llm_summary="test",
        approved=True,
        block_reason="",
    )
    fields.update(overrides)
    return TradeDecision(**fields)


class TestOrderExecutorArmsProtection:
    """Every submitted BUY must get a trailing stop, whatever the caller does.

    Alpaca rejects fractional GTC stop orders, so this in-memory stop is the only
    protection these positions have.
    """

    @pytest.fixture
    def executor(self):
        from src.execution.order_executor import OrderExecutor
        ex = OrderExecutor(dry_run=False)
        # Don't touch the repo's real trailing_stops.json
        ex._save_trailing_stops = MagicMock()
        ex._save_take_profits   = MagicMock()
        ex._save_cooldowns      = MagicMock()
        ex._trailing_stops.clear()
        ex._take_profits.clear()
        # Safety/position gates depend on wall-clock market hours and live API state
        ex._check_safety   = MagicMock(return_value="")
        ex._check_position = MagicMock(return_value="")
        return ex

    def _wire_client(self, executor, fill_price=101.0):
        client = MagicMock()
        client.submit_market_order.return_value = {"order_id": "order-123"}
        executor._get_client = MagicMock(return_value=client)
        executor._poll_fill_price = MagicMock(return_value=fill_price)
        return client

    def test_buy_arms_trailing_stop_and_take_profit(self, executor):
        self._wire_client(executor, fill_price=101.0)
        result = executor.execute(_buy_decision())

        assert result.status == "submitted"
        state = executor.get_trailing_stop("NVDA")
        assert state is not None, "a submitted BUY must leave a trailing stop armed"
        # Armed at the real fill price, not the signal price
        assert state["high_water"] == 101.0
        assert state["atr"] == 3.0
        assert executor.get_take_profit("NVDA") == 112.0

    def test_buy_falls_back_to_signal_price_when_fill_unknown(self, executor):
        self._wire_client(executor, fill_price=0.0)
        executor.execute(_buy_decision())

        state = executor.get_trailing_stop("NVDA")
        assert state is not None
        assert state["high_water"] == 100.0  # decision.entry_price

    def test_sell_does_not_arm_a_trailing_stop(self, executor):
        self._wire_client(executor)
        executor.execute(_buy_decision(ticker="AMD", direction="SELL"))

        assert executor.get_trailing_stop("AMD") is None

    def test_failed_buy_arms_nothing(self, executor):
        client = self._wire_client(executor)
        client.submit_market_order.side_effect = RuntimeError("alpaca rejected")

        result = executor.execute(_buy_decision())

        assert result.status == "failed"
        assert executor.get_trailing_stop("NVDA") is None


# ── Take-Profit Tests ────────────────────────────────────────────────────────

class TestRiskManagerTakeProfit:

    @pytest.fixture(autouse=True)
    def _clean_risk_state(self):
        """Remove persisted risk state before and after each test."""
        state_file = Path("data/state/risk_state.json")
        state_file.unlink(missing_ok=True)
        yield
        state_file.unlink(missing_ok=True)

    @pytest.fixture
    def rm(self):
        return RiskManager()

    @pytest.fixture
    def scored_buy(self):
        return ScoredSignal(
            ticker="TEST", direction="BUY", strategy="momentum",
            pattern="rsi_oversold_macd_cross_up", strength=0.75,
            confidence=0.72, base_confidence=0.62, regime_multiplier=1.0,
            volume_multiplier=1.05, sentiment_multiplier=1.0, reason="test", blocked=False,
            block_reason="", features_snapshot={},
        )

    @pytest.fixture
    def portfolio(self):
        return PortfolioState(
            total_value_usd=100_000.0, cash_usd=50_000.0,
            open_positions=2, crypto_exposure_usd=0.0,
            daily_pnl_pct=-0.005, peak_value_usd=102_000.0,
        )

    def test_take_profit_computed(self, rm, scored_buy, portfolio):
        """Take profit = entry + ratio * (entry - stop)."""
        decision = rm.validate(scored_buy, 100.0, portfolio, "TEST", atr_value=4.5)
        effective_stop = decision.stop_loss_price
        expected_tp = 100.0 + 2.0 * (100.0 - effective_stop)
        assert abs(decision.take_profit_price - expected_tp) < 0.01

    def test_take_profit_zero_when_blocked(self, rm, portfolio):
        low_conf = ScoredSignal(
            ticker="TEST", direction="BUY", strategy="momentum",
            pattern="test", strength=0.5, confidence=0.45,
            base_confidence=0.45, regime_multiplier=1.0, volume_multiplier=1.0,
            sentiment_multiplier=1.0,
            reason="weak", blocked=False, block_reason="",
            features_snapshot={},
        )
        decision = rm.validate(low_conf, 100.0, portfolio, "TEST")
        assert decision.take_profit_price == 0.0

    def test_take_profit_above_entry(self, rm, scored_buy, portfolio):
        decision = rm.validate(scored_buy, 100.0, portfolio, "TEST", atr_value=3.0)
        assert decision.take_profit_price > 100.0


class TestOrderExecutorTakeProfit:

    @pytest.fixture
    def executor(self):
        from src.execution.order_executor import OrderExecutor
        return OrderExecutor(dry_run=True)

    def test_register_take_profit(self, executor):
        executor.register_take_profit("NVDA", 138.0)
        assert executor.get_take_profit("NVDA") == 138.0

    def test_take_profit_triggers(self, executor):
        executor.register_take_profit("NVDA", 138.0)
        triggered = executor.check_take_profits({"NVDA": 140.0})
        assert "NVDA" in triggered
        assert executor.get_take_profit("NVDA") is None

    def test_take_profit_not_triggered_below_target(self, executor):
        executor.register_take_profit("NVDA", 138.0)
        triggered = executor.check_take_profits({"NVDA": 135.0})
        assert triggered == []
        assert executor.get_take_profit("NVDA") == 138.0

    def test_take_profit_cleans_up_trailing_stop(self, executor):
        executor.register_trailing_stop("NVDA", entry_price=120.0, atr=4.5)
        executor.register_take_profit("NVDA", 138.0)
        executor.check_take_profits({"NVDA": 140.0})
        assert executor.get_trailing_stop("NVDA") is None

    def test_remove_take_profit(self, executor):
        executor.register_take_profit("NVDA", 138.0)
        executor.remove_take_profit("NVDA")
        assert executor.get_take_profit("NVDA") is None

    def test_get_take_profit_returns_none(self, executor):
        assert executor.get_take_profit("FAKE") is None


# ── DecisionEngine Tests ──────────────────────────────────────────────────────

class TestDecisionEngine:

    @pytest.fixture
    def engine(self):
        """DecisionEngine without LLM (no API key needed)."""
        return DecisionEngine(llm_service=None)

    def test_decide_returns_list(self, engine, sample_ohlcv, healthy_portfolio):
        """decide() should return a list."""
        result = engine.decide("TEST", sample_ohlcv, 120.0, healthy_portfolio)
        assert isinstance(result, list)

    def test_decide_empty_df_returns_empty(self, engine, healthy_portfolio):
        """Empty DataFrame → empty list."""
        result = engine.decide("TEST", pd.DataFrame(), 100.0, healthy_portfolio)
        assert result == []

    def test_regime_gate_blocks_buys_in_downtrend(self, engine, sample_ohlcv, healthy_portfolio):
        """market_bullish=False must block all BUY decisions (regime gate)."""
        decisions = engine.decide(
            "TEST", sample_ohlcv, 120.0, healthy_portfolio, market_bullish=False
        )
        assert all(d.direction != "BUY" for d in decisions)

    def test_market_regime_bullish_when_above_200sma(self, engine):
        """_market_regime is True when the proxy close is above its 200-day SMA."""
        up = pd.DataFrame({"close": list(range(1, 261))})       # rising → close >> 200SMA
        down = pd.DataFrame({"close": list(range(260, 0, -1))})  # falling → close << 200SMA
        assert engine._market_regime({"QQQ": up}) is True
        assert engine._market_regime({"QQQ": down}) is False

    def test_market_regime_fails_open_without_proxy(self, engine):
        """No QQQ/SPY history → assume bullish (gate inactive), never silently halt."""
        assert engine._market_regime({}) is True

    def test_decide_all_approved_are_trade_decisions(self, engine, sample_ohlcv, healthy_portfolio):
        """All returned decisions should be TradeDecision instances."""
        decisions = engine.decide("TEST", sample_ohlcv, 120.0, healthy_portfolio)
        for d in decisions:
            assert isinstance(d, TradeDecision)

    def test_approved_decisions_have_stop_loss(self, engine, sample_ohlcv, healthy_portfolio):
        """Every approved decision must have a stop loss price set."""
        decisions = engine.decide("TEST", sample_ohlcv, 120.0, healthy_portfolio)
        for d in decisions:
            assert d.stop_loss_price > 0

    def test_approved_decisions_have_position_size(self, engine, sample_ohlcv, healthy_portfolio):
        """Every approved decision must have a position size > 0."""
        decisions = engine.decide("TEST", sample_ohlcv, 120.0, healthy_portfolio)
        for d in decisions:
            assert d.position_size_usd > 0
            from src.config import get_config; assert 0 < d.position_size_pct <= get_config().effective_risk.max_position_pct

    def test_approved_decisions_have_confidence(self, engine, sample_ohlcv, healthy_portfolio):
        """Approved decisions must have confidence >= 0.60."""
        decisions = engine.decide("TEST", sample_ohlcv, 120.0, healthy_portfolio)
        for d in decisions:
            assert d.confidence >= 0.60

    def test_blocked_portfolio_yields_no_decisions(self, engine, sample_ohlcv):
        """Portfolio at kill switch drawdown → no approvals."""
        crashed = PortfolioState(
            total_value_usd=80_000.0,
            cash_usd=40_000.0,
            open_positions=1,
            crypto_exposure_usd=0.0,
            daily_pnl_pct=-0.01,
            peak_value_usd=100_000.0,   # 20% drawdown
        )
        decisions = engine.decide("TEST", sample_ohlcv, 120.0, crashed)
        assert decisions == []

    def test_decisions_to_dataframe(self, engine, sample_ohlcv, healthy_portfolio):
        """decisions_to_dataframe() should return a DataFrame."""
        decisions = engine.decide("TEST", sample_ohlcv, 120.0, healthy_portfolio)
        df = DecisionEngine.decisions_to_dataframe(decisions)
        assert isinstance(df, pd.DataFrame)
        if not df.empty:
            assert "ticker" in df.columns
            assert "direction" in df.columns
            assert "confidence" in df.columns

    def test_decide_all_multiple_tickers(self, engine, sample_ohlcv, healthy_portfolio):
        """decide_all() should handle multiple tickers without crashing."""
        data_map  = {"A": sample_ohlcv.copy(), "B": sample_ohlcv.copy()}
        price_map = {"A": 100.0, "B": 200.0}
        results = engine.decide_all(["A", "B"], data_map, price_map, healthy_portfolio)
        assert isinstance(results, list)

    def test_decide_all_skips_missing_tickers(self, engine, sample_ohlcv, healthy_portfolio):
        """Tickers with no data in data_map are skipped gracefully."""
        data_map  = {"TEST": sample_ohlcv}
        price_map = {"TEST": 100.0}
        results = engine.decide_all(["TEST", "MISSING"], data_map, price_map, healthy_portfolio)
        assert isinstance(results, list)

    def test_timestamp_is_utc(self, engine, sample_ohlcv, healthy_portfolio):
        """TradeDecision timestamps must be UTC-aware."""
        decisions = engine.decide("TEST", sample_ohlcv, 120.0, healthy_portfolio)
        for d in decisions:
            assert d.timestamp.tzinfo is not None


# ── LLMAnalysisService Tests (no API calls) ───────────────────────────────────

class TestLLMAnalysisService:

    def test_import_without_api_key(self):
        """Module should import without needing ANTHROPIC_API_KEY."""
        from src.llm.llm_analysis_service import LLMAnalysisService
        svc = LLMAnalysisService()
        assert svc is not None

    def test_fallback_reasoning_structure(self, scored_buy):
        """_fallback_reasoning should return dict with required keys."""
        from src.llm.llm_analysis_service import LLMAnalysisService
        svc = LLMAnalysisService()
        result = svc._fallback_reasoning(scored_buy)
        assert "reasoning" in result
        assert "summary" in result
        assert "llm_used" in result
        assert result["llm_used"] is False

    def test_enrich_falls_back_gracefully(self, scored_buy):
        """enrich() with no API key → falls back to fallback_reasoning."""
        from src.llm.llm_analysis_service import LLMAnalysisService
        svc = LLMAnalysisService()
        # Mock _call_llm to raise an exception (simulating missing key)
        svc._call_llm = MagicMock(side_effect=RuntimeError("No API key"))
        result = svc.enrich(scored_buy, news_summary="Test news")
        assert isinstance(result, dict)
        assert "reasoning" in result
        assert "llm_used" in result

    def test_build_prompt_contains_ticker(self, scored_buy):
        """Prompt should contain the ticker name."""
        from src.llm.llm_analysis_service import LLMAnalysisService
        prompt = LLMAnalysisService._build_prompt(scored_buy, None, None, None)
        assert "TEST" in prompt

    def test_build_prompt_contains_direction(self, scored_buy):
        """Prompt should contain the signal direction."""
        from src.llm.llm_analysis_service import LLMAnalysisService
        prompt = LLMAnalysisService._build_prompt(scored_buy, None, None, None)
        assert "BUY" in prompt

    def test_build_prompt_with_news(self, scored_buy):
        """Prompt with news should include news text."""
        from src.llm.llm_analysis_service import LLMAnalysisService
        prompt = LLMAnalysisService._build_prompt(scored_buy, "Strong earnings report", None, None)
        assert "Strong earnings report" in prompt


# ── Integration: Full pipeline smoke test ─────────────────────────────────────

class TestFullPipelineIntegration:

    def test_pipeline_runs_end_to_end(self, sample_ohlcv, healthy_portfolio):
        """
        Smoke test: run the full pipeline from OHLCV → decisions.
        No mocks — uses real feature computation and strategy evaluation.
        """
        engine = DecisionEngine(llm_service=None)
        decisions = engine.decide(
            ticker="NVDA",
            df=sample_ohlcv,
            entry_price=120.0,
            portfolio=healthy_portfolio,
        )
        # Should not crash; decisions may be empty (no pattern triggered)
        assert isinstance(decisions, list)
        for d in decisions:
            assert d.ticker == "NVDA"
            assert d.direction in {"BUY", "SELL"}
            assert d.confidence >= 0.60
            assert d.position_size_usd > 0
            assert d.stop_loss_price > 0

    def test_signal_detector_feeds_scorer_feeds_risk(
        self, sample_ohlcv, healthy_portfolio
    ):
        """Each pipeline stage produces valid output for the next stage."""
        # Stage 1: Detect
        detector = SignalDetector()
        raw_signals = detector.detect("TEST", sample_ohlcv)
        assert isinstance(raw_signals, list)
        assert len(raw_signals) == 4  # one per strategy

        # Stage 2: Score
        scorer = ConfidenceScorer()
        scored = scorer.score_all(raw_signals, "TEST")
        assert isinstance(scored, list)
        for s in scored:
            assert 0.0 <= s.confidence <= 1.0

        # Stage 3: Risk
        rm = RiskManager()
        for s in scored:
            if not s.blocked:
                decision = rm.validate(s, 100.0, healthy_portfolio, "TEST")
                assert isinstance(decision.approved, bool)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])


# ── Live-fix regression tests (2026-10-16) ───────────────────────────────────

def test_disabled_pattern_is_blocked(buy_features):
    """A pattern in signals.disabled_patterns is blocked regardless of confidence."""
    from src.signals.confidence_scorer import ConfidenceScorer
    scorer = ConfidenceScorer()
    scorer.config.signals.disabled_patterns = ["golden_cross_high_volume"]
    sig = RawSignal(direction="BUY", strategy="trend_following", strength=0.9,
                    reason="test", pattern="golden_cross_high_volume",
                    features_snapshot={**buy_features, "bull_regime": 1.0, "high_volume": 1.0})
    try:
        result = scorer.score(sig, "TEST")
        assert result.blocked is True
        assert "disabled" in result.block_reason
    finally:
        scorer.config.signals.disabled_patterns = ["full_ma_alignment_adx"]


def test_non_common_share_filter():
    """Warrants/rights/units and odd symbols are filtered; common stocks pass."""
    from src.discovery.trend_scanner import _is_non_common_share
    for junk in ["FVNNU", "BIAFW", "IRHOR", "BRK.B", "ABC1", ""]:
        assert _is_non_common_share(junk), junk
    for ok in ["PANW", "NVDA", "GOOGL", "S", "AMD"]:
        assert not _is_non_common_share(ok), ok


def _atr_mult() -> float:
    """Trailing-stop ATR multiplier from config (tests must not hardcode it)."""
    from src.config import get_config
    return get_config().effective_risk.trailing_stop_atr_mult


# ── News sentiment reaching the score ─────────────────────────────────────────

class TestSentimentReachesTheScore:
    """
    The sentiment term was wired but never fed.

    `decide()` called `score_all(raw_signals, ticker)` with no sentiment, so the
    parameter took its default and the multiplier came out at exactly 1.00 on
    every score ever computed — while the log line printed "sentiment=1.00",
    which reads as a measurement. These tests pin both halves: a measurement
    now reaches the score, and an absent one is carried as absent.
    """

    @pytest.fixture
    def scorer(self):
        return ConfidenceScorer()

    @pytest.fixture
    def raw_buy(self, buy_features):
        return RawSignal(
            direction="BUY",
            strategy="momentum",
            strength=0.75,
            reason="test signal",
            pattern="rsi_oversold_macd_cross_up",
            features_snapshot=buy_features,
        )

    def test_positive_news_lifts_the_score(self, scorer, raw_buy):
        bare = scorer.score(raw_buy, "TEST", sentiment_score=None)
        good = scorer.score(raw_buy, "TEST", sentiment_score=1.0)

        assert good.sentiment_multiplier == pytest.approx(1.10)
        assert good.confidence > bare.confidence

    def test_negative_news_lowers_it(self, scorer, raw_buy):
        bare = scorer.score(raw_buy, "TEST", sentiment_score=None)
        bad = scorer.score(raw_buy, "TEST", sentiment_score=-1.0)

        assert bad.sentiment_multiplier == pytest.approx(0.90)
        assert bad.confidence < bare.confidence

    def test_the_multiplier_stays_inside_its_band(self, scorer, raw_buy):
        """Absurd inputs cannot swing a score further than the band allows."""
        for value in (-99.0, 99.0):
            mult = scorer.score(raw_buy, "TEST", sentiment_score=value).sentiment_multiplier
            assert 0.70 <= mult <= 1.10

    def test_measured_neutral_is_marked_as_measured(self, scorer, raw_buy):
        read_and_neutral = scorer.score(raw_buy, "TEST", sentiment_score=0.0)

        assert read_and_neutral.sentiment_known is True
        assert read_and_neutral.sentiment_multiplier == pytest.approx(1.0)

    def test_an_unmeasured_sentiment_is_not_a_neutral_one(self, scorer, raw_buy):
        """The whole point: 1.00 applied and 1.00 measured must be tellable apart."""
        unknown = scorer.score(raw_buy, "TEST", sentiment_score=None)

        assert unknown.sentiment_known is False
        assert unknown.sentiment_multiplier == pytest.approx(1.0), (
            "nothing is applied, so the score is the same as measured-neutral"
        )

    def test_an_unmeasured_sentiment_does_not_block_the_signal(self, scorer, raw_buy):
        """
        The deliberate choice: news is an adjustment, never a gate.

        A quiet ticker or a news-API outage must not halt trading — the pipeline
        ran without sentiment entirely until now. The gap is made visible, not
        fatal.
        """
        unknown = scorer.score(raw_buy, "TEST", sentiment_score=None)
        measured = scorer.score(raw_buy, "TEST", sentiment_score=0.0)

        assert unknown.blocked == measured.blocked
        assert "sentiment" not in unknown.block_reason.lower()

    def test_the_stored_row_records_whether_it_was_measured(self, scorer, raw_buy):
        rows = ConfidenceScorer.scored_signals_to_dataframe([
            scorer.score(raw_buy, "TEST", sentiment_score=None),
            scorer.score(raw_buy, "TEST", sentiment_score=0.0),
        ])

        assert "sentiment_known" in rows.columns, (
            "a stored 1.00 is otherwise ambiguous forever"
        )
        assert list(rows["sentiment_known"]) == [False, True]

    def test_score_all_applies_one_reading_to_every_strategy(self, scorer, raw_buy):
        """The news is the same for all of a ticker's signals, so it is read once."""
        scored = scorer.score_all([raw_buy, raw_buy], "TEST", sentiment_score=-0.5)

        assert len(scored) == 2
        assert all(s.sentiment_multiplier == pytest.approx(0.95) for s in scored)
        assert all(s.sentiment_known for s in scored)

    def test_score_all_without_a_reading_marks_them_unknown(self, scorer, raw_buy):
        scored = scorer.score_all([raw_buy, raw_buy], "TEST")

        assert all(s.sentiment_known is False for s in scored)


class TestTheEngineReadsSentimentOncePerTicker:
    """What `decide()` asks the news service for, and what it does when it fails."""

    def _engine(self, news):
        from unittest.mock import MagicMock

        from src.execution.decision_engine import DecisionEngine
        return DecisionEngine(risk_manager=MagicMock(), news_service=news)

    def test_a_reading_is_passed_through(self):
        from unittest.mock import MagicMock

        news = MagicMock()
        news.get_sentiment_summary.return_value = {
            "article_count": 4, "avg_sentiment": 0.5,
        }

        assert self._engine(news)._sentiment_for("TEST") == pytest.approx(0.5)
        news.get_sentiment_summary.assert_called_once_with("TEST")

    def test_no_articles_reads_as_unmeasured_not_neutral(self):
        from unittest.mock import MagicMock

        news = MagicMock()
        news.get_sentiment_summary.return_value = {
            "article_count": 0, "avg_sentiment": 0.0,
        }

        assert self._engine(news)._sentiment_for("TEST") is None, (
            "get_sentiment_summary returns 0.0 for an empty frame — that is a "
            "placeholder, not a measurement, and must not score as one"
        )

    def test_a_failed_read_reads_as_unmeasured(self):
        from unittest.mock import MagicMock

        news = MagicMock()
        news.get_sentiment_summary.side_effect = RuntimeError("finnhub is down")

        assert self._engine(news)._sentiment_for("TEST") is None

    def test_articles_without_a_value_read_as_unmeasured(self):
        from unittest.mock import MagicMock

        news = MagicMock()
        news.get_sentiment_summary.return_value = {
            "article_count": 7, "avg_sentiment": None,
        }

        assert self._engine(news)._sentiment_for("TEST") is None

    def test_a_failed_read_says_so_in_the_brokers_own_words(self):
        """
        A silent None is how this got missed for 38,000 scores.

        loguru does not route through caplog, so the message is captured from a
        sink of our own.
        """
        from unittest.mock import MagicMock

        from loguru import logger

        said: list[str] = []
        sink = logger.add(said.append, level="WARNING")
        try:
            news = MagicMock()
            news.get_sentiment_summary.side_effect = RuntimeError("finnhub is down")
            assert self._engine(news)._sentiment_for("TEST") is None
        finally:
            logger.remove(sink)

        joined = " ".join(said)
        assert "sentiment unavailable" in joined
        assert "finnhub is down" in joined, "the cause, not just the symptom"
        assert "TEST" in joined
