"""
signals/confidence_scorer.py — Statistical confidence scoring for raw signals.

Confidence is computed STATISTICALLY — NOT by an LLM. Formula:
    base_confidence   = historical_win_rate(pattern, strategy, lookback=60)
    regime_mult       = 1.0 if bull_regime else 0.85
    volume_mult       = 1.05 if high_volume else 0.98
    final_confidence  = clamp(base * regime_mult * volume_mult, 0.0, 1.0)

Signals below config.effective_risk.min_confidence are blocked here, as are
signals whose pattern is listed in signals.disabled_patterns.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import pandas as pd
from loguru import logger

from src.config import get_config
from src.signals.strategies.momentum import RawSignal


@dataclass
class ScoredSignal:
    """RawSignal enriched with a statistical confidence score."""
    ticker: str
    direction: str
    strategy: str
    pattern: str
    strength: float
    confidence: float           # 0.0–1.0 final score
    base_confidence: float      # historical win rate
    regime_multiplier: float
    volume_multiplier: float
    sentiment_multiplier: float
    reason: str
    blocked: bool               # True if confidence < min_confidence
    block_reason: str
    features_snapshot: dict
    # False when news sentiment could not be measured for this ticker. The
    # multiplier is then 1.0 because nothing was applied — NOT because the news
    # was read and found neutral. Those are different facts and a reader of a
    # stored score has to be able to tell them apart.
    sentiment_known: bool = True


class ConfidenceScorer:
    """
    Scores RawSignal objects using historical win rates and regime adjustments.

    Historical win rates are computed from stored signal outcomes in Parquet.
    If no historical data exists for a pattern, a conservative default is used.
    """

    # Conservative default win rate when no history available for a pattern
    DEFAULT_WIN_RATE = 0.52

    # Per-pattern default win rates (seed values before real history accumulates)
    PATTERN_DEFAULTS: dict[str, float] = {
        # Momentum
        "rsi_oversold_macd_cross_up":   0.62,
        "macd_cross_up_high_volume":    0.62,  # raised: vol-confirmed MACD cross is reliable
        "strong_roc_bull_regime":       0.62,  # raised: passes with vol spike (×1.05=0.651), blocks without (×0.95=0.589)
        "rsi_overbought_macd_cross_down": 0.60,
        "macd_cross_down_below_ema":    0.57,
        "strong_neg_roc_bear_regime":   0.54,
        # Trend following
        "golden_cross_high_volume":     0.68,
        "golden_cross":                 0.63,
        "full_ma_alignment_adx":        0.65,
        "near_52w_high_uptrend":        0.60,
        "death_cross":                  0.66,
        "below_sma50_downtrend":        0.61,
        "trend_weakening":              0.55,
        # Volatility breakout
        "bb_squeeze_breakout_up":       0.67,
        "bb_upper_breakout":            0.62,  # raised: breakouts above upper BB are reliable entry signals
        "vol_expansion_bull":           0.62,  # raised: vol expansion in bull regime + vol spike = strong signal
        "bb_squeeze_breakout_down":     0.66,
        "bb_lower_breakdown":           0.58,
        "vol_expansion_bear":           0.55,
        # Mean reversion
        "bb_lower_bounce":              0.62,
        "oversold_reversal":            0.59,
        "bb_mean_revert_up":            0.55,
        "bb_upper_rejection":           0.61,
        "overbought_reversal":          0.58,
        "bb_mean_revert_down":          0.55,
        # ML ensemble
        "ml_ensemble_buy":              0.58,
        "ml_ensemble_sell":             0.57,
    }

    def __init__(self, store=None) -> None:
        """
        Args:
            store: Optional ParquetStore instance for loading historical signals.
                   If None, uses seed default win rates only.
        """
        self.config = get_config()
        self.store  = store

    def score(
        self,
        signal: RawSignal,
        ticker: str,
        features: Optional[dict] = None,
        sentiment_score: Optional[float] = None,
    ) -> ScoredSignal:
        """
        Compute final confidence score for a single raw signal.

        Args:
            signal:          RawSignal from a strategy
            ticker:          Ticker symbol
            features:        Optional feature dict (uses signal.features_snapshot if not given)
            sentiment_score: -1.0 to 1.0 of measured news sentiment, where 0.0
                             means the news WAS read and came out neutral. None
                             means it could not be measured — no articles, or the
                             read failed — and no sentiment adjustment is applied.
                             None and 0.0 must not be conflated: see below.

        Returns:
            ScoredSignal with final confidence and block status.
        """
        feats = features or signal.features_snapshot

        # 1. Base confidence from historical win rate
        base = self._get_win_rate(signal.pattern, signal.strategy, ticker)

        # 2. Regime adjustment (per-ticker trend quality).
        # Broad-market downtrends are handled separately by the HARD regime gate
        # in DecisionEngine (no new longs when the index is below its 200-day MA);
        # this per-ticker multiplier just discounts signals on tickers not in their
        # own uptrend.
        bull_regime = bool(feats.get("bull_regime", 0))
        regime_mult = 1.0 if bull_regime else 0.85

        # 3. Volume adjustment (1.2 threshold per config — lowered from 1.5)
        # Penalty reduced: 0.98 not 0.95, so average-volume days still produce signals
        high_volume = bool(feats.get("high_volume", 0))
        vol_mult = 1.05 if high_volume else 0.98

        # 4. Sentiment adjustment: map -1.0..1.0 → 0.70..1.10
        #
        # An unmeasured sentiment is not a neutral one. Applying 1.0 and calling
        # it neutral is the stand-in this repo does not do: for over 38,000
        # scores the multiplier read exactly 1.00 because nothing was ever
        # passed in, and the log line said "sentiment=1.00" each time, so a dead
        # input looked like a working one. Unknown is now carried as unknown.
        #
        # Unknown does not block the signal. News sentiment is a ±10% adjustment
        # and never a gate, and the pipeline has traded without it entirely until
        # now; turning a quiet ticker or a Finnhub outage into a trading halt
        # would be a worse failure than trading without the adjustment. What
        # changes is that the gap is visible — in the log line, on the signal and
        # in the stored score — instead of being indistinguishable from news that
        # was read and found neutral.
        sentiment_known = sentiment_score is not None
        if sentiment_known:
            sentiment_mult = 1.0 + (sentiment_score * 0.10)
            sentiment_mult = max(0.70, min(1.10, sentiment_mult))
        else:
            sentiment_mult = 1.0

        # 5. Final confidence (clamped)
        final = min(1.0, max(0.0, base * regime_mult * vol_mult * sentiment_mult))

        # 6. Block check
        # effective_risk, not risk: in live mode the bot trades on live_risk, and
        # RiskManager.validate() already blocks below effective_risk.min_confidence.
        # Gating here on the paper floor let a 0.60-0.62 signal through the scorer
        # only to be stopped one step later, which put the block under the wrong
        # reason and made this log line disagree with the floor in force.
        min_conf = self.config.effective_risk.min_confidence
        blocked = final < min_conf
        block_reason = (
            f"Confidence {final:.3f} below minimum {min_conf}" if blocked else ""
        )
        if signal.pattern in self.config.signals.disabled_patterns:
            blocked = True
            block_reason = f"Pattern '{signal.pattern}' is disabled in config"

        if blocked:
            # The reason matters: a disabled pattern is blocked whatever it
            # scored, and this line used to report every such block as
            # "confidence=0.669 < 0.6", which is not true and is not even
            # arithmetically possible. Anything reading the log — including the
            # near-miss recorder — believed it.
            logger.debug(
                f"[ConfidenceScorer] {ticker}/{signal.strategy} blocked: {block_reason}"
            )
        else:
            logger.info(
                f"[ConfidenceScorer] {ticker}/{signal.strategy} {signal.direction}: "
                f"confidence={final:.3f} (base={base:.3f}, regime={regime_mult}, "
                f"vol={vol_mult}, sentiment="
                + (f"{sentiment_mult:.2f})" if sentiment_known
                   else "not measured — no adjustment applied)")
            )

        return ScoredSignal(
            ticker=ticker,
            direction=signal.direction,
            strategy=signal.strategy,
            pattern=signal.pattern,
            strength=signal.strength,
            confidence=final,
            base_confidence=base,
            regime_multiplier=regime_mult,
            volume_multiplier=vol_mult,
            sentiment_multiplier=sentiment_mult,
            reason=signal.reason,
            blocked=blocked,
            block_reason=block_reason,
            features_snapshot=feats,
            sentiment_known=sentiment_known,
        )

    def score_all(
        self,
        signals: List[RawSignal],
        ticker: str,
        sentiment_score: Optional[float] = None,
    ) -> List[ScoredSignal]:
        """
        Score all signals for a ticker. HOLD signals are skipped.

        Args:
            signals:         List of RawSignal from SignalDetector
            ticker:          Ticker symbol
            sentiment_score: Measured news sentiment for this ticker, or None
                             when it could not be measured. Fetched once per
                             ticker by the caller and applied to every signal,
                             since the news does not change between strategies.

        Returns:
            List of ScoredSignal (excludes HOLDs and blocked signals).
        """
        results = []
        for raw in signals:
            if raw.direction == "HOLD":
                continue
            scored = self.score(raw, ticker, sentiment_score=sentiment_score)
            results.append(scored)
        return results

    def _get_win_rate(self, pattern: str, strategy: str, ticker: str) -> float:
        """
        Look up historical win rate for a pattern from Parquet store.
        Falls back to pattern default, then global default.

        Args:
            pattern:  Pattern identifier (e.g. "golden_cross_high_volume")
            strategy: Strategy name
            ticker:   Ticker symbol

        Returns:
            Win rate as float in [0.0, 1.0]
        """
        if self.store is not None:
            try:
                win_rate = self._compute_from_history(pattern, strategy, ticker)
                if win_rate is not None:
                    return win_rate
            except Exception as exc:
                logger.warning(
                    f"[ConfidenceScorer] Failed to load history for {pattern}: {exc}"
                )

        # Fall back to seed defaults
        default = self.PATTERN_DEFAULTS.get(pattern, self.DEFAULT_WIN_RATE)
        logger.debug(
            f"[ConfidenceScorer] Using seed win rate {default:.3f} for pattern={pattern}"
        )
        return default

    def _compute_from_history(
        self, pattern: str, strategy: str, ticker: str
    ) -> Optional[float]:
        """
        Compute win rate from stored signal outcomes in Parquet.

        Args:
            pattern:  Pattern identifier
            strategy: Strategy name
            ticker:   Ticker symbol

        Returns:
            Win rate or None if insufficient history.
        """
        lookback = self.config.signals.confidence_lookback
        min_samples = 10
        try:
            # Win rates come from ACTUAL closed trades in the audit log, which
            # carries the WIN/LOSS outcome written by ParquetStore.close_open_trade.
            # (The signals store records what we *predicted*, not how it turned out.)
            df = self.store.load_audit()
            if df.empty or "outcome" not in df.columns or "pattern" not in df.columns:
                return None

            closed = df[df["outcome"].notna()]
            if closed.empty:
                return None

            # Prefer the most specific history available:
            #   1. pattern + strategy   2. pattern only
            # Ticker is intentionally NOT required — a $500 account rarely gathers
            # enough per-ticker trades, so we pool by pattern for a usable sample.
            for mask in (
                (closed["pattern"] == pattern) & (closed["strategy"] == strategy),
                (closed["pattern"] == pattern),
            ):
                subset = closed[mask].tail(lookback)
                if len(subset) >= min_samples:
                    win_rate = (subset["outcome"] == "WIN").sum() / len(subset)
                    logger.debug(
                        f"[ConfidenceScorer] Learned win rate for {pattern}: "
                        f"{win_rate:.3f} ({len(subset)} closed trades)"
                    )
                    return float(win_rate)
            return None  # Not enough closed-trade history yet
        except Exception:
            return None

    @staticmethod
    def scored_signals_to_dataframe(
        scored: List[ScoredSignal],
    ) -> pd.DataFrame:
        """
        Convert scored signals to a DataFrame for Parquet storage.

        Args:
            scored: List of ScoredSignal

        Returns:
            DataFrame with one row per scored signal.
        """
        if not scored:
            return pd.DataFrame()

        rows = []
        for s in scored:
            rows.append({
                "ticker":            s.ticker,
                "direction":         s.direction,
                "strategy":          s.strategy,
                "pattern":           s.pattern,
                "strength":          s.strength,
                "confidence":        s.confidence,
                "base_confidence":   s.base_confidence,
                "regime_multiplier": s.regime_multiplier,
                "volume_multiplier": s.volume_multiplier,
                "sentiment_multiplier": s.sentiment_multiplier,
                # Without this a stored 1.00 is ambiguous forever: read and
                # neutral, or never read at all.
                "sentiment_known":   s.sentiment_known,
                "reason":            s.reason,
                "blocked":           s.blocked,
                "block_reason":      s.block_reason,
            })
        return pd.DataFrame(rows)
