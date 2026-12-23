"""
execution/decision_engine.py — Final trade decision orchestrator.

Combines:
  1. SignalDetector   → raw signals from all strategies
  2. ConfidenceScorer → statistical confidence per signal
  3. LLMAnalysisService → reasoning text (optional, enrichment only)
  4. RiskManager      → position sizing + rule validation

Produces a list of TradeDecision objects — one per approved signal.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import List, Optional

import pandas as pd
from loguru import logger

from src.config import get_config
from src.signals.signal_detector import SignalDetector
from src.signals.confidence_scorer import ConfidenceScorer, ScoredSignal
from src.risk.risk_manager import RiskManager, PortfolioState, RiskDecision
from src.monitoring.near_miss_log import (
    GATE_CONFIDENCE_FLOOR,
    GATE_PATTERN_DISABLED,
    GATE_REGIME_DOWNTREND,
    GATE_RISK,
)


@dataclass
class TradeDecision:
    """Final output of the decision pipeline for a single signal."""
    timestamp: datetime
    ticker: str
    direction: str              # "BUY" | "SELL"
    strategy: str
    pattern: str
    confidence: float
    position_size_pct: float
    position_size_usd: float
    entry_price: float
    stop_loss_price: float
    stop_loss_pct: float
    trailing_stop_price: float  # ATR-based trailing stop (same as stop_loss if ATR unavailable)
    trailing_stop_atr: float    # ATR value used — 0.0 if ATR unavailable
    take_profit_price: float    # 2:1 reward-to-risk target
    signal_reason: str
    llm_reasoning: str          # From LLMAnalysisService (empty if unavailable)
    llm_summary: str
    approved: bool
    block_reason: str           # Empty if approved
    risk_notes: list[str] = field(default_factory=list)


class DecisionEngine:
    """
    Orchestrates the full signal → decision pipeline for a single ticker.

    Usage:
        engine = DecisionEngine()
        portfolio = PortfolioState(...)
        decisions = engine.decide("NVDA", ohlcv_df, entry_price=485.50, portfolio=portfolio)
        # decisions is a list[TradeDecision] of APPROVED trades only
    """

    def __init__(
        self,
        risk_manager: Optional[RiskManager] = None,
        llm_service=None,
        news_service=None,
        near_miss_log=None,
    ) -> None:
        """
        Args:
            risk_manager: Optional shared RiskManager (allows circuit breaker state to persist)
            llm_service:  Optional LLMAnalysisService (skipped if None — no API key needed in tests)
            news_service: Optional NewsService for the sentiment term of the
                          confidence score. None means it is built on first use;
                          pass one in tests to keep the scorer off the network.
            near_miss_log: Optional NearMissLog. Records what this engine
                          declined and why. It is told AFTER each decision and
                          never consulted, so it cannot change one; pass None to
                          record nothing.
        """
        self.config   = get_config()
        self.detector = SignalDetector()
        self.scorer   = ConfidenceScorer()
        self.risk     = risk_manager or RiskManager()
        self.llm      = llm_service  # None is fine — LLM is enrichment only
        self.news     = news_service
        self.near_miss = near_miss_log

    def _record_near_miss(self, **kwargs) -> None:
        """
        Tell the near-miss log about a pick this engine declined.

        Recording is never allowed to affect trading: no log, or a log that
        raises, leaves the decision exactly as it was.

        Args:
            **kwargs: Passed through to NearMissLog.record.
        """
        if self.near_miss is None:
            return
        try:
            self.near_miss.record(**kwargs)
        except Exception as exc:
            logger.debug(f"[DecisionEngine] Near-miss not recorded: {exc}")

    def _record_blocked_signal_near_misses(
        self,
        ticker: str,
        scored_signals: list[ScoredSignal],
        entry_price: float,
    ) -> None:
        """
        Record the best blocked signal under the reason that actually blocked it.

        Two different things reach this point and they must not share a label:

        * A pattern listed in signals.disabled_patterns is blocked whatever it
          scored. On the first live day 13 of 18 rows were such blocks, scoring
          0.637 to 0.669 — comfortably ABOVE the floor — and every one was filed
          as a confidence-floor miss, because the scorer's log line reported
          them that way. Left alone the page would have shown the confidence
          floor turning down 0.64-0.67 winners it never touched.
        * A genuine near miss on the floor, which is recorded only when it came
          within analysis.near_miss_confidence_margin. A signal that scored far
          below says nothing about the floor being too high.

        Args:
            ticker: Symbol.
            scored_signals: Every signal scored this cycle, all of them blocked.
            entry_price: Price the signals were scored at.
        """
        if self.near_miss is None or not scored_signals:
            return

        disabled = set(getattr(self.config.signals, "disabled_patterns", []) or [])
        best = max(scored_signals, key=lambda s: s.confidence)

        if getattr(best, "pattern", "") in disabled:
            self._record_near_miss(
                ticker=ticker,
                gate=GATE_PATTERN_DISABLED,
                gate_detail=(
                    f"scored {best.confidence:.3f}, but the '{best.pattern}' setup is "
                    f"switched off in config, so the score did not come into it"
                ),
                direction=best.direction,
                strategy=best.strategy,
                pattern=best.pattern,
                confidence=best.confidence,
                price_at_pick=entry_price,
            )
            return

        floor  = float(getattr(self.config.effective_risk, "min_confidence", 0.0) or 0.0)
        margin = float(getattr(getattr(self.config, "analysis", None),
                               "near_miss_confidence_margin", 0.15))
        if best.confidence < floor - margin:
            return

        self._record_near_miss(
            ticker=ticker,
            gate=GATE_CONFIDENCE_FLOOR,
            gate_detail=(
                f"scored {best.confidence:.3f}, just under the {floor:.2f} needed to trade"
            ),
            direction=best.direction,
            strategy=best.strategy,
            pattern=getattr(best, "pattern", ""),
            confidence=best.confidence,
            price_at_pick=entry_price,
        )

    def _sentiment_for(self, ticker: str) -> Optional[float]:
        """
        Measured news sentiment for a ticker, or None when there is none.

        None is returned for three different situations, and each is logged in
        its own words rather than folded into a neutral score:
          - no stored articles for the ticker,
          - the stored sentiment column is unusable,
          - the read itself failed.

        Returns:
            Average sentiment in -1.0..1.0, or None when it cannot be measured.
        """
        try:
            if self.news is None:
                from src.ingestion.news_service import NewsService
                self.news = NewsService()
            summary = self.news.get_sentiment_summary(ticker)
        except Exception as exc:
            logger.warning(
                f"[DecisionEngine] {ticker}: news sentiment unavailable "
                f"({type(exc).__name__}: {exc}) — scoring without it"
            )
            return None

        if not summary or not summary.get("article_count"):
            # Not an error, and not neutral either: there is nothing to read.
            logger.debug(
                f"[DecisionEngine] {ticker}: no recent articles — "
                f"scoring without a sentiment adjustment"
            )
            return None

        value = summary.get("avg_sentiment")
        if value is None:
            logger.warning(
                f"[DecisionEngine] {ticker}: {summary['article_count']} articles "
                f"but no sentiment value — scoring without it"
            )
            return None
        return float(value)

    def decide(
        self,
        ticker: str,
        df: pd.DataFrame,
        entry_price: float,
        portfolio: PortfolioState,
        news_summary: Optional[str] = None,
        market_bullish: bool = True,
    ) -> List[TradeDecision]:
        """
        Run full pipeline for a single ticker and return approved decisions.

        Args:
            ticker:         Ticker symbol (e.g. "NVDA")
            df:             OHLCV DataFrame (features computed internally if missing)
            entry_price:    Current market price for position sizing + stop loss
            portfolio:      Current portfolio state for risk checks
            news_summary:   Optional news text for LLM enrichment
            market_bullish: Broad-market regime. When False (index below its
                            200-day MA), new BUY signals are hard-blocked — the
                            system does not open longs into a market downtrend.
                            SELL/exit signals are unaffected.

        Returns:
            List of approved TradeDecision objects (may be empty).
        """
        logger.info(f"[DecisionEngine] Processing {ticker} @ ${entry_price:.2f}")

        # ── Step 1: Detect signals ────────────────────────────────────
        raw_signals = self.detector.detect_actionable(ticker, df)
        if not raw_signals:
            logger.debug(f"[DecisionEngine] No actionable signals for {ticker}")
            return []

        # ── Step 2: Score confidence ──────────────────────────────────
        # Sentiment is read once per ticker, not once per strategy: the news is
        # the same for all of them, and one read keeps the free tier intact.
        sentiment = self._sentiment_for(ticker)
        scored_signals = self.scorer.score_all(
            raw_signals, ticker, sentiment_score=sentiment
        )
        passed = [s for s in scored_signals if not s.blocked]
        if not passed:
            logger.info(f"[DecisionEngine] All signals blocked (low confidence) for {ticker}")
            self._record_blocked_signal_near_misses(ticker, scored_signals, entry_price)
            return []

        # ── Step 2a: Hard regime gate ─────────────────────────────────
        # In a broad-market downtrend (index < 200-day MA) do not open new longs.
        # Trend-following longs bought into a downtrend are the lowest-expectancy
        # trades; SELL/exit signals are left untouched so positions can still close.
        if not market_bullish:
            longs = [s for s in passed if s.direction == "BUY"]
            if longs:
                logger.info(
                    f"[DecisionEngine] {ticker}: market in downtrend — "
                    f"blocking {len(longs)} BUY signal(s) (regime gate)"
                )
                best = max(longs, key=lambda s: s.confidence)
                self._record_near_miss(
                    ticker=ticker,
                    gate=GATE_REGIME_DOWNTREND,
                    gate_detail="the market was below its 200-day average, so no new buys",
                    direction="BUY",
                    strategy=best.strategy,
                    pattern=getattr(best, "pattern", ""),
                    confidence=best.confidence,
                    price_at_pick=entry_price,
                )
            passed = [s for s in passed if s.direction != "BUY"]
            if not passed:
                return []

        # ── Step 2b: Deduplicate — one signal per direction, then resolve BUY/SELL conflicts ──
        # Multiple strategies can fire BUY (or SELL) on the same ticker in one cycle;
        # executing all would give 3× the intended position size.
        best_by_direction: dict[str, ScoredSignal] = {}
        for s in passed:
            existing = best_by_direction.get(s.direction)
            if existing is None or s.confidence > existing.confidence:
                best_by_direction[s.direction] = s
        if len(best_by_direction) < len(passed):
            logger.info(
                f"[DecisionEngine] {ticker}: deduplicated {len(passed) - len(best_by_direction)} "
                f"lower-confidence signal(s) — keeping best per direction"
            )

        # Conflict resolution: if strategies disagree on direction, keep only the
        # highest-confidence signal. Executing both would sell then immediately re-buy
        # (or vice versa), churning the position and eating spread on every cycle.
        if len(best_by_direction) > 1:
            winner = max(best_by_direction.values(), key=lambda s: s.confidence)
            loser  = [s for s in best_by_direction.values() if s is not winner][0]
            logger.info(
                f"[DecisionEngine] {ticker}: BUY/SELL conflict — "
                f"{winner.direction} wins (conf={winner.confidence:.3f}, {winner.strategy}) "
                f"over {loser.direction} (conf={loser.confidence:.3f}, {loser.strategy})"
            )
            passed = [winner]
        else:
            passed = list(best_by_direction.values())

        # ── Step 3: Risk validation ───────────────────────────────────
        decisions: List[TradeDecision] = []
        for signal in passed:
            decision = self._process_signal(
                signal, ticker, entry_price, portfolio, news_summary
            )
            if decision.approved:
                decisions.append(decision)
            else:
                # A risk rule turned it down after it had already cleared
                # confidence and the regime gate — the closest a pick gets to
                # being traded without being traded.
                self._record_near_miss(
                    ticker=ticker,
                    gate=GATE_RISK,
                    gate_detail=decision.block_reason,
                    direction=decision.direction,
                    strategy=decision.strategy,
                    pattern=decision.pattern,
                    confidence=decision.confidence,
                    price_at_pick=decision.entry_price or entry_price,
                    would_stop_at=decision.stop_loss_price or None,
                    would_target_at=decision.take_profit_price or None,
                )

        logger.info(
            f"[DecisionEngine] {ticker}: {len(decisions)} approved decision(s) "
            f"from {len(raw_signals)} raw signal(s)"
        )
        return decisions

    def decide_all(
        self,
        tickers: List[str],
        data_map: dict,             # {ticker: pd.DataFrame}
        price_map: dict,            # {ticker: float}
        portfolio: PortfolioState,
        news_map: Optional[dict] = None,   # {ticker: str}
        market_bullish: Optional[bool] = None,
    ) -> List[TradeDecision]:
        """
        Run the pipeline for all tickers in the asset universe.

        Args:
            tickers:   List of ticker symbols
            data_map:  Dict mapping ticker → OHLCV DataFrame
            price_map: Dict mapping ticker → current price
            portfolio: Shared portfolio state
            news_map:  Optional dict mapping ticker → news summary
            market_bullish: Broad-market regime. If None, it is derived from a
                            market proxy (QQQ, else SPY) in data_map: bullish when
                            its close is above its 200-day SMA. When False, new
                            longs are hard-blocked for every ticker this cycle.

        Returns:
            Combined list of approved TradeDecision objects.
        """
        if market_bullish is None:
            market_bullish = self._market_regime(data_map)
        logger.info(f"[DecisionEngine] Market regime: {'BULLISH' if market_bullish else 'DOWNTREND — new longs blocked'}")

        all_decisions: List[TradeDecision] = []
        # Track BUYs approved so far this batch so the position-limit check
        # sees an up-to-date count for each subsequent ticker. Without this,
        # every ticker in the loop sees the same stale open_positions count
        # and the system can approve far more than max_open_positions BUYs in
        # a single cycle.
        batch_buys = 0
        # Track tickers approved for BUY this cycle so the duplicate-buy guard
        # in risk_manager blocks a second strategy's BUY on the same ticker
        # within the same pipeline run (Alpaca positions haven't updated yet).
        batch_bought_tickers: set[str] = set()

        for ticker in tickers:
            df = data_map.get(ticker, pd.DataFrame())
            price = price_map.get(ticker, 0.0)
            news = (news_map or {}).get(ticker)

            if df.empty or price <= 0:
                logger.warning(f"[DecisionEngine] Skipping {ticker}: no data or invalid price")
                continue

            try:
                effective_held = list(portfolio.held_tickers or []) + list(batch_bought_tickers)
                effective_portfolio = dataclasses.replace(
                    portfolio,
                    open_positions=portfolio.open_positions + batch_buys,
                    held_tickers=effective_held,
                )
                decisions = self.decide(
                    ticker, df, price, effective_portfolio, news,
                    market_bullish=market_bullish,
                )
                approved_buys = [d for d in decisions if d.approved and d.direction == "BUY"]
                batch_buys += len(approved_buys)
                batch_bought_tickers.update(d.ticker for d in approved_buys)
                all_decisions.extend(decisions)
            except Exception as exc:
                logger.error(f"[DecisionEngine] Failed for {ticker}: {exc}")

        return all_decisions

    # ── Internal helpers ──────────────────────────────────────────────

    # Market-regime proxies, in preference order. First one present in data_map
    # with >=200 bars decides the broad-market regime.
    _MARKET_PROXIES = ("QQQ", "SPY")

    def _market_regime(self, data_map: dict) -> bool:
        """
        Return True if the broad market is in an uptrend (proxy close > 200-day SMA).

        Fails OPEN (returns True) when no proxy with enough history is available,
        so a data gap never silently halts all trading — it just logs a warning.
        """
        for proxy in self._MARKET_PROXIES:
            df = data_map.get(proxy)
            if df is None or df.empty or "close" not in df.columns or len(df) < 200:
                continue
            close = float(df["close"].iloc[-1])
            sma200 = float(df["close"].tail(200).mean())
            bullish = close > sma200
            logger.debug(
                f"[DecisionEngine] Regime proxy {proxy}: close={close:.2f} "
                f"vs 200SMA={sma200:.2f} -> {'bull' if bullish else 'down'}"
            )
            return bullish
        logger.warning(
            "[DecisionEngine] No market proxy (QQQ/SPY) with 200+ bars in data_map "
            "— assuming bullish (regime gate inactive this cycle)"
        )
        return True

    def _process_signal(
        self,
        signal: ScoredSignal,
        ticker: str,
        entry_price: float,
        portfolio: PortfolioState,
        news_summary: Optional[str],
    ) -> TradeDecision:
        """Run risk check + LLM enrichment for a single scored signal."""

        # Risk validation — pass ATR so trailing stops are volatility-scaled.
        # Without this the risk manager defaults atr_value=0.0, which collapses
        # the trailing stop onto the current price (see update_trailing_stops).
        atr_value = float(signal.features_snapshot.get("atr_14") or 0.0)
        risk_decision: RiskDecision = self.risk.validate(
            signal, entry_price, portfolio, ticker, atr_value=atr_value
        )

        # LLM enrichment (only if approved and LLM is available)
        llm_reasoning = ""
        llm_summary = signal.reason
        if risk_decision.approved and self.llm is not None:
            try:
                enrichment = self.llm.enrich(signal, news_summary)
                llm_reasoning = enrichment.get("reasoning", "")
                llm_summary   = enrichment.get("summary", signal.reason)
            except Exception as exc:
                logger.warning(f"[DecisionEngine] LLM enrichment skipped for {ticker}: {exc}")

        return TradeDecision(
            timestamp=datetime.now(timezone.utc),
            ticker=ticker,
            direction=signal.direction,
            strategy=signal.strategy,
            pattern=signal.pattern,
            confidence=signal.confidence,
            position_size_pct=risk_decision.position_size_pct,
            position_size_usd=risk_decision.position_size_usd,
            entry_price=entry_price,
            stop_loss_price=risk_decision.stop_loss_price,
            stop_loss_pct=risk_decision.stop_loss_pct,
            trailing_stop_price=risk_decision.trailing_stop_price,
            trailing_stop_atr=risk_decision.trailing_stop_atr,
            take_profit_price=risk_decision.take_profit_price,
            signal_reason=signal.reason,
            llm_reasoning=llm_reasoning,
            llm_summary=llm_summary,
            approved=risk_decision.approved,
            block_reason=risk_decision.block_reason,
            risk_notes=risk_decision.risk_notes,
        )

    @staticmethod
    def decisions_to_dataframe(decisions: List[TradeDecision]) -> pd.DataFrame:
        """
        Convert approved decisions to a DataFrame for Parquet storage.

        Args:
            decisions: List of TradeDecision

        Returns:
            DataFrame with one row per decision.
        """
        if not decisions:
            return pd.DataFrame()

        rows = []
        for d in decisions:
            rows.append({
                "timestamp":         d.timestamp,
                "ticker":            d.ticker,
                "direction":         d.direction,
                "strategy":          d.strategy,
                "pattern":           d.pattern,
                "confidence":        d.confidence,
                "position_size_pct": d.position_size_pct,
                "position_size_usd": d.position_size_usd,
                "entry_price":       d.entry_price,
                "stop_loss_price":   d.stop_loss_price,
                "stop_loss_pct":     d.stop_loss_pct,
                "signal_reason":     d.signal_reason,
                "llm_summary":       d.llm_summary,
                "approved":          d.approved,
                "block_reason":      d.block_reason,
            })
        return pd.DataFrame(rows)
