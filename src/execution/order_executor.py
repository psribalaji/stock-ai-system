"""
execution/order_executor.py — Translates TradeDecision objects into Alpaca orders.

Safety rules (hard-coded, never bypassed):
  - Will not place live orders unless config.trading.mode == "live"
  - Will not place any order when RiskManager kill switch is active
  - Every order attempt is written to the audit log (success or failure)
  - Quantity is always derived from position_size_usd / entry_price (rounded down)
  - Stop loss is always attached on BUY orders

Usage:
    executor = OrderExecutor()
    results  = executor.execute_all(decisions)  # List[TradeDecision] → List[OrderResult]
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import List, Optional

import pandas as pd
from loguru import logger

from src.config import get_config
from src.execution.decision_engine import TradeDecision
from src.ingestion.storage import ParquetStore


# ── Result model ──────────────────────────────────────────────────────────────

@dataclass
class OrderResult:
    """Outcome of a single order submission attempt."""
    trade_id: str
    timestamp_submitted: datetime
    ticker: str
    direction: str
    strategy: str
    pattern: str
    qty: float
    entry_price: float
    stop_loss_price: float
    position_size_usd: float
    confidence: float
    order_id: str           # Alpaca order ID (empty on failure)
    status: str             # "submitted" | "skipped" | "failed"
    mode: str               # "paper" | "live"
    error: str              # Empty on success
    approved: bool          # Always True (only approved decisions reach executor)
    block_reason: str       # Propagated from TradeDecision
    fill_price: float = 0.0  # Actual fill price (polled after submission)


# ── Executor ──────────────────────────────────────────────────────────────────

class OrderExecutor:
    """
    Submits approved TradeDecisions as Alpaca market orders and logs to audit.

    Args:
        alpaca_client: Pre-built AlpacaClient (created lazily if None — avoids
                       requiring API keys during unit tests)
        store:         ParquetStore for audit logging
        dry_run:       If True, log orders but never submit (safe for testing)
    """

    # How long to wait before retrying a failed order (prevents hammering Alpaca)
    FAILED_ORDER_COOLDOWN_MIN = 60

    def __init__(
        self,
        alpaca_client=None,
        store: Optional[ParquetStore] = None,
        dry_run: bool = False,
        near_miss_log=None,
    ) -> None:
        self.config   = get_config()
        self._alpaca  = alpaca_client   # lazy init via _get_client()
        self.store    = store or ParquetStore(self.config.data.storage_path)
        self.dry_run  = dry_run
        self.near_miss = near_miss_log  # told about skips; never consulted
        self._kill_switch_active = False
        self._trailing_stops: dict[str, dict] = self._load_trailing_stops()
        self._take_profits: dict[str, float] = self._load_take_profits()
        self._cooldown_exits: dict[str, datetime] = self._load_cooldowns()
        # Tracks last failure time per (ticker, direction) to prevent retry storms
        self._failed_order_times: dict[tuple, datetime] = {}

        mode = "DRY-RUN" if dry_run else self.config.trading.mode.upper()
        logger.info(f"[OrderExecutor] Initialised — mode: {mode}")

    def _record_near_miss(self, decision: TradeDecision, reason: str) -> None:
        """
        Tell the near-miss log about an order this executor skipped.

        Recording never affects execution: no log, or a log that raises, leaves
        the skip exactly as it was.

        Args:
            decision: The decision that was skipped.
            reason: The executor's own sentence for why.
        """
        if self.near_miss is None:
            return
        try:
            from src.monitoring.near_miss_log import gate_for_reason
            self.near_miss.record(
                ticker=decision.ticker,
                gate=gate_for_reason(reason),
                gate_detail=reason,
                direction=decision.direction,
                strategy=decision.strategy,
                pattern=decision.pattern,
                confidence=decision.confidence,
                price_at_pick=decision.entry_price or None,
                would_stop_at=decision.stop_loss_price or None,
                would_target_at=decision.take_profit_price or None,
            )
        except Exception as exc:
            logger.debug(f"[OrderExecutor] Near-miss not recorded: {exc}")

    # ── Public API ────────────────────────────────────────────────────────────

    def execute_all(self, decisions: List[TradeDecision]) -> List[OrderResult]:
        """
        Execute all approved decisions and return results.

        Args:
            decisions: List of TradeDecision (only approved ones should be passed)

        Returns:
            List of OrderResult, one per decision.
        """
        # Deduplicate: one order per ticker+direction per batch (keep highest confidence)
        seen: dict[tuple, TradeDecision] = {}
        for d in decisions:
            key = (d.ticker, d.direction)
            if key not in seen or d.confidence > seen[key].confidence:
                seen[key] = d
        decisions = list(seen.values())

        # Conflict resolution: if the same ticker has both a BUY and SELL decision,
        # keep only the highest-confidence direction. Executing both causes the executor
        # to buy then immediately sell (or vice versa), churning the position and eating
        # spread on every 30-min cycle. This is a safety net — DecisionEngine.decide()
        # should already resolve conflicts, but this catches any path that bypasses it.
        ticker_decisions: dict[str, list] = {}
        for d in decisions:
            ticker_decisions.setdefault(d.ticker, []).append(d)
        resolved: list = []
        for ticker, decs in ticker_decisions.items():
            if len(decs) > 1:
                winner = max(decs, key=lambda x: x.confidence)
                dropped = [d.direction for d in decs if d is not winner]
                logger.info(
                    f"[OrderExecutor] {ticker}: BUY/SELL conflict — "
                    f"keeping {winner.direction} (conf={winner.confidence:.3f}), "
                    f"dropping {dropped}"
                )
                resolved.append(winner)
            else:
                resolved.extend(decs)
        decisions = resolved

        results = []
        submitted_this_batch = set()
        # Sort by confidence descending so the best signal per ticker wins
        sorted_decisions = sorted(decisions, key=lambda d: d.confidence, reverse=True)
        for decision in sorted_decisions:
            # Dedup: only one BUY per ticker per batch (pick highest confidence)
            if decision.direction == "BUY" and decision.ticker in submitted_this_batch:
                logger.info(
                    f"[OrderExecutor] SKIPPED duplicate BUY for {decision.ticker} "
                    f"(already submitted this cycle)"
                )
                continue
            result = self.execute(decision)
            results.append(result)
            if result.status == "submitted" and decision.direction == "BUY":
                submitted_this_batch.add(decision.ticker)

        # Persist all results to audit log
        if results:
            self._save_audit(results)

        submitted = sum(1 for r in results if r.status == "submitted")
        skipped   = sum(1 for r in results if r.status == "skipped")
        failed    = sum(1 for r in results if r.status == "failed")
        logger.info(
            f"[OrderExecutor] Batch complete: "
            f"{submitted} submitted, {skipped} skipped, {failed} failed"
        )
        return results

    def execute(self, decision: TradeDecision) -> OrderResult:
        """
        Execute a single TradeDecision.

        Args:
            decision: An approved TradeDecision from DecisionEngine

        Returns:
            OrderResult with submission details.
        """
        trade_id = str(uuid.uuid4())

        # ── Safety checks ─────────────────────────────────────────────────
        skip_reason = self._check_safety(decision)
        if not skip_reason:
            skip_reason = self._check_position(decision)
        if skip_reason:
            logger.warning(
                f"[OrderExecutor] SKIPPED {decision.ticker} "
                f"{decision.direction}: {skip_reason}"
            )
            # Record it, then carry on exactly as before. This is the last gate
            # a pick meets: it had cleared confidence, the regime and every risk
            # rule, so a gate that is too tight shows up here first.
            self._record_near_miss(decision, skip_reason)
            return self._make_result(decision, trade_id,
                                     status="skipped", error=skip_reason)

        # ── Compute quantity ──────────────────────────────────────────────
        qty = self._compute_qty(decision)
        if qty <= 0:
            msg = (f"Computed qty={qty:.4f} — position too small to trade "
                   f"(size_usd=${decision.position_size_usd:.2f}, "
                   f"price=${decision.entry_price:.2f})")
            logger.warning(f"[OrderExecutor] SKIPPED {decision.ticker}: {msg}")
            return self._make_result(decision, trade_id, qty=qty,
                                     status="skipped", error=msg)

        # ── Dry run ───────────────────────────────────────────────────────
        if self.dry_run:
            logger.info(
                f"[OrderExecutor] DRY-RUN: would {decision.direction} "
                f"{qty:.4f} {decision.ticker} @ ~${decision.entry_price:.2f} "
                f"(stop ${decision.stop_loss_price:.2f})"
            )
            return self._make_result(decision, trade_id, qty=qty,
                                     status="submitted", order_id="DRY-RUN")

        # ── Submit order ──────────────────────────────────────────────────
        try:
            client  = self._get_client()
            stop    = decision.stop_loss_price if decision.direction == "BUY" else None
            order   = client.submit_market_order(
                ticker=decision.ticker,
                qty=qty,
                side=decision.direction.lower(),
                stop_loss_price=stop,
            )
            order_id = order.get("order_id", "")
            logger.info(
                f"[OrderExecutor] ORDER SUBMITTED: {decision.direction} "
                f"{qty:.4f} {decision.ticker} | order_id={order_id}"
            )
            if decision.direction == "SELL":
                self._cooldown_exits[decision.ticker] = datetime.now(timezone.utc)
                self._save_cooldowns()

            # Poll for actual fill price (market orders typically fill within 1s)
            fill_price = self._poll_fill_price(order_id)

            # Arm protection for every submitted BUY, here rather than in the caller.
            # Alpaca rejects fractional GTC stop orders, so the in-memory trailing stop
            # checked by job_position_check is the only stop these positions get. Doing
            # this in the executor means any entry path is protected, not just whichever
            # script remembered to register it.
            if decision.direction == "BUY":
                try:
                    self.register_trailing_stop(
                        decision.ticker,
                        fill_price or decision.entry_price,
                        decision.trailing_stop_atr,
                    )
                    if decision.take_profit_price:
                        self.register_take_profit(decision.ticker, decision.take_profit_price)
                except Exception as reg_exc:
                    # An unprotected position is a risk event — make it loud.
                    logger.critical(
                        f"[OrderExecutor] Could not arm trailing stop for {decision.ticker} "
                        f"after BUY {order_id} — POSITION IS UNPROTECTED: {reg_exc}"
                    )

            return self._make_result(decision, trade_id, qty=qty,
                                     status="submitted", order_id=order_id,
                                     fill_price=fill_price)

        except Exception as exc:
            # Unwrap tenacity RetryError to get the real Alpaca error message
            real_error = self._unwrap_error(exc)
            logger.error(
                f"[OrderExecutor] ORDER FAILED: {decision.direction} "
                f"{decision.ticker}: {real_error}"
            )
            # Record failure time so we don't retry for FAILED_ORDER_COOLDOWN_MIN
            self._failed_order_times[(decision.ticker, decision.direction)] = (
                datetime.now(timezone.utc)
            )
            return self._make_result(decision, trade_id, qty=qty,
                                     status="failed", error=real_error)

    def activate_kill_switch(self) -> None:
        """
        Activate the kill switch — blocks all future order submissions.
        Also cancels open orders and closes all positions via Alpaca.
        """
        logger.critical("[OrderExecutor] KILL SWITCH ACTIVATED")
        self._kill_switch_active = True
        try:
            client = self._get_client()
            client.close_all_positions()
        except Exception as exc:
            logger.error(f"[OrderExecutor] Kill switch close-all failed: {exc}")

    def deactivate_kill_switch(self) -> None:
        """Manually deactivate the kill switch (requires human intervention)."""
        self._kill_switch_active = False
        logger.info("[OrderExecutor] Kill switch deactivated — trading resumed")

    # ── Trailing stop management ──────────────────────────────────────────────

    def register_trailing_stop(
        self, ticker: str, entry_price: float, atr: float
    ) -> None:
        """Register a new trailing stop after a BUY order is submitted."""
        mult = self.config.effective_risk.trailing_stop_atr_mult
        stop_price = entry_price - (mult * atr) if atr > 0 else entry_price * (1 - self.config.effective_risk.stop_loss_pct)
        self._trailing_stops[ticker] = {
            "high_water": entry_price,
            "stop_price": stop_price,
            "atr": atr,
        }
        self._save_trailing_stops()
        logger.info(
            f"[OrderExecutor] Trailing stop registered for {ticker}: "
            f"entry=${entry_price:.2f}, stop=${stop_price:.2f}, ATR=${atr:.2f}"
        )

    def update_trailing_stops(self, price_map: dict[str, float]) -> list[str]:
        """
        Update trailing stops with current prices. Call on each signal cycle.

        Args:
            price_map: {ticker: current_price}

        Returns:
            List of tickers whose trailing stop was triggered.
        """
        mult = self.config.effective_risk.trailing_stop_atr_mult
        triggered = []
        for ticker, state in list(self._trailing_stops.items()):
            price = price_map.get(ticker)
            if price is None:
                continue

            # Trail up: if price made a new high, raise the stop.
            # If ATR is unavailable, fall back to a percentage trail — otherwise
            # the stop would be set to the price itself and self-trigger instantly.
            if price > state["high_water"]:
                atr = state.get("atr") or 0.0
                if atr > 0:
                    new_stop = price - (mult * atr)
                else:
                    new_stop = price * (1 - self.config.effective_risk.stop_loss_pct)
                state["high_water"] = price
                # Never lower an existing stop
                state["stop_price"] = max(state["stop_price"], new_stop)
                self._save_trailing_stops()
                logger.debug(
                    f"[OrderExecutor] Trailing stop raised for {ticker}: "
                    f"high=${price:.2f}, new_stop=${state['stop_price']:.2f}"
                )

            # Check if stop triggered
            if price <= state["stop_price"]:
                logger.warning(
                    f"[OrderExecutor] TRAILING STOP TRIGGERED for {ticker}: "
                    f"price=${price:.2f} <= stop=${state['stop_price']:.2f}"
                )
                triggered.append(ticker)

        # Remove triggered tickers
        for ticker in triggered:
            del self._trailing_stops[ticker]
        if triggered:
            self._save_trailing_stops()

        return triggered

    def get_trailing_stop(self, ticker: str) -> Optional[dict]:
        """Get current trailing stop state for a ticker, or None."""
        return self._trailing_stops.get(ticker)

    def remove_trailing_stop(self, ticker: str) -> None:
        """Remove trailing stop tracking for a ticker (e.g. after manual sell)."""
        self._trailing_stops.pop(ticker, None)
        self._save_trailing_stops()

    # ── Take-profit management ────────────────────────────────────────────────

    def register_take_profit(self, ticker: str, take_profit_price: float) -> None:
        """Register a take-profit target after a BUY order is submitted."""
        self._take_profits[ticker] = take_profit_price
        logger.info(
            f"[OrderExecutor] Take-profit registered for {ticker}: "
            f"target=${take_profit_price:.2f}"
        )
        self._save_take_profits()

    def check_take_profits(self, price_map: dict[str, float]) -> list[str]:
        """
        Check if any positions hit their take-profit target.

        Args:
            price_map: {ticker: current_price}

        Returns:
            List of tickers that hit their take-profit target.
        """
        triggered = []
        for ticker, target in list(self._take_profits.items()):
            price = price_map.get(ticker)
            if price is None:
                continue
            if price >= target:
                logger.info(
                    f"[OrderExecutor] TAKE-PROFIT HIT for {ticker}: "
                    f"price=${price:.2f} >= target=${target:.2f}"
                )
                triggered.append(ticker)

        for ticker in triggered:
            del self._take_profits[ticker]
            self._trailing_stops.pop(ticker, None)  # clean up trailing stop too

        if triggered:
            self._save_take_profits()
            self._save_trailing_stops()

        return triggered

    def prune_unheld(self, held: set[str]) -> list[str]:
        """
        Drop trailing stops and take-profit targets for positions not held.

        A target outlives the position it was set for: a stop-loss bracket
        filled at the broker, a SELL recorded on a later cycle, a position
        closed by hand. On 2026-12-24 a take-profit fired at its target for a
        stock the account did not hold, and `_exit_position` refused the SELL —
        correct, but it should never have been asked. The file held targets for
        five times as many tickers as there were positions.

        An exit path already clears both for the ticker it closes; this catches
        what leaked past, so an exit that was never seen cannot fire months
        later against a stock the account does not own.

        Args:
            held: Tickers the broker currently reports a position in. MUST be
                the real answer — an empty set from a failed read would clear
                every target, so the caller checks before calling.

        Returns:
            The tickers whose protection was dropped, for the caller to log.
        """
        dropped = sorted(
            (set(self._trailing_stops) | set(self._take_profits)) - set(held)
        )
        if not dropped:
            return []

        for ticker in dropped:
            self._trailing_stops.pop(ticker, None)
            self._take_profits.pop(ticker, None)
        self._save_trailing_stops()
        self._save_take_profits()
        logger.info(
            f"[OrderExecutor] Dropped stale protection for {len(dropped)} "
            f"no longer held: {', '.join(dropped)}"
        )
        return dropped

    def get_take_profit(self, ticker: str) -> Optional[float]:
        """Get take-profit target for a ticker, or None."""
        return self._take_profits.get(ticker)

    def remove_take_profit(self, ticker: str) -> None:
        """Remove take-profit tracking for a ticker."""
        self._take_profits.pop(ticker, None)
        self._save_take_profits()

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _poll_fill_price(self, order_id: str, retries: int = 3, delay: float = 1.5) -> float:
        """Poll Alpaca for the actual fill price of a submitted order."""
        if not order_id or order_id == "DRY-RUN":
            return 0.0
        try:
            from alpaca.trading.requests import GetOrderByIdRequest
            client = self._get_client()._trading_client
            for _ in range(retries):
                time.sleep(delay)
                order = client.get_order_by_id(order_id)
                if order.filled_avg_price is not None:
                    return float(order.filled_avg_price)
        except Exception as exc:
            logger.debug(f"[OrderExecutor] Could not poll fill price for {order_id}: {exc}")
        return 0.0

    def restore_trailing_stops(self) -> None:
        """
        Re-register trailing stops for all currently held Alpaca positions on startup.

        Priority order per ticker:
        1. Already in _trailing_stops (loaded from disk) — keep as-is, high-water preserved.
        2. Not on disk — fetch recent bars to compute ATR, use current price as high_water
           (better than entry price which could be stale by months).
        """
        if self.dry_run:
            return
        try:
            positions = self._get_client().get_positions()
            if positions.empty:
                return

            restored = skipped = 0
            for _, row in positions.iterrows():
                ticker = row["ticker"]
                if ticker in self._trailing_stops:
                    skipped += 1  # disk state is current — nothing to do
                    continue

                # Fetch recent bars to get ATR; fall back to hard stop if unavailable.
                # Request 45 calendar days (~30 trading days) — a 14-period ATR needs
                # at least 15 bars, and 20 calendar days only yields ~12 after
                # weekends and holidays, which silently skipped the ATR entirely.
                # High-water must reflect the peak seen *while holding*, which we
                # cannot recover after a restart. Use max(entry, current) — never the
                # pre-entry window high, which would place the stop above the current
                # price and force an immediate spurious exit on a profitable position.
                atr = 0.0
                entry_price = float(row["avg_entry_price"])
                current_price = float(row["current_price"])
                high_water = max(entry_price, current_price)
                try:
                    bars = self._get_client().get_recent_bars(ticker, days=45)
                    if not bars.empty and len(bars) >= 15:
                        h = bars["high"]
                        l = bars["low"]
                        c = bars["close"]
                        tr = pd.concat(
                            [h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1
                        ).max(axis=1)
                        atr_val = tr.rolling(14).mean().iloc[-1]
                        if pd.notna(atr_val) and atr_val > 0:
                            atr = float(atr_val)
                    else:
                        logger.warning(
                            f"[OrderExecutor] {ticker}: only {len(bars)} bars available "
                            f"— using percentage stop instead of ATR"
                        )
                except Exception as exc:
                    logger.warning(f"[OrderExecutor] ATR fetch failed for {ticker}: {exc}")

                mult = self.config.effective_risk.trailing_stop_atr_mult
                if atr > 0:
                    stop = high_water - mult * atr
                else:
                    stop = entry_price * (1 - self.config.effective_risk.stop_loss_pct)

                # Safety net: a restored stop must never sit at or above the current
                # price, or the next position check would sell immediately.
                max_stop = current_price * (1 - self.config.effective_risk.stop_loss_pct)
                if stop >= current_price:
                    logger.warning(
                        f"[OrderExecutor] {ticker}: computed stop ${stop:.2f} >= current "
                        f"${current_price:.2f} — clamping to ${max_stop:.2f}"
                    )
                    stop = max_stop

                self._trailing_stops[ticker] = {
                    "high_water": high_water,
                    "stop_price": stop,
                    "atr": atr,
                }
                restored += 1
                logger.info(
                    f"[OrderExecutor] Restored stop for {ticker}: "
                    f"high_water=${high_water:.2f}, stop=${stop:.2f}, ATR=${atr:.2f}"
                )

            self._save_trailing_stops()
            logger.info(
                f"[OrderExecutor] Trailing stops: {skipped} from disk, {restored} rebuilt"
            )
        except Exception as exc:
            logger.warning(f"[OrderExecutor] Could not restore trailing stops: {exc}")

    def _trailing_stops_path(self):
        from pathlib import Path
        return Path(self.config.data.storage_path) / "audit" / "trailing_stops.json"

    def _load_trailing_stops(self) -> dict[str, dict]:
        """Load persisted trailing stop state, pulling the S3 copy when reading."""
        import json
        path = self._trailing_stops_path()
        self._sync_state_file(path)
        if not path.exists():
            return {}
        try:
            return json.loads(path.read_text())
        except Exception:
            return {}

    def _save_trailing_stops(self) -> None:
        """Persist trailing stop state to disk so restarts don't lose high-water marks."""
        import json
        path = self._trailing_stops_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self._trailing_stops))
        self._upload_state_file(path)

    def _take_profits_path(self):
        from pathlib import Path
        return Path(self.config.data.storage_path) / "audit" / "take_profits.json"

    def _load_take_profits(self) -> dict[str, float]:
        """Load persisted take-profit targets, pulling the S3 copy when reading."""
        import json
        path = self._take_profits_path()
        self._sync_state_file(path)
        if not path.exists():
            return {}
        try:
            return json.loads(path.read_text())
        except Exception:
            return {}

    def _save_take_profits(self) -> None:
        """Persist take-profit targets to disk."""
        import json
        path = self._take_profits_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self._take_profits))
        self._upload_state_file(path)

    # ── State files shared with the dashboard ─────────────────────────────────
    #
    # trailing_stops.json and take_profits.json live under data/audit/ but were
    # never uploaded, so the dashboard — which runs on another machine — saw no
    # stops at all and reported every position as "Not tracked". They go to S3
    # after each save now, and a reader pulls them before each load.

    def _upload_state_file(self, path) -> None:
        """Push a stop/take-profit state file to S3. Never raises."""
        try:
            self.store._s3_upload(path)
        except Exception as exc:
            logger.warning(f"[OrderExecutor] Could not upload {path.name}: {exc}")

    def _sync_state_file(self, path) -> None:
        """Pull a stop/take-profit state file from S3 before reading it."""
        try:
            self.store._s3_download(path)
        except Exception as exc:
            logger.debug(f"[OrderExecutor] Could not sync {path.name}: {exc}")

    def _cooldown_path(self):
        from pathlib import Path
        return Path(self.config.data.storage_path) / "audit" / "cooldowns.json"

    def _load_cooldowns(self) -> dict[str, datetime]:
        import json
        path = self._cooldown_path()
        if not path.exists():
            return {}
        try:
            raw = json.loads(path.read_text())
            return {
                ticker: datetime.fromisoformat(ts)
                for ticker, ts in raw.items()
            }
        except Exception:
            return {}

    def _save_cooldowns(self) -> None:
        import json
        path = self._cooldown_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = {ticker: ts.isoformat() for ticker, ts in self._cooldown_exits.items()}
        path.write_text(json.dumps(raw))

    def _check_position(self, decision: TradeDecision) -> str:
        """
        Return a skip reason if position state conflicts with this order:
          - BUY when we already hold a position → skip (prevents wash trade)
          - SELL when we hold no position → skip (prevents accidental short)
        Returns empty string if safe to proceed.
        """
        if self.dry_run:
            return ""
        try:
            positions = self._get_client().get_positions()
            held_tickers = set(positions["ticker"].tolist()) if not positions.empty else set()
        except Exception as exc:
            logger.warning(f"[OrderExecutor] Could not fetch positions for {decision.ticker}: {exc}")
            # Fail safe: block SELL (unknown position state → would short accidentally),
            # allow BUY through (worst case: duplicate position, caught next cycle).
            if decision.direction == "SELL":
                return f"position state unknown (API error) — blocking SELL to prevent accidental short"
            return ""

        if decision.direction == "BUY" and decision.ticker in held_tickers:
            return f"already holding {decision.ticker} — skipping duplicate BUY"

        # Staleness filter: skip BUY if price has moved >2% from signal price
        if decision.direction == "BUY":
            try:
                current = self._get_client().get_latest_price(decision.ticker)
                if current:
                    drift = abs(current - decision.entry_price) / decision.entry_price
                    if drift > 0.02:
                        return (f"{decision.ticker} price drifted {drift*100:.1f}% from signal "
                                f"(signal=${decision.entry_price:.2f}, now=${current:.2f}) — stale signal")
            except Exception:
                pass

        if decision.direction == "BUY" and decision.ticker in self._cooldown_exits:
            from datetime import timedelta
            elapsed = datetime.now(timezone.utc) - self._cooldown_exits[decision.ticker]
            cooldown = timedelta(hours=4)
            if elapsed < cooldown:
                remaining = int((cooldown - elapsed).total_seconds() / 60)
                return f"{decision.ticker} in cooldown — {remaining}m until re-entry allowed"

            # Confidence penalty window: ticker was stopped in last 30 days.
            # Require higher confidence to re-enter — filters borderline signals
            # on tickers that already proved they can go against us.
            penalty_window = timedelta(days=30)
            if elapsed < penalty_window:
                required = self.config.risk.min_confidence + 0.10  # e.g. 0.60 → 0.70
                if decision.confidence < required:
                    return (
                        f"{decision.ticker} stopped out {int(elapsed.days)}d ago — "
                        f"confidence {decision.confidence:.2f} below re-entry bar "
                        f"({required:.2f} required for 30d after a stop)"
                    )

        if decision.direction == "SELL" and decision.ticker not in held_tickers:
            return f"no position in {decision.ticker} — skipping SELL (would be short)"

        return ""

    def _unwrap_error(self, exc: Exception) -> str:
        """
        Extract the real error message from a tenacity RetryError.
        RetryError wraps the last attempt's exception; without unwrapping
        you only get a useless memory-address string like 'RetryError[<Future at 0x...>]'.
        """
        try:
            from tenacity import RetryError
            if isinstance(exc, RetryError):
                underlying = exc.last_attempt.exception()
                if underlying is not None:
                    return f"{type(underlying).__name__}: {underlying}"
        except Exception:
            pass
        return str(exc)

    def _check_safety(self, decision: TradeDecision) -> str:
        """
        Return a non-empty reason string if the order should be blocked,
        or an empty string if it's safe to proceed.
        """
        if self._kill_switch_active:
            return "kill switch is active"

        if not decision.approved:
            return f"decision not approved: {decision.block_reason}"

        mode = self.config.trading.mode
        if mode not in ("paper", "live"):
            return f"unknown trading mode '{mode}'"

        from zoneinfo import ZoneInfo
        from datetime import time as dtime
        now_et = datetime.now(ZoneInfo("America/New_York")).time()

        # Block all orders outside regular market hours (9:30–16:00 ET)
        # Alpaca rejects market orders after hours; paper mode just queues them
        # which causes ghost fills at unexpected prices
        if not (dtime(9, 30) <= now_et < dtime(16, 0)):
            return f"outside market hours ({now_et.strftime('%H:%M')} ET) — skipping"

        # Block BUYs in first 30 min after market open — opening volatility
        # causes tight stops to trigger immediately on valid entries
        if decision.direction == "BUY" and now_et < dtime(10, 0):
            return "opening range buffer (9:30–10:00 AM ET) — waiting for volatility to settle"

        # Block orders that recently failed — prevents retry storms
        from datetime import timedelta
        key = (decision.ticker, decision.direction)
        last_fail = self._failed_order_times.get(key)
        if last_fail:
            elapsed = datetime.now(timezone.utc) - last_fail
            cooldown = timedelta(minutes=self.FAILED_ORDER_COOLDOWN_MIN)
            if elapsed < cooldown:
                remaining = int((cooldown - elapsed).total_seconds() / 60)
                return (f"{decision.ticker} {decision.direction} failed recently — "
                        f"retry blocked for {remaining}m more")

        return ""

    def _compute_qty(self, decision: TradeDecision) -> float:
        """
        Compute share quantity from position size USD and entry price.
        Rounds down to 2 decimal places (Alpaca supports fractional shares).
        """
        if decision.entry_price <= 0:
            return 0.0
        raw = decision.position_size_usd / decision.entry_price
        return max(0.0, round(raw - 0.005, 2))   # floor to 2dp

    def _get_client(self):
        """Lazy-init the Alpaca client on first use."""
        if self._alpaca is None:
            from src.ingestion.alpaca_client import AlpacaClient
            self._alpaca = AlpacaClient()
        return self._alpaca

    def _make_result(
        self,
        decision: TradeDecision,
        trade_id: str,
        qty: float = 0.0,
        status: str = "skipped",
        order_id: str = "",
        error: str = "",
        fill_price: float = 0.0,
    ) -> OrderResult:
        return OrderResult(
            trade_id=trade_id,
            timestamp_submitted=datetime.now(timezone.utc),
            ticker=decision.ticker,
            direction=decision.direction,
            strategy=decision.strategy,
            pattern=decision.pattern,
            qty=qty,
            entry_price=decision.entry_price,
            stop_loss_price=decision.stop_loss_price,
            position_size_usd=decision.position_size_usd,
            confidence=decision.confidence,
            order_id=order_id,
            status=status,
            mode=self.config.trading.mode,
            error=error,
            approved=decision.approved,
            block_reason=decision.block_reason,
            fill_price=fill_price,
        )

    def _save_audit(self, results: List[OrderResult]) -> None:
        """Persist all order results to the monthly audit Parquet file."""
        rows = [
            {
                "trade_id":            r.trade_id,
                "timestamp_submitted": r.timestamp_submitted,
                "ticker":              r.ticker,
                "direction":           r.direction,
                "strategy":            r.strategy,
                "pattern":             r.pattern,
                "qty":                 r.qty,
                "entry_price":         r.entry_price,
                "stop_loss_price":     r.stop_loss_price,
                "position_size_usd":   r.position_size_usd,
                "confidence":          r.confidence,
                "order_id":            r.order_id,
                "status":              r.status,
                "mode":                r.mode,
                "error":               r.error,
                "approved":            r.approved,
                "block_reason":        r.block_reason,
                "fill_price":          r.fill_price if r.fill_price else None,
            }
            for r in results
        ]
        df = pd.DataFrame(rows)
        try:
            self.store.save_audit(df)
        except Exception as exc:
            logger.error(f"[OrderExecutor] Failed to save audit log: {exc}")
