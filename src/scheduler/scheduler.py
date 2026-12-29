"""
scheduler/scheduler.py — APScheduler job runner for the signal pipeline.

Jobs (times are US/Eastern):
  - data_sync:        05:00 daily     — fetch latest OHLCV from Polygon
  - signal_pipeline:  every 5 min     — run DecisionEngine for all tickers
                      (only fires during market hours 09:30–16:00 Mon–Fri)
  - drift_check:      Sunday 20:00    — weekly ModelMonitor drift report
  - recalibrate:      quarterly       — re-run backtests, update baselines

Usage:
    scheduler = TradingScheduler()
    scheduler.start()          # blocking
    scheduler.start_background()  # non-blocking (for tests / embedding)
    scheduler.stop()
"""
from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from typing import Callable, List, Optional

import pandas as pd
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger
from loguru import logger
from zoneinfo import ZoneInfo

from src.config import get_config
from src.ingestion.storage import ParquetStore
from src.execution.decision_engine import DecisionEngine
from src.risk.risk_manager import PortfolioState
from src.monitoring.model_monitor import ModelMonitor, DriftReport
from src.scheduler.market_calendar import CalendarUnavailable, MarketCalendar


ET = ZoneInfo("America/New_York")


def clock_aligned_trigger(minutes: int) -> Optional[CronTrigger]:
    """
    A trigger that fires at fixed minutes past the hour, or None.

    An IntervalTrigger counts from the moment the process starts, so every
    deploy restart pushes the next run back by up to the whole interval. On a
    day of frequent deploys the scoring cycles thin out exactly when they are
    being watched. Anchored to the clock, a restart costs at most the single run
    that was due while the process was down.

    Only intervals that divide the hour are expressible this way: "*/7" would
    fire at :00 through :56 and then wait 11 minutes across the hour boundary,
    which is a worse schedule than the interval it replaced. Those return None
    and the caller keeps the interval, saying so in the log rather than silently
    running a lopsided schedule.

    Args:
        minutes: Desired gap between runs, in minutes.

    Returns:
        A CronTrigger firing every `minutes` past the hour, or None when the
        interval does not divide 60 evenly.
    """
    if minutes <= 0 or minutes > 60 or 60 % minutes:
        return None
    if minutes == 60:
        # "*/60" is not a valid minute field — hourly is the top of the hour.
        return CronTrigger(minute="0", timezone=ET)
    return CronTrigger(minute=f"*/{minutes}", timezone=ET)

# How late the running process may be for a fire and still run it, in seconds.
# This covers in-process lateness only — an overrunning cycle, a busy pool — and
# not a restart, since the job store is in memory and each start schedules from
# now. Short enough that a delayed run is never so late it answers a question
# nobody is asking any more.
_MISFIRE_GRACE_SEC = 120

# Market hours (Eastern)
_MARKET_OPEN  = time(9, 30)
_MARKET_CLOSE = time(16, 0)


def _is_weekend() -> bool:
    """Return True if today is Saturday or Sunday (ET)."""
    return datetime.now(ET).weekday() >= 5


_CALENDAR = MarketCalendar()


def market_calendar() -> MarketCalendar:
    """The process's calendar, so one fetch serves every job."""
    return _CALENDAR


def _is_market_hours() -> bool:
    """
    Return True only when the venue says the market is open right now.

    The answer comes from Alpaca's calendar, not from a weekday test and a
    fixed window: Christmas Day is a weekday, and 2026-12-24 shut at 13:00 ET.
    Both were treated as full sessions, and the bot scored through them.

    A calendar that cannot be read means the question is UNANSWERED, and this
    returns False with a warning — standing down on an unknown rather than
    assuming a session, because assuming one places real orders on a holiday.
    Once a fetch has succeeded its answers are cached for the day, so a blip at
    Alpaca mid-session does not stop trading.

    Always returns True when schedule.force_market_hours is enabled
    (simulation mode), which is the one deliberate override.

    Returns:
        True if an order placed now would reach an open market.
    """
    cfg = get_config()
    if cfg.schedule.force_market_hours:
        return True
    try:
        return _CALENDAR.is_open(datetime.now(ET))
    except CalendarUnavailable as exc:
        logger.warning(
            f"[Scheduler] Standing down — cannot tell whether the market is open: {exc}"
        )
        return False


class TradingScheduler:
    """
    Orchestrates all scheduled jobs for the trading system.

    Args:
        decision_engine: Pre-built DecisionEngine (created fresh if None)
        monitor:         Pre-built ModelMonitor (created fresh if None)
        store:           Pre-built ParquetStore (created fresh if None)
        on_decisions:    Optional callback called with List[TradeDecision]
                         after each pipeline run (use for paper order submission)
        on_drift:        Optional callback called with DriftReport after each drift check
    """

    def __init__(
        self,
        decision_engine: Optional[DecisionEngine] = None,
        monitor: Optional[ModelMonitor] = None,
        store: Optional[ParquetStore] = None,
        executor=None,
        on_decisions: Optional[Callable] = None,
        on_drift: Optional[Callable] = None,
        on_discovery: Optional[Callable] = None,
    ) -> None:
        self.config  = get_config()
        self.engine  = decision_engine or DecisionEngine()
        self.monitor = monitor or ModelMonitor()
        self.store   = store or ParquetStore(self.config.data.storage_path)
        self.executor = executor  # OrderExecutor for position checks
        self.on_decisions = on_decisions
        self.on_drift     = on_drift
        self.on_discovery = on_discovery

        self._scheduler = BackgroundScheduler(timezone=str(ET))
        self._running   = False
        self._register_jobs()

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def start_background(self) -> None:
        """Start scheduler in the background (non-blocking)."""
        if self._running:
            logger.warning("[Scheduler] Already running")
            return
        self._scheduler.start()
        self._running = True
        # Restore trailing stops for any positions held before this restart
        if self.executor is not None:
            self.executor.restore_trailing_stops()
        logger.info("[Scheduler] Started (background)")

    def start(self) -> None:
        """Start scheduler and block until KeyboardInterrupt."""
        self.start_background()
        logger.info("[Scheduler] Running — press Ctrl+C to stop")
        try:
            import time as _time
            while True:
                _time.sleep(60)
        except (KeyboardInterrupt, SystemExit):
            self.stop()

    def stop(self) -> None:
        """Shutdown the scheduler gracefully."""
        if self._running:
            self._scheduler.shutdown(wait=False)
            self._running = False
            logger.info("[Scheduler] Stopped")

    @property
    def is_running(self) -> bool:
        return self._running

    def get_jobs(self) -> List[str]:
        """Return list of registered job IDs."""
        return [job.id for job in self._scheduler.get_jobs()]

    # ── Job registration ──────────────────────────────────────────────────────

    def _every(self, minutes: int, job_id: str):
        """
        The trigger for a job that runs every `minutes`, clock-anchored if it can be.

        Args:
            minutes: Gap between runs, from config.
            job_id:  Only for the log line when the clock cannot express it.

        Returns:
            A CronTrigger on the clock, or an IntervalTrigger when the interval
            does not divide the hour — in which case the log says which job kept
            the old behaviour and why, so nobody has to infer it from run times.
        """
        trigger = clock_aligned_trigger(minutes)
        if trigger is not None:
            return trigger
        logger.warning(
            f"[Scheduler] {job_id}: {minutes}min does not divide the hour, so it "
            f"stays on an interval from process start — a restart will push its "
            f"next run back by up to {minutes}min"
        )
        return IntervalTrigger(minutes=minutes, timezone=ET)

    def _register_jobs(self) -> None:
        cfg = self.config.schedule

        # 1. Daily data sync at 05:00 ET
        self._scheduler.add_job(
            self.job_data_sync,
            CronTrigger(hour=cfg.data_sync_hour, minute=0, timezone=ET),
            id="data_sync",
            name="Daily OHLCV sync",
            max_instances=1,
            misfire_grace_time=300,
        )

        # 2. Signal pipeline every N minutes past the hour (market hours only)
        self._scheduler.add_job(
            self.job_signal_pipeline,
            self._every(cfg.signal_interval_min, "signal_pipeline"),
            id="signal_pipeline",
            name="Signal pipeline",
            max_instances=1,
            # These two govern fires the RUNNING process was late for — a cycle
            # that overran its slot, a busy thread pool. They do nothing across a
            # restart: the job store is in memory, so each start registers the
            # jobs afresh and computes the next fire from now. A run due while
            # the process was down is skipped, not made up, which is what should
            # happen here: the pipeline would only recompute from current prices
            # anyway, so a "catch-up" cycle is just an extra cycle at an
            # arbitrary minute, which is the drift this change removes.
            coalesce=True,
            misfire_grace_time=_MISFIRE_GRACE_SEC,
        )

        # 2b. Position check (trailing stops + take profits), on the clock
        self._scheduler.add_job(
            self.job_position_check,
            self._every(cfg.position_check_interval_min, "position_check"),
            id="position_check",
            name="Position check (stops + take-profits)",
            max_instances=1,
            # As above: in-process lateness is tolerated and collapsed, a fire
            # lost to downtime is not made up. The exposure is the gap between
            # the process coming back and the next slot — at most
            # position_check_interval_min, and the same gap the interval trigger
            # had, so nothing is worse here.
            coalesce=True,
            misfire_grace_time=_MISFIRE_GRACE_SEC,
        )

        # 3. Weekly drift check — Sunday at drift_check_hour ET
        self._scheduler.add_job(
            self.job_drift_check,
            CronTrigger(
                day_of_week=cfg.drift_check_day,
                hour=cfg.drift_check_hour,
                minute=0,
                timezone=ET,
            ),
            id="drift_check",
            name="Weekly drift check",
            max_instances=1,
        )

        # 4. Quarterly recalibration — 1st of Jan/Apr/Jul/Oct at 06:00 ET
        months = ",".join(str(m) for m in cfg.recalibration_months)
        self._scheduler.add_job(
            self.job_recalibrate,
            CronTrigger(month=months, day=1, hour=6, minute=0, timezone=ET),
            id="recalibrate",
            name="Quarterly recalibration",
            max_instances=1,
        )

        # 5 & 6. Discovery scan jobs (only if discovery.enabled is True)
        disc_cfg = getattr(self.config, "discovery", None)
        if disc_cfg and getattr(disc_cfg, "enabled", False):
            pre_market_hour  = getattr(disc_cfg, "pre_market_scan_hour", 8)
            scan_interval    = getattr(disc_cfg, "scan_interval_min", 30)

            # Pre-market scan: 8am ET Mon-Fri
            self._scheduler.add_job(
                self.job_discovery_scan,
                CronTrigger(hour=pre_market_hour, minute=0, day_of_week="mon-fri", timezone=ET),
                id="discovery_premarket",
                name="Pre-market discovery scan",
                max_instances=1,
                misfire_grace_time=300,
            )

            # Intraday scan: on the clock (market hours guard inside job)
            self._scheduler.add_job(
                self.job_discovery_scan,
                self._every(scan_interval, "discovery_intraday"),
                id="discovery_intraday",
                name="Intraday discovery scan",
                max_instances=1,
                coalesce=True,
                misfire_grace_time=_MISFIRE_GRACE_SEC,
            )

        # 7. Weekly missed-trades review — Sunday morning ET, after the drift
        # check. It reads the near-miss log and scores the picks forward; it
        # places nothing and changes nothing.
        an_cfg = getattr(self.config, "analysis", None)
        if an_cfg and getattr(an_cfg, "near_miss_log_enabled", False):
            self._scheduler.add_job(
                self.job_missed_trade_review,
                CronTrigger(day_of_week="sun", hour=9, minute=17, timezone=ET),
                id="missed_trade_review",
                name="Weekly missed-trades review",
                max_instances=1,
                misfire_grace_time=3600,
            )

        logger.info(f"[Scheduler] Registered jobs: {self.get_jobs()}")

    # ── Jobs ──────────────────────────────────────────────────────────────────

    def job_data_sync(self) -> None:
        """
        Fetch latest OHLCV bars from Polygon for all tradeable assets.
        Skips on weekends.
        """
        now = datetime.now(ET)
        if _is_weekend():
            logger.debug("[Scheduler] data_sync skipped — weekend")
            return

        logger.info("[Scheduler] Running data_sync job")
        from src.discovery.universe_manager import UniverseManager
        tickers = list(dict.fromkeys(
            self.config.assets.all_symbols + UniverseManager().get_tradeable_universe()
        ))

        # OHLCV sync
        synced_count = 0
        failed_tickers = []
        try:
            from src.ingestion.market_data_service import MarketDataService
            svc = MarketDataService()
            results = svc.fetch_incremental_update(tickers)
            for ticker, rows in results.items():
                if rows >= 0:
                    synced_count += 1
                else:
                    failed_tickers.append(ticker)
        except Exception as exc:
            logger.error(f"[Scheduler] data_sync job failed: {exc}")
            try:
                from src.notifications import notify
                notify(f"Data sync crashed: {exc}", level="critical")
            except Exception:
                pass

        # ── Staleness audit: alert on any ticker still stale after sync ──────
        # This catches silent failures where Alpaca returns 0 rows but no error.
        # Discovery tickers stale >30 days are auto-ignored (delisted / bad symbol).
        try:
            import pandas as pd
            from datetime import date as _date
            from src.config import get_config as _get_config
            # Measured in SESSIONS, not calendar days. The old threshold was 3
            # calendar days with the comment "allow weekends (Sat+Sun = 2 days
            # gap)", so the first session after a holiday weekend put every
            # ticker 4 days behind and all 306 tripped it — a critical alert on
            # a Monday morning with nothing wrong and no data missing, because
            # the Thursday close WAS the most recent close in existence.
            # One session behind is normal: the sync runs pre-market, so during
            # a session the newest stored close is the previous session's.
            stale_threshold_sessions = 2
            auto_ignore_days     = 30 # discovery tickers with no data this long → ignore
            stale_after_sync = []
            config_tickers = set(_get_config().assets.all_tradeable)
            today = _date.today()

            for ticker in tickers:
                df = self.store.load_ohlcv(ticker)
                if df.empty:
                    days_old = 999
                    sessions_old = 999
                else:
                    latest   = pd.to_datetime(df["timestamp"]).max().date()
                    days_old = (today - latest).days
                    try:
                        sessions_old = _CALENDAR.trading_days_between(latest, today)
                    except CalendarUnavailable as cal_exc:
                        # Without the calendar this cannot be judged. Say so once
                        # and judge nothing: a guessed session count is the same
                        # mistake in the other direction, and a false "all clear"
                        # is worse than a false alarm.
                        logger.warning(
                            f"[Scheduler] Staleness audit skipped — {cal_exc}"
                        )
                        stale_after_sync = []
                        break

                if sessions_old <= stale_threshold_sessions:
                    continue

                # Auto-ignore permanently-stale discovery tickers
                if ticker not in config_tickers and days_old >= auto_ignore_days:
                    try:
                        from src.discovery.universe_manager import UniverseManager
                        um = UniverseManager()
                        if um.ignore(ticker):
                            logger.warning(
                                f"[Scheduler] Auto-ignored discovery ticker {ticker} "
                                f"— no fetchable data for {days_old}d"
                            )
                            try:
                                from src.notifications import notify
                                notify(
                                    f"Auto-ignored {ticker}: no market data for {days_old} days "
                                    f"(likely delisted or bad symbol)",
                                    level="warning",
                                )
                            except Exception:
                                pass
                            continue  # removed from universe, skip alert
                    except Exception as ign_exc:
                        logger.warning(f"[Scheduler] Could not auto-ignore {ticker}: {ign_exc}")

                suffix = (
                    "(no data)" if df.empty
                    else f"({sessions_old} session(s) behind, last close {days_old}d ago)"
                )
                stale_after_sync.append(f"{ticker}{suffix}")

            if stale_after_sync:
                msg = (f"⚠️ DATA STALENESS ALERT: {len(stale_after_sync)} tickers more than "
                       f"{stale_threshold_sessions} trading sessions behind after sync — "
                       f"signals will use old prices!\n{', '.join(stale_after_sync)}")
                logger.error(f"[Scheduler] {msg}")
                try:
                    from src.notifications import notify
                    notify(msg, level="critical")
                except Exception:
                    pass
            else:
                logger.info("[Scheduler] Staleness audit passed — all tickers fresh")
        except Exception as exc:
            logger.warning(f"[Scheduler] Staleness audit failed: {exc}")

        # Notify sync results
        try:
            from src.notifications import notify
            if failed_tickers:
                notify(f"Daily sync: {synced_count} tickers OK, {len(failed_tickers)} failed ({', '.join(failed_tickers[:5])})",
                       level="warning")
            elif synced_count > 0:
                notify(f"Daily sync complete: {synced_count} tickers updated", level="info")
        except Exception:
            pass

        # News sync (Finnhub — runs after OHLCV, failures don't block pipeline)
        try:
            import time as _time
            from src.ingestion.news_service import NewsService
            news_svc = NewsService()
            for ticker in tickers:
                try:
                    news_df = news_svc.fetch_company_news(ticker, days_back=2)
                    if not news_df.empty:
                        self.store.save_news(ticker, news_df)
                        logger.debug(f"[Scheduler] News synced {ticker}: {len(news_df)} articles")
                    # Finnhub free tier is 60 req/min → need >=1s between calls.
                    # 0.5s (=120/min) was 2x over the limit and caused the
                    # FinnhubAPIException storm during data_sync.
                    _time.sleep(1.1)
                except Exception as exc:
                    logger.warning(f"[Scheduler] News sync failed for {ticker}: {exc}")
        except Exception as exc:
            logger.error(f"[Scheduler] news_sync job failed: {exc}")

    def job_signal_pipeline(self) -> None:
        """
        Run the full signal pipeline for all tradeable tickers.
        Only executes during market hours.
        """
        if not _is_market_hours():
            logger.debug("[Scheduler] signal_pipeline skipped — outside market hours")
            return

        logger.info("[Scheduler] Running signal_pipeline job")

        from src.discovery.universe_manager import UniverseManager
        tickers  = UniverseManager().get_tradeable_universe()
        data_map: dict  = {}
        price_map: dict = {}

        for ticker in tickers:
            df = self.store.load_ohlcv(ticker)
            if df.empty:
                logger.warning(f"[Scheduler] No OHLCV data for {ticker} — skipping")
                continue
            data_map[ticker]  = df
            price_map[ticker] = float(df["close"].iloc[-1])

        # Try to use live prices instead of stale stored close
        try:
            from src.ingestion.alpaca_client import AlpacaClient
            _alpaca_live = AlpacaClient()
            for ticker in list(price_map.keys()):
                live_price = _alpaca_live.get_latest_price(ticker)
                if live_price is not None:
                    price_map[ticker] = live_price
        except Exception as _live_exc:
            logger.debug(f"[Scheduler] Live price fetch unavailable: {_live_exc} — using stored close")

        if not data_map:
            logger.warning("[Scheduler] signal_pipeline: no data available")
            return

        portfolio = self._build_portfolio_state()
        if portfolio is None:
            logger.error("[Scheduler] signal_pipeline: portfolio state unavailable — skipping cycle")
            return

        try:
            decisions = self.engine.decide_all(
                tickers=list(data_map),
                data_map=data_map,
                price_map=price_map,
                portfolio=portfolio,
            )

            self._record_watchlist_picks()

            try:
                from src.notifications import notify
                from datetime import datetime as _dt
                now_str = _dt.now(ET).strftime("%H:%M ET")

                if decisions:
                    df_out = self.engine.decisions_to_dataframe(decisions)
                    self.store.save_signals(df_out)
                    logger.info(f"[Scheduler] Pipeline: {len(decisions)} decision(s) saved")
                    # No per-decision notify here — executor sends the real notification
                    # after confirming the order actually submitted (skipped orders are silent).
                else:
                    logger.info("[Scheduler] Pipeline: no approved decisions this cycle")
                    notify(
                        f"Scan {now_str} — {len(data_map)} tickers checked, no signals",
                        level="info",
                    )
            except Exception:
                pass

            if decisions and self.on_decisions:
                self.on_decisions(decisions)

        except Exception as exc:
            logger.error(f"[Scheduler] signal_pipeline failed: {exc}")
            try:
                from src.notifications import notify
                notify(f"Signal pipeline crashed: {exc}", level="critical")
            except Exception:
                pass

    def job_position_check(self) -> None:
        """
        Fast loop: check trailing stops and take-profit targets for held positions.
        Only executes during market hours. Requires an executor to be injected.
        """
        if not _is_market_hours():
            return

        if self.executor is None:
            logger.debug("[Scheduler] position_check skipped — no executor")
            return

        logger.debug("[Scheduler] Running position_check job")

        try:
            from src.ingestion.alpaca_client import AlpacaClient
            from src.notifications import notify
            alpaca = AlpacaClient()

            positions     = alpaca._trading_client.get_all_positions()
            open_tickers  = {p.symbol for p in positions}
            stop_pct      = self.config.effective_risk.stop_loss_pct  # live: 0.06, paper: 0.07

            # ── Drop protection for positions that are no longer held ─────────
            # Only on a non-empty read: an empty positions list is also what a
            # transient broker error looks like, and acting on it would clear
            # the protection on every position actually held. The same caution
            # guards the broker-closed reconciliation just below.
            if positions and self.executor is not None:
                try:
                    self.executor.prune_unheld(open_tickers)
                except Exception as prune_exc:
                    logger.warning(
                        f"[Scheduler] Could not drop stale protection: {prune_exc}"
                    )

            # ── Detect broker-closed positions (Alpaca filled a stop/TP bracket) ──
            # Any ticker with an open audit BUY that's no longer in Alpaca positions
            # was closed by the broker — fetch the fill price and write the exit.
            try:
                audit_entries = self.store.get_open_trade_entries()
                for ticker in set(audit_entries) - open_tickers:
                    # Only treat as broker-closed if a SELL actually filled AFTER
                    # this position's entry. Otherwise a transient empty positions
                    # read (or a stale SELL from a prior round-trip) would wrongly
                    # close a position that is still held.
                    entry_time = audit_entries.get(ticker)
                    exit_price = alpaca.get_last_filled_sell(ticker, after=entry_time)
                    if exit_price:
                        self.store.close_open_trade(ticker, exit_price, "broker_closed")
                        logger.info(f"[Scheduler] Broker-closed exit written for {ticker} @ ${exit_price:.2f}")
                        # Drop stale protection for a position that is no longer held,
                        # otherwise its trailing stop keeps "triggering" every cycle on
                        # a position that cannot be sold.
                        if self.executor is not None:
                            self.executor.remove_trailing_stop(ticker)
                            self.executor.remove_take_profit(ticker)
                            # And block re-entry, exactly as the stop-loss path does.
                            # This path catches the exits that path missed — a SELL
                            # whose fill confirmed later than the wait allowed. The
                            # position closed for the same reason and deserves the
                            # same cooling-off; without it the worst exits, the ones
                            # slowest to confirm, were the only ones the bot could
                            # buy straight back.
                            from datetime import timezone as _tz
                            self.executor._cooldown_exits[ticker] = datetime.now(_tz.utc)
                            self.executor._save_cooldowns()
                            logger.info(
                                f"[Scheduler] Cooldown set for {ticker} — "
                                f"re-entry blocked for 4h after broker-closed exit"
                            )
            except Exception as _bc_exc:
                logger.debug(f"[Scheduler] Broker-closed check failed: {_bc_exc}")

            # ── Hard stop loss: check ALL held positions regardless of memory state ──
            # This catches positions that were opened before a restart or that errored
            # during order submission but still filled on Alpaca.
            for p in positions:
                ticker = p.symbol
                unrealized_pct = float(p.unrealized_plpc)  # e.g. -0.087 = -8.7%
                if unrealized_pct <= -stop_pct:
                    current_price = float(p.current_price)
                    entry_price   = float(p.avg_entry_price)
                    logger.warning(
                        f"[Scheduler] Hard stop triggered: {ticker} "
                        f"down {unrealized_pct*100:.1f}% "
                        f"(entry=${entry_price:.2f}, now=${current_price:.2f})"
                    )
                    try:
                        qty = float(p.qty)
                        order = alpaca.submit_market_order(ticker, qty, "sell")
                        # Only record the exit once the broker confirms the fill, and at the
                        # real fill price — an accepted-but-unfilled or rejected SELL would
                        # otherwise be written to the audit log as a closed trade.
                        fill_price = alpaca.wait_for_fill((order or {}).get("order_id", ""))
                        if not fill_price:
                            logger.error(
                                f"[Scheduler] Hard stop SELL for {ticker} did not confirm a "
                                f"fill — position still held, no exit recorded"
                            )
                            notify(
                                f"⚠️ {ticker} stop-loss SELL did not fill — position still open",
                                level="critical", ticker=ticker,
                            )
                            continue
                        notify(
                            f"🛑 Stop loss hit: SELL {ticker} @ ${fill_price:.2f} "
                            f"({unrealized_pct*100:.1f}%)",
                            level="stop", ticker=ticker,
                        )
                        self.store.close_open_trade(ticker, fill_price, "stop_loss")
                        if self.executor is not None:
                            from datetime import timezone as _tz
                            self.executor._cooldown_exits[ticker] = datetime.now(_tz.utc)
                            self.executor._save_cooldowns()
                            logger.info(
                                f"[Scheduler] Cooldown set for {ticker} — "
                                f"re-entry blocked for 4h after stop-loss exit"
                            )
                    except Exception as sell_exc:
                        logger.error(f"[Scheduler] Stop loss SELL failed for {ticker}: {sell_exc}")

            # ── In-memory trailing stops and take-profits ─────────────────────────
            price_map: dict = {}
            trailing_stops = getattr(self.executor, "_trailing_stops", {})
            take_profits   = getattr(self.executor, "_take_profits", {})
            tickers_to_check = set(trailing_stops.keys()) | set(take_profits.keys())

            if tickers_to_check:
                for ticker in tickers_to_check:
                    price = alpaca.get_latest_price(ticker)
                    if price is not None:
                        price_map[ticker] = price

            if price_map:
                held_qty = {p.symbol: float(p.qty) for p in positions}

                # Snapshot protection state BEFORE the triggers consume it. check_take_profits
                # and update_trailing_stops delete their entry when they fire, so without this
                # a SELL that never filled would leave the position open and untracked.
                prior_stops = {t: dict(s) for t, s in trailing_stops.items()}
                prior_tps   = dict(take_profits)

                def _rearm(ticker: str, reason: str) -> None:
                    """Restore trailing-stop/take-profit state after a SELL that didn't fill."""
                    if self.executor is None:
                        return
                    try:
                        if ticker in prior_stops:
                            self.executor._trailing_stops[ticker] = prior_stops[ticker]
                            self.executor._save_trailing_stops()
                        if ticker in prior_tps:
                            self.executor._take_profits[ticker] = prior_tps[ticker]
                            self.executor._save_take_profits()
                        logger.warning(
                            f"[Scheduler] Re-armed {reason} protection for {ticker} — "
                            f"SELL was not confirmed, will retry next cycle"
                        )
                    except Exception as exc:
                        logger.error(
                            f"[Scheduler] Could not re-arm {reason} protection for {ticker}: {exc}"
                        )

                def _exit_position(ticker: str, price: float, reason: str, emoji: str) -> None:
                    """
                    Submit the SELL and only record the exit once the broker confirms a fill.

                    An exit is written to the audit log, notified and cooled down ONLY after
                    Alpaca reports the SELL filled, at the real fill price. If the order
                    fails, is rejected, or does not fill, the position is still open, so the
                    trailing stop / take-profit is re-armed and the trigger is retried on the
                    next cycle instead of being silently dropped.
                    """
                    qty = held_qty.get(ticker)
                    if not qty:
                        logger.warning(
                            f"[Scheduler] {reason} for {ticker} but no Alpaca position "
                            f"found — skipping SELL (stale in-memory state)"
                        )
                        return
                    try:
                        order = alpaca.submit_market_order(ticker, qty, "sell")
                        order_id = (order or {}).get("order_id", "")
                        logger.info(
                            f"[Scheduler] {reason} SELL submitted for {ticker}: "
                            f"qty={qty} @ ~${price:.2f} | order_id={order_id}"
                        )
                    except Exception as sell_exc:
                        logger.error(f"[Scheduler] {reason} SELL FAILED for {ticker}: {sell_exc}")
                        _rearm(ticker, reason)
                        return  # don't record an exit that didn't happen

                    fill_price = alpaca.wait_for_fill(order_id)
                    if not fill_price:
                        logger.error(
                            f"[Scheduler] {reason} SELL for {ticker} did not confirm a fill "
                            f"(order_id={order_id}) — position still held, no exit recorded"
                        )
                        notify(
                            f"⚠️ {ticker} {reason} SELL did not fill — position still open",
                            level="critical", ticker=ticker,
                        )
                        _rearm(ticker, reason)
                        return

                    notify(f"{emoji} {ticker} {reason} @ ${fill_price:,.2f}",
                           level="stop", ticker=ticker)
                    self.store.close_open_trade(ticker, fill_price, reason)
                    if self.executor is not None:
                        from datetime import timezone as _tz
                        self.executor._cooldown_exits[ticker] = datetime.now(_tz.utc)
                        self.executor._save_cooldowns()

                tp_triggered = self.executor.check_take_profits(price_map)
                for ticker in tp_triggered:
                    price = price_map.get(ticker, 0)
                    if price:
                        _exit_position(ticker, price, "take_profit", "🎯")

                stop_triggered = self.executor.update_trailing_stops(price_map)
                for ticker in stop_triggered:
                    price = price_map.get(ticker, 0)
                    if price:
                        _exit_position(ticker, price, "trailing_stop", "🛑")

        except Exception as exc:
            logger.error(f"[Scheduler] position_check failed: {exc}")

    def job_drift_check(self) -> None:
        """
        Run ModelMonitor drift detection across all strategies.
        Logs a full report and calls on_drift callback if provided.
        """
        logger.info("[Scheduler] Running drift_check job")
        try:
            report = self.monitor.check_drift()
            logger.info(f"[Scheduler] Drift check complete:\n{report.summary()}")

            # Notify if drift alerts found
            if report.has_alerts:
                from src.notifications import notify
                for alert in report.alerts:
                    level = "critical" if alert.severity == "CRITICAL" else "warning"
                    notify(f"Drift: {alert.alert_type} — {alert.message}", level=level)

            if self.on_drift:
                self.on_drift(report)

        except Exception as exc:
            logger.error(f"[Scheduler] drift_check failed: {exc}")

    def job_discovery_scan(self) -> None:
        """
        Run the discovery pipeline: scan news/Reddit for trending tickers,
        screen them, add candidates, and expire stale ones.
        Only fires during market hours for intraday trigger.
        """
        if _is_weekend():
            logger.debug("[Scheduler] discovery_scan skipped — weekend")
            return

        if not _is_market_hours():
            # Allow pre-market (8am) trigger to pass; guard only truly off-hours
            now = datetime.now(ET)
            if now.time() < time(7, 30) or now.time() > time(17, 0):
                logger.debug("[Scheduler] discovery_scan skipped — outside trading window")
                return

        logger.info("[Scheduler] Running discovery_scan job")

        try:
            from src.discovery.trend_scanner import TrendScanner
            from src.discovery.stock_screener import StockScreener
            from src.discovery.universe_manager import UniverseManager

            scanner  = TrendScanner()
            screener = StockScreener()
            manager  = UniverseManager()

            candidates = scanner.scan()
            screened   = screener.screen(candidates)
            passed     = [s for s in screened if s.passed]

            # Filter out tickers already in config universe — no need to re-discover them
            config_tickers = set(self.config.assets.all_tradeable)
            truly_new = [s for s in passed if s.ticker not in config_tickers]

            # per_ticker_alerts=False: the grouped alert below says the same
            # thing once, in plain words, for every ticker at a time.
            added = manager.add_candidates(truly_new, per_ticker_alerts=False)
            manager.expire_old(days=14)

            # `added` counts a re-trending candidate that was only refreshed as
            # well, so it cannot say WHICH stocks are newly on the watchlist.
            # last_outcome can, and the report turns it into words.
            from src.discovery.scan_report import build_scan_report
            report = build_scan_report(
                trending=len(candidates),
                passed=[s.ticker for s in passed],
                outcome=manager.last_outcome,
                in_universe=[s.ticker for s in passed if s.ticker in config_tickers],
            )
            logger.info(report.log_line)

            # Immediately fetch OHLCV for newly approved tickers so they can
            # trade in the next signal cycle without waiting until 5am data sync.
            if added > 0:
                new_tickers = [s.ticker for s in truly_new]
                try:
                    from src.ingestion.market_data_service import MarketDataService
                    from datetime import date, timedelta
                    svc = MarketDataService()
                    for ticker in new_tickers:
                        if self.store.load_ohlcv(ticker).empty:
                            logger.info(f"[Discovery] Fetching OHLCV for new ticker {ticker}")
                            try:
                                df = svc.polygon.fetch_daily_bars(
                                    ticker,
                                    date.today() - timedelta(days=365),
                                    date.today(),
                                )
                                if not df.empty:
                                    self.store.save_ohlcv(ticker, df)
                                    logger.info(f"[Discovery] {ticker}: fetched {len(df)} bars — ready for signals")
                                else:
                                    logger.warning(f"[Discovery] {ticker}: Polygon returned no data")
                            except Exception as fetch_exc:
                                logger.warning(f"[Discovery] OHLCV fetch failed for {ticker}: {fetch_exc}")
                except Exception as exc:
                    logger.warning(f"[Discovery] Post-approval data fetch failed: {exc}")

            # Alert only when a stock is newly on the watchlist. A scan that
            # changed nothing is a log line: this job runs every 30 minutes, so
            # alerting either way sent ~19 "nothing happened" messages a day,
            # which is how a channel stops being read.
            if report.alert:
                from src.notifications import notify
                notify(
                    report.alert,
                    level=report.alert_level,
                    ticker=report.newly_watched[0] if len(report.newly_watched) == 1 else "",
                )

            if self.on_discovery:
                self.on_discovery(passed)

        except Exception as exc:
            logger.error(f"[Scheduler] discovery_scan failed: {exc}")

    def _record_watchlist_picks(self) -> None:
        """
        Record the comparison watchlist alongside the declined picks.

        These names (analysis.missed_trade_watchlist — PANW to start) are the
        owner's own, followed so the review can say how the bot did against
        stocks it was never going to buy. Recording one here does NOT approve,
        enable or size anything: the row carries source="watchlist", the
        scoring treats it as comparison only, and no part of the trading path
        reads this log.

        The near-miss log keeps one row per ticker per day, so calling this on
        every 30-minute cycle records the first price of the day and then
        refreshes nothing that matters.
        """
        try:
            names = list(getattr(getattr(self.config, "analysis", None),
                                 "missed_trade_watchlist", []) or [])
            if not names:
                return

            from src.monitoring.near_miss_log import NearMissLog, SOURCE_WATCHLIST

            log = NearMissLog()
            if not log.enabled:
                return

            for ticker in names:
                price = None
                try:
                    df = self.store.load_ohlcv(ticker)
                    if df is not None and not df.empty:
                        price = float(df["close"].iloc[-1])
                except Exception as exc:
                    logger.debug(f"[MissedTrades] No stored price for {ticker}: {exc}")

                # Recorded even without a price: the scoring reports it as
                # unmeasurable, which is the truth, rather than the row going
                # missing and the ticker looking like it was never followed.
                log.record(
                    ticker=ticker,
                    gate="watchlist",
                    source=SOURCE_WATCHLIST,
                    gate_detail="followed for comparison only — never traded",
                    price_at_pick=price,
                )
        except Exception as exc:
            logger.debug(f"[MissedTrades] Watchlist not recorded: {exc}")

    def job_missed_trade_review(self) -> None:
        """
        Score the picks the bot declined and send one short summary.

        Reads the near-miss log, fetches the price history each pick needs, and
        reports per gate how many of its blocked picks went on to rise. It
        places no orders, changes no config and touches no position — the whole
        job is reading and arithmetic.

        A price read that fails is reported as a failure. Nothing is estimated:
        a pick that cannot be measured is counted as unmeasured and named as
        such, because a stand-in figure here would read as a verdict on a gate.
        """
        logger.info("[Scheduler] Running missed_trade_review job")

        try:
            from src.monitoring.near_miss_log import NearMissLog
            from src.monitoring.missed_trades import (
                score_picks, summarise_by_gate, weekly_summary,
            )

            log = NearMissLog().load_all()
            if log.empty:
                logger.info("[MissedTrades] Nothing recorded yet — no review to run")
                return

            an_cfg = getattr(self.config, "analysis", None)
            if an_cfg is None:
                logger.warning("[MissedTrades] No analysis config — review skipped")
                return
            days   = int(getattr(an_cfg, "weekly_summary_days", 7))
            cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%d")
            recent = log[log["pick_date"] >= cutoff]
            if recent.empty:
                logger.info(f"[MissedTrades] No picks declined in the last {days} days")
                return

            failures: list[str] = []

            def prices_for(ticker: str):
                """Closes for one ticker, or None when the read failed."""
                try:
                    df = self.store.load_ohlcv(ticker)
                    if df is None or df.empty:
                        failures.append(f"{ticker}: no stored price history")
                        return None
                    frame = df.set_index("timestamp") if "timestamp" in df.columns else df
                    return frame["close"]
                except Exception as exc:
                    failures.append(f"{ticker}: {type(exc).__name__}: {exc}")
                    return None

            benchmark = prices_for(getattr(an_cfg, "benchmark", "SPY"))
            picks     = score_picks(recent, prices_for, benchmark)
            verdicts  = summarise_by_gate(picks, horizon=10)
            message   = weekly_summary(verdicts, picks)

            logger.info(f"[MissedTrades] {message}")
            if failures:
                # Say what could not be read, in the reader's own interest: a
                # quiet gap here looks exactly like a gate with nothing to report.
                detail = "; ".join(failures[:5])
                logger.warning(f"[MissedTrades] Price reads that failed: {detail}")
                message += f"\nCould not measure {len(failures)}: {detail}"

            from src.notifications import notify
            notify(message, level="info")

        except Exception as exc:
            logger.error(f"[Scheduler] missed_trade_review failed: {exc}")

    def job_recalibrate(self) -> None:
        """
        Quarterly recalibration: re-run backtests on fresh data and update
        ModelMonitor baselines.
        """
        logger.info("[Scheduler] Running recalibrate job")
        try:
            from lean.lean_bridge import LEANBridge
            bridge = LEANBridge()
            new_baselines: dict = {}

            for ticker in self.config.assets.stocks[:3]:   # use first 3 stocks as proxy
                df = self.store.load_ohlcv(ticker)
                if df.empty:
                    continue
                for strategy in ["momentum", "trend_following", "volatility_breakout"]:
                    try:
                        result = bridge.run_python_backtest(strategy, df, ticker)
                        if strategy not in new_baselines:
                            new_baselines[strategy] = []
                        new_baselines[strategy].append(result.win_rate)
                    except Exception as exc:
                        logger.warning(f"[Scheduler] Recalibration backtest failed "
                                       f"{strategy}/{ticker}: {exc}")

            # Average win-rates across tickers per strategy
            averaged = {s: float(pd.Series(v).mean())
                        for s, v in new_baselines.items() if v}
            if averaged:
                self.monitor.recalibrate(averaged)
                logger.info(f"[Scheduler] Recalibration complete: {averaged}")
            else:
                logger.warning("[Scheduler] Recalibration: no results — baselines unchanged")

        except Exception as exc:
            logger.error(f"[Scheduler] recalibrate job failed: {exc}")

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _build_portfolio_state(self) -> Optional[PortfolioState]:
        """
        Build a PortfolioState from live Alpaca data.
        Uses actual positions and account value — not the audit log — so ghost
        positions (filled on Alpaca but errored locally) are always counted.
        """
        try:
            from src.ingestion.alpaca_client import AlpacaClient
            alpaca = AlpacaClient()

            account   = alpaca.get_account()
            positions = alpaca.get_positions()

            total_value = account["portfolio_value"]
            cash        = account["cash"]

            # Real open position count and tickers from Alpaca
            open_count   = len(positions) if not positions.empty else 0
            held_tickers = list(positions["ticker"]) if not positions.empty and "ticker" in positions.columns else []

            # Load stored close prices for correlation checks
            price_data = {}
            for t in held_tickers:
                try:
                    t_df = self.store.load_ohlcv(t)
                    if not t_df.empty and "close" in t_df.columns:
                        price_data[t] = t_df["close"]
                except Exception:
                    pass

            # Crypto exposure: sum market value of BTC/SOL positions
            crypto_tickers = set(self.config.assets.crypto)
            if not positions.empty and "ticker" in positions.columns:
                crypto_rows = positions[positions["ticker"].isin(crypto_tickers)]
                crypto_exposure = float(crypto_rows["market_value"].sum()) if not crypto_rows.empty else 0.0
            else:
                crypto_exposure = 0.0

            # Daily P&L and true peak from Alpaca portfolio history
            daily_pnl_pct = 0.0
            peak_value = total_value
            try:
                peak_value = max(peak_value, self.engine.risk.peak_value_usd)
            except Exception:
                pass
            try:
                from alpaca.trading.requests import GetPortfolioHistoryRequest
                history = alpaca._trading_client.get_portfolio_history(
                    GetPortfolioHistoryRequest(period="1M", timeframe="1D")
                )
                if history and history.equity:
                    valid_equity = [e for e in history.equity if e and e > 0]
                    if valid_equity:
                        peak_value = max(valid_equity)
                if history and history.profit_loss_pct and len(history.profit_loss_pct) > 0:
                    daily_pnl_pct = float(history.profit_loss_pct[-1]) or 0.0
            except Exception as _hist_exc:
                logger.debug(f"[Scheduler] Could not fetch portfolio history for peak: {_hist_exc}")

            return PortfolioState(
                total_value_usd=total_value,
                cash_usd=cash,
                open_positions=open_count,
                held_tickers=held_tickers,
                crypto_exposure_usd=crypto_exposure,
                daily_pnl_pct=daily_pnl_pct,
                peak_value_usd=max(peak_value, total_value),
                price_data=price_data,
            )
        except Exception as exc:
            logger.error(
                f"[Scheduler] FAIL-CLOSED: Could not build portfolio state: {exc} — "
                f"trades BLOCKED this cycle"
            )
            return None
