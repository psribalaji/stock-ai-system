"""
alpaca_client.py — Alpaca Markets REST + WebSocket wrapper.
Used for: real-time price streaming, portfolio state, order execution.
Paper trading and live trading use the IDENTICAL API — only the base URL differs.
"""
from __future__ import annotations
import time
from datetime import date, datetime, timedelta
from typing import Optional, AsyncGenerator, Callable
import pandas as pd
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential

from src.secrets import Secrets
from src.config import get_config


class AlpacaClient:
    """
    Wraps alpaca-py for both data and trading operations.
    Automatically switches between paper and live endpoints
    based on config.yaml trading.mode setting.
    """

    PAPER_BASE_URL = "https://paper-api.alpaca.markets"
    LIVE_BASE_URL  = "https://api.alpaca.markets"

    def __init__(
        self,
        api_key: Optional[str] = None,
        secret_key: Optional[str] = None,
    ):
        self.config = get_config()
        self.api_key    = api_key    or Secrets.alpaca_api_key()
        self.secret_key = secret_key or Secrets.alpaca_secret_key()
        self.is_paper   = self.config.is_paper
        # Recorded for logs and diagnostics only: the endpoint is chosen by
        # paper= below, and ONE TradingClient serves every read and write in
        # this class. There is no second base URL and no second key, so two
        # reads from the same client cannot be answering for different accounts.
        self.base_url   = self.PAPER_BASE_URL if self.is_paper else self.LIVE_BASE_URL

        self._trading_client = None
        self._data_client    = None
        self._stream_client  = None

        self._init_clients()

        mode = "PAPER" if self.is_paper else "LIVE"
        logger.info(f"Alpaca client initialized — mode: {mode}")

    def _init_clients(self) -> None:
        try:
            from alpaca.trading.client import TradingClient
            from alpaca.data.historical import StockHistoricalDataClient
            from alpaca.data.live import StockDataStream

            self._trading_client = TradingClient(
                api_key=self.api_key,
                secret_key=self.secret_key,
                paper=self.is_paper,
            )
            self._data_client = StockHistoricalDataClient(
                api_key=self.api_key,
                secret_key=self.secret_key,
            )
            self._stream_client = StockDataStream(
                api_key=self.api_key,
                secret_key=self.secret_key,
            )
        except ImportError:
            raise ImportError("alpaca-py not installed. Run: pip install alpaca-py")

    # ── PORTFOLIO & ACCOUNT ──────────────────────────────────────

    def get_account(self) -> dict:
        """Get account details: cash, portfolio value, buying power."""
        account = self._trading_client.get_account()
        return {
            "portfolio_value": float(account.portfolio_value),
            "cash":            float(account.cash),
            "buying_power":    float(account.buying_power),
            "equity":          float(account.equity),
            # Yesterday's closing equity — the only way to say what today did.
            "last_equity":     float(account.last_equity or account.equity),
            "daytrade_count":  account.daytrade_count,
            "trading_blocked": account.trading_blocked,
        }

    # ── How these reads report themselves ────────────────────────
    #
    # get_account() and get_positions() either answer or raise. The two reads
    # below cannot: a dashboard asking "how much did I pay in" must stay up when
    # the broker will not say. So they return an empty frame instead — and an
    # empty frame on its own is a lie by omission, because "the broker records
    # nothing" and "the request never got through" look identical and need
    # different words on screen. Every frame therefore carries:
    #   status "ok"    — rows, and they are in the frame
    #   status "empty" — the broker answered, and there is nothing to report
    #   status "error" — the request failed; reason holds the API's own message
    # pandas keeps .attrs through copies and pickling, which is how these travel
    # through the dashboard's cache.

    @staticmethod
    def _marked(
        frame: pd.DataFrame, status: str, reason: Optional[str] = None
    ) -> pd.DataFrame:
        """Attach a read status (and any failure reason) to a result frame."""
        frame.attrs["status"] = status
        frame.attrs["reason"] = (str(reason)[:200] if reason else None)
        return frame

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8))
    def get_portfolio_history(
        self,
        period: Optional[str] = "1M",
        timeframe: str = "1D",
        start: Optional[date] = None,
        end: Optional[date] = None,
    ) -> pd.DataFrame:
        """
        Account equity over time, as the broker recorded it.

        When no start date is given the request goes out as a period ("all",
        "1M"). Some accounts answer that with nothing, so a period that comes
        back empty is asked again as an explicit date range — the same question
        in the shape the API is happiest with. One retry, then it gives up.

        Args:
            period:    Alpaca period string ("1D", "1W", "1M", "3M", "1A", "all").
                       Ignored when start is given.
            timeframe: Bar size ("1Min", "5Min", "15Min", "1H", "1D").
            start:     First day to report, for a custom window.
            end:       Last day to report; defaults to today when start is given.

        Returns:
            DataFrame with date, equity and profit_loss, oldest first, with the
            broker's empty days dropped, marked with a read status (see above).
            Empty when the call fails — the caller shows no chart rather than a
            wrong one.
        """
        try:
            rows = self._portfolio_history_rows(period, timeframe, start, end)
            if not rows and start is None:
                # Same question, asked as a date range instead of a period.
                rows = self._portfolio_history_rows(
                    None, timeframe, self._EARLIEST_HISTORY_START, date.today()
                )
            if not rows:
                return self._marked(pd.DataFrame(), "empty")
            frame = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
            return self._marked(frame, "ok")
        except Exception as e:
            logger.warning(f"Could not fetch portfolio history: {e}")
            return self._marked(pd.DataFrame(), "error", e)

    # Far enough back to cover any account this system has ever traded. Used
    # only for the date-range retry above, where a start date is required.
    _EARLIEST_HISTORY_START = date(2015, 1, 1)

    def _portfolio_history_rows(
        self,
        period: Optional[str],
        timeframe: str,
        start: Optional[date],
        end: Optional[date],
    ) -> list[dict]:
        """One portfolio-history request, as plain rows. Raises on failure."""
        from alpaca.trading.requests import GetPortfolioHistoryRequest

        if start is not None:
            request = GetPortfolioHistoryRequest(
                start=start, end=end or date.today(), timeframe=timeframe,
            )
        else:
            request = GetPortfolioHistoryRequest(period=period, timeframe=timeframe)

        history = self._trading_client.get_portfolio_history(request)
        stamps = list(getattr(history, "timestamp", None) or [])
        equity = list(getattr(history, "equity", None) or [])
        if not stamps or not equity:
            return []

        profit = list(getattr(history, "profit_loss", None) or [None] * len(stamps))
        rows = []
        for i, stamp in enumerate(stamps):
            value = equity[i] if i < len(equity) else None
            if not value:  # the broker reports empty days as 0 or None
                continue
            rows.append({
                "date": datetime.fromtimestamp(stamp).date(),
                "equity": float(value),
                "profit_loss": float(profit[i] or 0.0) if i < len(profit) else 0.0,
            })
        return rows

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8))
    def get_funding_history(self, max_pages: int = 10) -> pd.DataFrame:
        """
        Cash paid into and taken out of the account.

        Needed to answer "how much of this is mine and how much did the system
        make": account equity alone cannot tell the two apart. alpaca-py has no
        model for the activities endpoint, so this calls it directly. Read-only.

        The types are asked for in one request. When that comes back with
        nothing, each type is asked for again on its own path — the same
        question in the other shape the API accepts — before the account is
        reported as never funded.

        Args:
            max_pages: Page limit, so a long history cannot loop forever.

        Returns:
            DataFrame with date, activity_type, net_amount (positive in, negative
            out) and description, oldest first, marked with a read status (see
            above). Empty when the account has never been funded or the call
            fails, and the status says which.
        """
        try:
            rows = self._activity_rows("/account/activities", max_pages,
                                       {"activity_types": ",".join(self.FUNDING_TYPES)})
            if not rows:
                for kind in self.FUNDING_TYPES:
                    rows.extend(
                        self._activity_rows(f"/account/activities/{kind}", max_pages)
                    )
        except Exception as e:
            # "The broker refused the request" and "this account has no
            # deposits" are different answers, and the dashboard says different
            # things about them — so the reason travels with the result. The
            # text is the API's own message; it carries no credentials.
            logger.warning(f"Could not fetch funding history: {e}")
            return self._marked(pd.DataFrame(), "error", e)

        if not rows:
            return self._marked(pd.DataFrame(), "empty")

        frame = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
        return self._marked(frame, "ok")

    # CSD/CSW are cash deposits and withdrawals; JNLC is a cash journal, which
    # is how some accounts are funded.
    FUNDING_TYPES = ("CSD", "CSW", "JNLC")

    def _activity_rows(
        self, path: str, max_pages: int, extra: Optional[dict] = None,
    ) -> list[dict]:
        """One activities endpoint, paged to the end. Raises on failure."""
        rows: list[dict] = []
        page_token: Optional[str] = None

        for _ in range(max_pages):
            params: dict = {"page_size": 100, **(extra or {})}
            if page_token:
                params["page_token"] = page_token
            page = self._trading_client.get(path, params)
            if not page:
                break
            for item in page:
                rows.append({
                    "date": str(item.get("date") or "")[:10],
                    "activity_type": item.get("activity_type", ""),
                    "net_amount": float(item.get("net_amount") or 0.0),
                    "description": item.get("description", "") or "",
                })
            if len(page) < 100:
                break
            page_token = page[-1].get("id")
            if not page_token:
                break
        return rows

    def get_positions(self) -> pd.DataFrame:
        """Get all open positions as a DataFrame."""
        positions = self._trading_client.get_all_positions()
        if not positions:
            return pd.DataFrame()

        records = []
        for p in positions:
            records.append({
                "ticker":          p.symbol,
                "qty":             float(p.qty),
                "avg_entry_price": float(p.avg_entry_price),
                "current_price":   float(p.current_price),
                "market_value":    float(p.market_value),
                "unrealized_pl":   float(p.unrealized_pl),
                "unrealized_plpc": float(p.unrealized_plpc),
                "side":            p.side,
            })
        return pd.DataFrame(records)

    # ── HISTORICAL DATA (recent bars only — use Polygon for backtesting) ──

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8))
    def get_recent_bars(
        self,
        ticker: str,
        days: int = 60,
    ) -> pd.DataFrame:
        """
        Fetch recent daily bars from Alpaca.
        Use this for live signal computation, NOT for backtesting.
        For backtesting, always use PolygonClient.
        """
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame

        start = datetime.now() - timedelta(days=days)
        request = StockBarsRequest(
            symbol_or_symbols=ticker,
            timeframe=TimeFrame.Day,
            start=start,
            feed=self.config.data.alpaca_feed,
        )
        bars = self._data_client.get_stock_bars(request)
        if not bars or ticker not in bars.data:
            return pd.DataFrame()

        records = [
            {
                "timestamp": bar.timestamp,
                "open":      bar.open,
                "high":      bar.high,
                "low":       bar.low,
                "close":     bar.close,
                "volume":    bar.volume,
                "vwap":      bar.vwap,
                "ticker":    ticker,
                "source":    "alpaca",
            }
            for bar in bars.data[ticker]
        ]
        return pd.DataFrame(records)

    def get_daily_bars_multi(
        self,
        tickers: list[str],
        days: int = 400,
        chunk_size: int = 100,
        pause_s: float = 0.2,
    ) -> dict[str, pd.DataFrame]:
        """
        Fetch daily bars for many tickers using Alpaca's multi-symbol endpoint.

        One request covers up to chunk_size symbols, which is what makes a
        several-hundred-ticker scan affordable: fetching them one at a time
        would be hundreds of requests.

        Args:
            tickers:    Symbols to fetch.
            days:       Calendar days of history to request.
            chunk_size: Symbols per request.
            pause_s:    Pause between chunks, to stay well inside the rate limit.

        Returns:
            Dict of ticker → DataFrame (oldest row first, columns as
            get_recent_bars). Tickers with no data are omitted rather than
            returned empty, so callers can tell "no data" from "no bars".
        """
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame

        symbols = [t.upper() for t in dict.fromkeys(tickers) if t]
        if not symbols:
            return {}

        start = datetime.now() - timedelta(days=days)
        out: dict[str, pd.DataFrame] = {}

        for i in range(0, len(symbols), max(1, chunk_size)):
            chunk = symbols[i:i + max(1, chunk_size)]
            try:
                request = StockBarsRequest(
                    symbol_or_symbols=chunk,
                    timeframe=TimeFrame.Day,
                    start=start,
                    feed=self.config.data.alpaca_feed,
                )
                bars = self._data_client.get_stock_bars(request)
            except Exception as e:
                logger.warning(f"[Alpaca] Multi-bar fetch failed for a chunk of "
                               f"{len(chunk)}: {e}")
                continue

            data = getattr(bars, "data", None) or {}
            for symbol, rows in data.items():
                if not rows:
                    continue
                out[symbol] = pd.DataFrame([
                    {
                        "timestamp": bar.timestamp,
                        "open":      bar.open,
                        "high":      bar.high,
                        "low":       bar.low,
                        "close":     bar.close,
                        "volume":    bar.volume,
                        "vwap":      bar.vwap,
                        "ticker":    symbol,
                        "source":    "alpaca",
                    }
                    for bar in rows
                ])

            if i + chunk_size < len(symbols) and pause_s > 0:
                time.sleep(pause_s)

        logger.info(f"[Alpaca] Fetched bars for {len(out)}/{len(symbols)} tickers")
        return out

    def get_latest_price(self, ticker: str) -> Optional[float]:
        """Get the latest trade price for a ticker."""
        try:
            from alpaca.data.requests import StockLatestTradeRequest
            req = StockLatestTradeRequest(symbol_or_symbols=ticker)
            trade = self._data_client.get_stock_latest_trade(req)
            return float(trade[ticker].price) if ticker in trade else None
        except Exception as e:
            logger.warning(f"Could not fetch latest price for {ticker}: {e}")
            return None

    @retry(stop=stop_after_attempt(2), wait=wait_exponential(min=1, max=4))
    def get_market_calendar(self, start, end) -> list:
        """
        Fetch the venue's trading calendar for a range of days.

        Asks the exchange when it is open rather than assuming weekdays from
        9:30 to 16:00 — holidays and early closes are the venue's to declare.
        Errors are raised, not swallowed: the caller must be able to tell "shut"
        from "could not be read", and a guessed trading day places real orders.

        Args:
            start: First day to ask about (date).
            end: Last day to ask about (date).

        Returns:
            The calendar entries in the range, each carrying date, open and
            close. A day with no entry is a day with no session.
        """
        from alpaca.trading.requests import GetCalendarRequest

        entries = self._trading_client.get_calendar(
            filters=GetCalendarRequest(start=start, end=end)
        )
        return list(entries or [])

    # ── ORDER EXECUTION ──────────────────────────────────────────

    @retry(stop=stop_after_attempt(2), wait=wait_exponential(min=1, max=4))
    def _submit_market_order_only(self, ticker: str, qty: float, side: str):
        """Submit just the market order with retry."""
        from alpaca.trading.requests import MarketOrderRequest
        from alpaca.trading.enums import OrderSide, TimeInForce

        order_side = OrderSide.BUY if side.lower() == "buy" else OrderSide.SELL
        order_data = MarketOrderRequest(
            symbol=ticker,
            qty=qty,
            side=order_side,
            time_in_force=TimeInForce.DAY,
        )
        return self._trading_client.submit_order(order_data)

    def submit_market_order(
        self,
        ticker: str,
        qty: float,
        side: str,
        stop_loss_price: Optional[float] = None,
    ) -> dict:
        """
        Submit a market order with optional stop loss.

        Args:
            ticker:          Stock symbol
            qty:             Number of shares (fractional supported)
            side:            "buy" or "sell"
            stop_loss_price: If provided, attaches a stop loss order after the buy fills

        Returns:
            Order details dict
        """
        # Market order is retried independently — stop loss failure won't re-trigger it
        order = self._submit_market_order_only(ticker, qty, side)
        logger.info(
            f"Order submitted: {side.upper()} {qty} {ticker} "
            f"| ID: {order.id} | Mode: {'PAPER' if self.is_paper else 'LIVE'}"
        )

        result = {
            "order_id":  str(order.id),
            "ticker":    ticker,
            "side":      side,
            "qty":       qty,
            "status":    str(order.status),
            "submitted_at": str(order.submitted_at),
            "paper":     self.is_paper,
        }

        # Attach stop loss separately — failure here won't retry the market order
        if stop_loss_price and side.lower() == "buy":
            try:
                self._attach_stop_loss(ticker, qty, stop_loss_price)
                result["stop_loss_price"] = stop_loss_price
            except Exception as exc:
                # Alpaca rejects fractional GTC stop orders (error 42210000).
                # Do NOT close the position — the in-memory trailing stop (checked
                # every 5 min by job_position_check) provides equivalent protection.
                # Closing immediately just burns the spread on every fractional trade.
                logger.warning(
                    f"[AlpacaClient] Stop loss order rejected for {ticker} "
                    f"(qty={qty}, stop=${stop_loss_price:.2f}) — likely fractional GTC "
                    f"not supported. Position protected by in-memory trailing stop. "
                    f"Reason: {exc}"
                )
                result["stop_loss_price"] = stop_loss_price  # still tracked in memory

        return result

    def _attach_stop_loss(self, ticker: str, qty: float, stop_price: float) -> None:
        """Submit a stop loss order after a buy."""
        from alpaca.trading.requests import StopOrderRequest
        from alpaca.trading.enums import OrderSide, TimeInForce

        stop_order = StopOrderRequest(
            symbol=ticker,
            qty=qty,
            side=OrderSide.SELL,
            time_in_force=TimeInForce.GTC,  # Good till cancelled
            stop_price=round(stop_price, 2),
        )
        self._trading_client.submit_order(stop_order)
        logger.info(f"Stop loss attached: {ticker} @ ${stop_price:.2f}")

    def wait_for_fill(
        self, order_id: str, timeout_s: float = 15.0, poll_s: float = 1.0
    ) -> Optional[float]:
        """
        Wait for a submitted order to fill and return its average fill price.

        Used before recording any exit: a SELL that Alpaca accepted but has not
        filled (or that was rejected/cancelled) must not be written to the audit
        log as a closed trade.

        Args:
            order_id:  Alpaca order ID returned by submit_market_order.
            timeout_s: Maximum seconds to wait for a fill.
            poll_s:    Seconds between status polls.

        Returns:
            Average fill price if the order filled, otherwise None.
        """
        import time as _time

        if not order_id:
            return None
        terminal_bad = {"canceled", "cancelled", "expired", "rejected", "suspended"}
        deadline = _time.monotonic() + timeout_s
        while True:
            try:
                order = self._trading_client.get_order_by_id(order_id)
            except Exception as exc:
                logger.warning(f"[AlpacaClient] wait_for_fill lookup failed for {order_id}: {exc}")
                order = None
            if order is not None:
                status = str(getattr(order, "status", "")).lower()
                if "filled" in status and "partially" not in status:
                    if order.filled_avg_price is not None:
                        return float(order.filled_avg_price)
                if any(bad in status for bad in terminal_bad):
                    logger.error(f"[AlpacaClient] Order {order_id} ended as {status} — no fill")
                    return None
            if _time.monotonic() >= deadline:
                logger.error(f"[AlpacaClient] Order {order_id} not filled within {timeout_s:.0f}s")
                return None
            _time.sleep(poll_s)

    def get_last_filled_sell(
        self, ticker: str, after: Optional["datetime"] = None
    ) -> Optional[float]:
        """
        Return the fill price of the most recently filled SELL order for ticker.

        Looks back up to 14 days. Returns None if nothing found.

        Args:
            ticker: Symbol to look up.
            after:  If given, only consider SELL fills whose fill time is strictly
                    after this timestamp. This prevents a stale SELL from a prior
                    round-trip from being mistaken for the exit of a still-open
                    position (the root cause of spurious ``broker_closed`` exits).
        """
        from alpaca.trading.requests import GetOrdersRequest
        from alpaca.trading.enums import QueryOrderStatus
        import datetime as _dt

        try:
            lookback_start = _dt.datetime.now(_dt.timezone.utc) - _dt.timedelta(days=14)
            # Never look back before the entry — the exit must post-date it.
            query_after = max(lookback_start, after) if after else lookback_start
            req = GetOrdersRequest(
                status=QueryOrderStatus.CLOSED,
                symbols=[ticker],
                after=query_after,
                limit=20,
            )
            orders = self._trading_client.get_orders(filter=req)
            filled_sells = [
                o for o in orders
                if str(o.side).upper() in ("SELL", "ORDERSIDE.SELL")
                and o.filled_avg_price is not None
            ]
            if after is not None:
                filled_sells = [
                    o for o in filled_sells
                    if (o.filled_at or o.created_at) is not None
                    and (o.filled_at or o.created_at) > after
                ]
            if filled_sells:
                filled_sells.sort(key=lambda o: o.filled_at or o.created_at, reverse=True)
                return float(filled_sells[0].filled_avg_price)
        except Exception as exc:
            logger.warning(f"[AlpacaClient] Could not fetch last filled sell for {ticker}: {exc}")
        return None

    def cancel_all_orders(self) -> None:
        """Cancel all open orders. Used by kill switch."""
        self._trading_client.cancel_orders()
        logger.warning("All open orders cancelled")

    def close_all_positions(self) -> None:
        """
        Emergency close all positions.
        ONLY called by kill switch — use with extreme caution.
        """
        logger.critical("KILL SWITCH ACTIVATED — closing all positions")
        self._trading_client.close_all_positions(cancel_orders=True)

    # ── REAL-TIME STREAMING ──────────────────────────────────────

    async def stream_bars(
        self,
        tickers: list[str],
        on_bar: Callable,
    ) -> None:
        """
        Stream real-time minute bars via WebSocket.

        Args:
            tickers: List of symbols to stream
            on_bar:  Async callback called with each new bar
        """
        logger.info(f"Starting real-time stream for: {tickers}")

        @self._stream_client.handler
        async def handle_bar(bar):
            await on_bar({
                "ticker":    bar.symbol,
                "timestamp": bar.timestamp,
                "open":      bar.open,
                "high":      bar.high,
                "low":       bar.low,
                "close":     bar.close,
                "volume":    bar.volume,
                "vwap":      bar.vwap,
            })

        self._stream_client.subscribe_bars(handle_bar, *tickers)
        await self._stream_client._run_forever()

    # ── VALIDATION ───────────────────────────────────────────────

    def validate_connection(self) -> bool:
        """Check Alpaca API connection is working."""
        try:
            account = self.get_account()
            mode = "PAPER" if self.is_paper else "LIVE"
            logger.info(
                f"Alpaca connection OK ({mode}) — "
                f"Portfolio: ${account['portfolio_value']:,.2f}"
            )
            return True
        except Exception as e:
            logger.error(f"Alpaca connection failed: {e}")
            return False
