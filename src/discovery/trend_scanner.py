"""
discovery/trend_scanner.py — Surfaces tickers not already in the configured
asset universe.

Sources, highest-weighted first (see DiscoveryConfig.source_weights):
  earnings — recent EPS beats, optionally confirmed by an improving analyst
             recommendation mix (Finnhub). Off by default.
  strength — near a 52-week high on above-average volume and outperforming the
             benchmark over ~3 and ~6 months, computed from stored OHLCV with
             no API calls. Off by default.
  news     — ticker mention velocity in Finnhub market news.
  movers   — today's top % gainers (Alpaca screener).
  reddit   — mention spikes via ApeWisdom. Deliberately the lowest weight: a
             small extra signal, not a reason to buy.

Everything surfaced here still goes through StockScreener, the confidence gate
and every RiskManager rule before it can become an order.
"""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Optional

from loguru import logger

from src.config import get_config


# ── Price-strength windows, in trading bars ────────────────────────────────
_STRENGTH_52W_BARS  = 252   # ~52 weeks
_STRENGTH_6M_BARS   = 126   # ~6 months
_STRENGTH_3M_BARS   = 63    # ~3 months
_STRENGTH_VOL_BARS  = 50    # volume average window
_STRENGTH_MIN_BARS  = _STRENGTH_6M_BARS + 1   # need a full 6m lookback to score


# ── Blocklist for Reddit — common English words that look like tickers ──────
_REDDIT_BLOCKLIST: set[str] = {
    # Common English words (BE/ON/ET/GO/IT/OR removed — real tickers)
    "AT", "DO", "IF", "IN", "IS", "ME", "MY", "NO", "OF",
    "SO", "TO", "UP", "US", "WE", "AN", "AS",
    "ARE", "FOR", "THE", "CAN", "BIG", "ALL", "NEW", "NOW", "WHO", "HOW",
    "WHY", "GET", "SET", "GOOD", "REAL", "COST", "MOVE", "HIGH", "FULL",
    "OPEN", "JUST", "LAST", "NEXT", "ALSO", "THEN", "WELL", "BACK", "INTO",
    "OVER", "FROM", "WITH", "THIS", "THAT", "THEY", "WHEN", "WILL", "MORE",
    "BEEN", "HAVE", "SAID", "SAYS", "AFTER", "ABOUT", "THEIR", "WHICH",
    "WOULD", "COULD", "SHOULD", "THERE", "THESE", "THOSE",
    # Finance / trading terms
    "USD", "ETF", "CEO", "CFO", "CTO", "COO", "IPO", "FDA", "SEC", "GDP",
    "IMO", "LOL", "EPS", "YOY", "QOQ", "ATH", "FUD", "YOLO", "FOMO",
    "HODL", "BTFD", "PUTS", "CALL", "CALLS", "BULL", "BEAR", "LONG", "SHORT",
    "BUY", "SELL", "HOLD", "PLAY", "MOON", "DUMP", "PUMP", "LOSS", "GAIN",
    "CASH", "DEBT", "RISK", "SAFE", "RATE", "BOND", "FUND", "BANK", "LOAN",
    "RATE", "FOMC", "FED", "BOJ", "ECB", "IMF", "REPO", "LIBOR", "SOFR",
    # Geopolitical / news organisations
    "NATO", "IRAN", "IRAQ", "ISIS", "ISIL", "OPEC", "SWIFT", "BRICS",
    "EU", "UK", "UN", "US", "UAE", "WHO", "WTO", "IMF", "IAEA",
    "ML", "PR", "IR",  # AI/IT/HR removed — real tickers (C3.ai, Gartner, Healthcare Realty)
    "INC", "LLC", "LTD", "CORP", "PLC", "ETF", "REIT",
    # Common news words that appear in caps
    "BREAKING", "UPDATE", "REPORT", "ALERT", "NEWS", "LIVE", "WATCH",
    "SAYS", "TOLD", "WARN", "PLAN", "DEAL", "TALK", "MEET", "CALL",
    # Press release / wire boilerplate
    "FORM", "GLOBE", "WIRE", "RELEASE", "PRESS", "MEDIA", "GROUP", "PLC",
    "CORP", "HOLD", "GLOBAL", "TRUST", "FUND", "REIT", "NYSE", "NASDAQ",
    "CNBC", "MSNBC", "WSJ", "FT", "EUR", "GBP", "JPY", "CNY",
    "NYC", "CEO", "DOJ", "FTC", "CFTC", "FINRA", "PCAOB",
    "LNG", "EPT", "RI", "TV", "HRX", "HDFC",  # ET removed — real ticker (Energy Transfer)
    # File formats / tech abbreviations common on Reddit
    "CSV", "API", "SQL", "JSON", "XML", "PDF", "SaaS", "AWS", "GCP", "SAAS",
    "IPO", "EPS", "ROI", "ROE", "DCF", "TTM", "YTD", "QTD", "MOM",
}

def _is_non_common_share(symbol: str) -> bool:
    """
    True for symbols that aren't plain common stock: anything with a '.', '/'
    or digit, and 5-letter Nasdaq symbols whose 5th letter marks a warrant (W),
    right (R) or unit (U) — e.g. FVNNU, BIAFW, IRHOR. These dominate the daily
    top-gainers list but fail screening and waste rate-limited API calls.
    """
    if not symbol or not symbol.isalpha():
        return True
    return len(symbol) == 5 and symbol[-1] in "WRU"


_TICKER_PATTERN     = re.compile(r'\$([A-Z]{1,5})\b')
_REDDIT_TICKER_PAT  = re.compile(r'\b([A-Z]{2,5})\b')


@dataclass
class TrendingTicker:
    """A ticker surfaced by the trend scanner."""
    ticker:        str
    company_name:  str
    sector:        str
    mention_count: int
    mention_spike: float         # ratio vs 30d average (e.g. 5.2 = 5.2x normal)
    avg_sentiment: float         # -1.0 to +1.0
    sources:       list[str]
    first_seen:    datetime
    price:         float         # latest price from Polygon
    market_cap:    float         # from Polygon
    # Ranking score: mention_spike weighted by source (see DiscoveryConfig.source_weights).
    # Set by TrendScanner.scan(); 0.0 when a ticker is built outside that path.
    discovery_score: float = 0.0


class TrendScanner:
    """
    Scans news (Finnhub) and Reddit for trending tickers that are NOT
    already in the configured asset universe.
    """

    def __init__(self) -> None:
        self.config = get_config()

    # ── Public API ────────────────────────────────────────────────────────────

    def scan(self) -> list[TrendingTicker]:
        """
        Calls all sub-scanners, deduplicates by ticker, ranks by mention_spike,
        filters out tickers already in the universe, returns top N candidates.

        Returns:
            List of TrendingTicker sorted by mention_spike descending.
        """
        existing = set(
            self.config.assets.all_tradeable + self.config.assets.watchlist
        )

        disc = getattr(self.config, "discovery", None)

        news_results   = self._scan_news_velocity()
        reddit_results = self._scan_apewisdom()
        movers_results = self._scan_market_movers()

        # Fundamental / price-based sources, each behind its own config flag so
        # they can be enabled one at a time on a live account.
        earnings_results: list[TrendingTicker] = []
        if getattr(disc, "earnings_scanner_enabled", False):
            earnings_results = self._scan_earnings_momentum()
        else:
            logger.debug("[TrendScanner] Earnings scanner disabled")

        strength_results: list[TrendingTicker] = []
        if getattr(disc, "price_strength_enabled", False):
            strength_results = self._scan_price_strength()
        else:
            logger.debug("[TrendScanner] Price strength scanner disabled")

        # Merge: deduplicate by ticker, aggregate across sources
        merged: dict[str, TrendingTicker] = {}

        all_results = (
            earnings_results + strength_results
            + news_results + movers_results + reddit_results
        )
        for tt in all_results:
            if tt.ticker in existing:
                continue
            if tt.ticker in merged:
                existing_tt = merged[tt.ticker]
                # Combine sources, sum mentions, average sentiment, take max spike
                combined_sources = list(set(existing_tt.sources + tt.sources))
                merged[tt.ticker] = TrendingTicker(
                    ticker        = tt.ticker,
                    company_name  = existing_tt.company_name if existing_tt.company_name != "Unknown" else tt.company_name,
                    sector        = existing_tt.sector if existing_tt.sector != "Unknown" else tt.sector,
                    mention_count = existing_tt.mention_count + tt.mention_count,
                    mention_spike = max(existing_tt.mention_spike, tt.mention_spike),
                    avg_sentiment = (existing_tt.avg_sentiment + tt.avg_sentiment) / 2,
                    sources       = combined_sources,
                    first_seen    = min(existing_tt.first_seen, tt.first_seen),
                    price         = tt.price if tt.price > 0 else existing_tt.price,
                    market_cap    = tt.market_cap if tt.market_cap > 0 else existing_tt.market_cap,
                )
            else:
                merged[tt.ticker] = tt

        # Score each candidate by its raw signal weighted by source, so that a
        # Reddit-only mention ranks below an earnings beat or a confirmed
        # strength breakout of the same raw magnitude.
        for tt in merged.values():
            tt.discovery_score = round(tt.mention_spike * self._source_weight(tt.sources), 3)

        max_candidates = getattr(getattr(self.config, "discovery", None), "max_candidates", 20)
        ranked = sorted(
            merged.values(),
            key=lambda x: (x.discovery_score, x.mention_spike),
            reverse=True,
        )
        return ranked[:max_candidates]

    def _source_weight(self, sources: list[str]) -> float:
        """
        Ranking weight for a candidate, taken from its highest-weighted source.

        A ticker found by several scanners is ranked on its strongest evidence,
        so adding a Reddit mention can never drag a fundamental signal down.

        Args:
            sources: Source tags on the candidate, e.g. ["earnings", "reddit"].

        Returns:
            Weight multiplier; 1.0 when no source is configured.
        """
        weights = getattr(getattr(self.config, "discovery", None), "source_weights", None) or {}
        if not sources:
            return 1.0
        return max(float(weights.get(s, 1.0)) for s in sources)

    # ── Sub-scanners ──────────────────────────────────────────────────────────

    def _scan_earnings_momentum(self) -> list[TrendingTicker]:
        """
        Surface tickers that recently beat EPS estimates, via Finnhub.

        Companies that beat estimates — especially when analysts then revise
        upward — tend to drift up for weeks afterwards, which is a slower and
        more durable signal than same-day price or chatter spikes.

        Rate limits: one earnings_calendar call covers the whole window, then at
        most ``earnings_max_enrich_calls`` recommendation_trends calls (one per
        candidate, best surprises first) to check whether the analyst mix is
        improving. Enrichment failures are non-fatal.

        Returns:
            List of TrendingTicker tagged ["earnings"], or [] on failure.
        """
        try:
            import time as _time

            import finnhub

            from src.secrets import Secrets

            disc         = getattr(self.config, "discovery", None)
            lookback     = int(getattr(disc, "earnings_lookback_days", 7))
            min_surprise = float(getattr(disc, "earnings_min_surprise_pct", 5.0))
            max_enrich   = int(getattr(disc, "earnings_max_enrich_calls", 10))
            spike_cap    = float(getattr(disc, "earnings_spike_cap", 50.0))

            client = finnhub.Client(api_key=Secrets.finnhub_api_key())

            now  = datetime.now(timezone.utc)
            to   = now.date()
            frm  = (now - timedelta(days=lookback)).date()

            payload = client.earnings_calendar(
                _from=frm.isoformat(), to=to.isoformat(), symbol=""
            ) or {}
            rows = payload.get("earningsCalendar") or []
            if not rows:
                logger.info("[TrendScanner] Earnings scan: no reports in window")
                return []

            existing = set(self.config.assets.all_tradeable + self.config.assets.watchlist)

            # Rank by surprise size before enriching, so the capped number of
            # follow-up calls is spent on the strongest beats.
            beats: list[tuple[float, str]] = []
            for row in rows:
                symbol = (row.get("symbol") or "").upper()
                if not symbol or symbol in existing or _is_non_common_share(symbol):
                    continue
                actual   = row.get("epsActual")
                estimate = row.get("epsEstimate")
                if actual is None or estimate is None:
                    continue  # not reported yet, or no estimate to compare against
                try:
                    actual   = float(actual)
                    estimate = float(estimate)
                except (TypeError, ValueError):
                    continue
                if estimate == 0:
                    continue  # surprise % is undefined against a zero estimate
                surprise_pct = (actual - estimate) / abs(estimate) * 100.0
                if surprise_pct < min_surprise:
                    continue
                beats.append((surprise_pct, symbol))

            if not beats:
                logger.info("[TrendScanner] Earnings scan: no beats above threshold")
                return []

            beats.sort(reverse=True)
            # One row per ticker — a symbol can appear twice if Finnhub lists
            # both a confirmed and a revised entry in the window.
            seen: set[str] = set()
            unique_beats = []
            for surprise_pct, symbol in beats:
                if symbol in seen:
                    continue
                seen.add(symbol)
                unique_beats.append((surprise_pct, symbol))

            results: list[TrendingTicker] = []
            for idx, (surprise_pct, symbol) in enumerate(unique_beats):
                sentiment = 0.5  # a beat alone is mildly positive
                if idx < max_enrich:
                    if idx:
                        _time.sleep(1.1)  # stay under the free-tier per-minute cap
                    if self._analyst_mix_improving(client, symbol):
                        sentiment = 1.0

                company_name, sector = self._get_sector_and_name(symbol)
                price, market_cap    = self._get_price_and_market_cap(symbol)

                results.append(TrendingTicker(
                    ticker        = symbol,
                    company_name  = company_name,
                    sector        = sector,
                    mention_count = 1,
                    # Rank by surprise size, capped so one outlier cannot dominate.
                    mention_spike = round(min(surprise_pct, spike_cap), 2),
                    avg_sentiment = sentiment,
                    sources       = ["earnings"],
                    first_seen    = now,
                    price         = price,
                    market_cap    = market_cap,
                ))

            logger.info(
                f"[TrendScanner] Earnings scan: {len(results)} tickers beat estimates "
                f"by >= {min_surprise}% in the last {lookback}d"
            )
            return results

        except Exception as e:
            logger.warning(f"[TrendScanner] _scan_earnings_momentum failed: {e}")
            return []

    @staticmethod
    def _analyst_mix_improving(client, symbol: str) -> bool:
        """
        True when the latest analyst recommendation mix is better than the prior
        period — more strong-buy/buy, or fewer sell/strong-sell.

        Args:
            client: Finnhub client.
            symbol: Stock symbol.

        Returns:
            False on any failure, so enrichment never blocks a candidate.
        """
        try:
            trends = client.recommendation_trends(symbol) or []
            if len(trends) < 2:
                return False
            latest, prior = trends[0], trends[1]   # Finnhub returns newest first

            def _bull(t: dict) -> int:
                return int(t.get("strongBuy", 0) or 0) + int(t.get("buy", 0) or 0)

            def _bear(t: dict) -> int:
                return int(t.get("strongSell", 0) or 0) + int(t.get("sell", 0) or 0)

            return _bull(latest) > _bull(prior) or _bear(latest) < _bear(prior)
        except Exception as e:
            logger.debug(f"[TrendScanner] Recommendation trends failed for {symbol}: {e}")
            return False

    def _scan_price_strength(self) -> list[TrendingTicker]:
        """
        Surface tickers near a 52-week high, on above-average volume, that are
        also outperforming the benchmark over roughly 3 and 6 months.

        Computed entirely from OHLCV already in the Parquet store — no API calls
        and no rate-limit cost. The trade-off is reach: it can only see tickers
        whose history is already stored, so in practice it re-surfaces names
        found earlier (including ones since expired or ignored) rather than
        finding brand-new symbols. The news and movers scanners remain the way
        new symbols enter.

        Returns:
            List of TrendingTicker tagged ["strength"], or [] on failure.
        """
        try:
            from src.ingestion.storage import ParquetStore

            disc          = getattr(self.config, "discovery", None)
            benchmark     = str(getattr(disc, "price_strength_benchmark", "SPY") or "SPY").upper()
            pct_of_high   = float(getattr(disc, "price_strength_pct_of_52w_high", 0.95))
            min_vol_ratio = float(getattr(disc, "price_strength_min_volume_ratio", 1.2))
            min_rel_3m    = float(getattr(disc, "price_strength_min_rel_3m", 0.05))
            min_rel_6m    = float(getattr(disc, "price_strength_min_rel_6m", 0.10))

            store   = ParquetStore(self.config.data.storage_path)
            raw_dir = Path(self.config.data.storage_path) / "raw"
            if not raw_dir.exists():
                logger.debug("[TrendScanner] Price strength: no raw OHLCV directory")
                return []

            bench_df = store.load_ohlcv(benchmark)
            if bench_df.empty or len(bench_df) < _STRENGTH_MIN_BARS:
                logger.warning(
                    f"[TrendScanner] Price strength: benchmark {benchmark} has too little "
                    f"history ({len(bench_df)} bars) — skipping scan"
                )
                return []
            bench_close = bench_df["close"].astype(float).reset_index(drop=True)

            existing = set(self.config.assets.all_tradeable + self.config.assets.watchlist)
            now      = datetime.now(timezone.utc)
            results: list[TrendingTicker] = []

            for path in sorted(raw_dir.glob("*.parquet")):
                ticker = path.stem.upper()
                if ticker in existing or ticker == benchmark or _is_non_common_share(ticker):
                    continue
                try:
                    df = store.load_ohlcv(ticker)
                except Exception as e:
                    logger.debug(f"[TrendScanner] Price strength: could not load {ticker}: {e}")
                    continue
                metrics = self._strength_metrics(df, bench_close, pct_of_high)
                if metrics is None:
                    continue
                if metrics["volume_ratio"] < min_vol_ratio:
                    continue
                if metrics["rel_3m"] < min_rel_3m or metrics["rel_6m"] < min_rel_6m:
                    continue

                results.append(TrendingTicker(
                    ticker        = ticker,
                    company_name  = "Unknown",   # StockScreener enriches and caches this
                    sector        = "Unknown",
                    mention_count = 1,
                    # Rank by 6-month outperformance in percentage points.
                    mention_spike = round(metrics["rel_6m"] * 100, 2),
                    avg_sentiment = 1.0,
                    sources       = ["strength"],
                    first_seen    = now,
                    price         = metrics["close"],
                    market_cap    = 0.0,
                ))

            logger.info(f"[TrendScanner] Price strength scan: {len(results)} tickers qualified")
            return results

        except Exception as e:
            logger.warning(f"[TrendScanner] _scan_price_strength failed: {e}")
            return []

    @staticmethod
    def _strength_metrics(df, bench_close, pct_of_high: float) -> Optional[dict]:
        """
        Compute price-strength metrics for one ticker, aligned to the benchmark.

        Args:
            df:          OHLCV frame for the ticker, oldest row first.
            bench_close: Benchmark close series, oldest first.
            pct_of_high: Fraction of the 52-week high the close must reach.

        Returns:
            Dict with close, volume_ratio, rel_3m and rel_6m, or None when the
            ticker has too little history or is not near its high.
        """
        if df is None or df.empty or len(df) < _STRENGTH_MIN_BARS:
            return None
        required = {"close", "high", "volume"}
        if not required.issubset(df.columns):
            return None

        close  = df["close"].astype(float).reset_index(drop=True)
        high   = df["high"].astype(float).reset_index(drop=True)
        volume = df["volume"].astype(float).reset_index(drop=True)

        last = float(close.iloc[-1])
        if last <= 0:
            return None

        window_52w = high.iloc[-_STRENGTH_52W_BARS:] if len(high) >= _STRENGTH_52W_BARS else high
        high_52w   = float(window_52w.max())
        if high_52w <= 0 or last < pct_of_high * high_52w:
            return None

        vol_avg = float(volume.iloc[-_STRENGTH_VOL_BARS:].mean())
        if vol_avg <= 0:
            return None
        volume_ratio = float(volume.iloc[-1]) / vol_avg

        def _relative(bars: int) -> Optional[float]:
            if len(close) <= bars or len(bench_close) <= bars:
                return None
            t_then = float(close.iloc[-(bars + 1)])
            b_now  = float(bench_close.iloc[-1])
            b_then = float(bench_close.iloc[-(bars + 1)])
            if t_then <= 0 or b_then <= 0 or b_now <= 0:
                return None
            return (last / t_then - 1.0) - (b_now / b_then - 1.0)

        rel_3m = _relative(_STRENGTH_3M_BARS)
        rel_6m = _relative(_STRENGTH_6M_BARS)
        if rel_3m is None or rel_6m is None:
            return None

        return {
            "close":        last,
            "volume_ratio": volume_ratio,
            "rel_3m":       rel_3m,
            "rel_6m":       rel_6m,
        }

    def _scan_market_movers(self) -> list[TrendingTicker]:
        """
        Surface today's top % gainers via Alpaca's market-movers screener.

        This is the purely price/volume-driven source: it catches ANY stock
        breaking out today regardless of how (or whether) news/Reddit mention it
        — the piece that makes discovery genuinely dynamic rather than hype-only.
        Uses Alpaca (free with existing data keys); Polygon's snapshot endpoint
        is paywalled. Enrichment (name/sector/market cap) is left to the
        StockScreener, which caches it; this scanner needs only ticker/%/price.
        """
        try:
            from alpaca.data.historical.screener import ScreenerClient
            from alpaca.data.requests import MarketMoversRequest
            from src.secrets import Secrets

            disc     = getattr(self.config, "discovery", None)
            min_move = getattr(disc, "movers_min_change_pct", 5.0)
            top      = max(getattr(disc, "max_candidates", 20), 10)

            client = ScreenerClient(
                api_key=Secrets.alpaca_api_key(),
                secret_key=Secrets.alpaca_secret_key(),
            )
            movers = client.get_market_movers(MarketMoversRequest(top=top))

            now = datetime.now(timezone.utc)
            results: list[TrendingTicker] = []
            for m in (getattr(movers, "gainers", None) or []):
                if _is_non_common_share(m.symbol):
                    continue   # warrants/rights/units — untradeable noise that burns Polygon quota
                pct   = float(getattr(m, "percent_change", 0) or 0)
                if abs(pct) < min_move:
                    continue
                price = float(getattr(m, "price", 0) or 0)
                results.append(TrendingTicker(
                    ticker        = m.symbol,
                    company_name  = "Unknown",
                    sector        = "Unknown",
                    mention_count = 1,
                    mention_spike = round(abs(pct), 2),   # rank movers by % move
                    avg_sentiment = 1.0 if pct > 0 else -1.0,
                    sources       = ["movers"],
                    first_seen    = now,
                    price         = price,
                    market_cap    = 0.0,
                ))
            logger.info(f"[TrendScanner] Movers scan (Alpaca): {len(results)} gainers ≥ {min_move}%")
            return results
        except Exception as e:
            logger.warning(f"[TrendScanner] Market movers scan failed: {e}")
            return []

    def _scan_news_velocity(self) -> list[TrendingTicker]:
        """
        Fetch market news from Finnhub for the last 48h.
        Parse tickers mentioned in each article.
        Compute spike: 48h count vs estimated 30d average.
        Return tickers with spike > config.discovery.mention_spike_factor.

        Returns:
            List of TrendingTicker from news sources.
        """
        try:
            from src.secrets import Secrets
            import finnhub

            api_key = Secrets.finnhub_api_key()
            client  = finnhub.Client(api_key=api_key)

            lookback_hours = getattr(
                getattr(self.config, "discovery", None), "news_lookback_hours", 48
            )
            spike_factor = getattr(
                getattr(self.config, "discovery", None), "mention_spike_factor", 3.0
            )

            now       = datetime.now(timezone.utc)
            cutoff_ts = int((now - timedelta(hours=lookback_hours)).timestamp())

            # Fetch general, merger (M&A deals = ticker-rich) and forex categories
            all_articles: list[dict] = []
            for category in ("general", "merger", "forex"):
                try:
                    articles = client.general_news(category, min_id=0)
                    if articles:
                        all_articles.extend(articles)
                except Exception as e:
                    logger.warning(f"[TrendScanner] Failed to fetch '{category}' news: {e}")

            # Filter to lookback window
            recent = [
                a for a in all_articles
                if a.get("datetime", 0) >= cutoff_ts
            ]

            if not recent:
                logger.debug("[TrendScanner] No recent news articles found")
                return []

            # Extract ticker mentions
            ticker_mentions: dict[str, int] = defaultdict(int)
            ticker_sentiments: dict[str, list[float]] = defaultdict(list)

            existing = set(self.config.assets.all_tradeable + self.config.assets.watchlist)

            for article in recent:
                headline = article.get("headline", "")
                summary  = article.get("summary", "")
                related  = article.get("related", "") or ""
                text     = f"{headline} {summary}"

                # Strategy 1: explicit $TICKER mentions (rare in news but high confidence)
                dollar_tickers = _TICKER_PATTERN.findall(text)

                # Strategy 2: tickers in the 'related' field (Finnhub populates this for
                # company-specific articles, e.g. "AAPL,MSFT")
                related_tickers = [
                    t.strip().upper() for t in related.split(",")
                    if t.strip() and 1 < len(t.strip()) <= 5
                ]

                # Strategy 3: bare uppercase words in headline (e.g. "NVDA surges")
                # Apply same blocklist as Reddit to filter noise
                bare_tickers = [
                    t for t in _REDDIT_TICKER_PAT.findall(headline)
                    if t not in _REDDIT_BLOCKLIST and 2 <= len(t) <= 5
                ]

                all_found = set(dollar_tickers + related_tickers + bare_tickers)
                for ticker in all_found:
                    if ticker in existing:
                        continue
                    ticker_mentions[ticker] += 1
                    ticker_sentiments[ticker].append(0.0)  # neutral default

            if not ticker_mentions:
                return []

            # Spike = mention count in the window vs the minimum threshold.
            # Without a true 30d history, we use total article count as a normaliser:
            # a ticker mentioned in >1% of articles is notable; spike = count / baseline
            # where baseline = 1 (i.e. being mentioned at all is the baseline).
            # Spike threshold of 3.0 means mentioned 3+ times across all articles.
            total_articles = max(len(recent), 1)

            results: list[TrendingTicker] = []
            for ticker, count in ticker_mentions.items():
                # Normalise by article count so a spike of 3.0 means the ticker
                # appeared in ≥3% of articles (3 mentions per 100 articles baseline)
                baseline = max(total_articles / 100, 1.0)
                spike    = count / baseline

                if spike < spike_factor:
                    continue

                avg_sentiment = (
                    sum(ticker_sentiments[ticker]) / len(ticker_sentiments[ticker])
                    if ticker_sentiments[ticker] else 0.0
                )

                company_name, sector = self._get_sector_and_name(ticker)
                price, market_cap    = self._get_price_and_market_cap(ticker)

                results.append(TrendingTicker(
                    ticker        = ticker,
                    company_name  = company_name,
                    sector        = sector,
                    mention_count = count,
                    mention_spike = round(spike, 2),
                    avg_sentiment = round(avg_sentiment, 3),
                    sources       = ["news"],
                    first_seen    = now,
                    price         = price,
                    market_cap    = market_cap,
                ))

            logger.info(f"[TrendScanner] News scan: {len(results)} trending tickers found")
            return results

        except Exception as e:
            logger.warning(f"[TrendScanner] _scan_news_velocity failed: {e}")
            return []

    def _scan_apewisdom(self) -> list[TrendingTicker]:
        """
        Fetch trending stock tickers from ApeWisdom (https://apewisdom.io).
        No API key required. Aggregates mentions from WSB, investing, stocks,
        and stockmarket subreddits. Returns [] gracefully on any failure.

        Spike ratio = mentions_now / max(1, mentions_24h_ago) — a real measured
        ratio rather than an estimate, since ApeWisdom provides both values.

        Returns:
            List of TrendingTicker from Reddit/ApeWisdom sources.
        """
        try:
            import httpx

            spike_factor = getattr(
                getattr(self.config, "discovery", None), "mention_spike_factor", 3.0
            )
            existing = set(self.config.assets.all_tradeable + self.config.assets.watchlist)
            now      = datetime.now(timezone.utc)

            # ApeWisdom paginates at 25 results per page; fetch pages 1–4 (top 100)
            rows: list[dict] = []
            with httpx.Client(timeout=10) as client:
                for page in range(1, 5):
                    try:
                        resp = client.get(
                            f"https://apewisdom.io/api/v1.0/filter/all-stocks/page/{page}"
                        )
                        resp.raise_for_status()
                        data = resp.json()
                        rows.extend(data.get("results", []))
                        if not data.get("next_page"):
                            break
                    except Exception as e:
                        logger.warning(f"[TrendScanner] ApeWisdom page {page} failed: {e}")
                        break

            if not rows:
                logger.debug("[TrendScanner] ApeWisdom returned no results")
                return []

            results: list[TrendingTicker] = []

            for row in rows:
                ticker = (row.get("ticker") or "").strip().upper()
                if not ticker or len(ticker) > 5:
                    continue
                if ticker in existing:
                    continue
                if ticker in _REDDIT_BLOCKLIST:
                    continue

                # Use `or 0` to handle explicit null values from the API
                mentions_now  = int(row.get("mentions") or 0)
                mentions_prev = int(row.get("mentions_24h_ago") or 0)
                upvotes       = int(row.get("upvotes") or 0)

                # Real spike: current 24h mentions vs prior 24h mentions
                spike = mentions_now / max(1, mentions_prev)
                if spike < spike_factor:
                    continue

                # Sentiment: normalise upvote count relative to mentions
                # (upvotes / max(mentions,1) capped at 1.0, then scaled to [-1, 1])
                raw_sentiment = min(upvotes / max(mentions_now, 1), 1.0)
                avg_sentiment = round((raw_sentiment * 2) - 1.0, 3)  # [0,1] → [-1,1]

                # ApeWisdom provides the company name directly — use it to avoid
                # a Polygon call per ticker here (screener fetches details anyway)
                company_name = row.get("name") or "Unknown"
                sector       = "Unknown"
                price        = 0.0
                market_cap   = 0.0

                results.append(TrendingTicker(
                    ticker        = ticker,
                    company_name  = company_name,
                    sector        = sector,
                    mention_count = mentions_now,
                    mention_spike = round(spike, 2),
                    avg_sentiment = avg_sentiment,
                    sources       = ["reddit"],
                    first_seen    = now,
                    price         = price,
                    market_cap    = market_cap,
                ))

            logger.info(f"[TrendScanner] ApeWisdom scan: {len(results)} trending tickers found")
            return results

        except Exception as e:
            logger.warning(f"[TrendScanner] _scan_apewisdom failed: {e}")
            return []

    # ── Helpers ───────────────────────────────────────────────────────────────

    @lru_cache(maxsize=256)
    def _get_sector_and_name(self, ticker: str) -> tuple[str, str]:
        """
        Fetch sector and company name from Polygon ticker details.
        Cached per ticker. Returns ("Unknown", "Unknown") on failure.

        Args:
            ticker: Stock symbol.

        Returns:
            Tuple of (sector, company_name).
        """
        try:
            from src.ingestion.polygon_client import PolygonClient
            client  = PolygonClient()
            details = client._client.get_ticker_details(ticker)
            sector  = getattr(details, "sic_description", None) or "Unknown"
            name    = getattr(details, "name", None) or "Unknown"
            return (sector, name)
        except Exception as e:
            logger.debug(f"[TrendScanner] Could not fetch details for {ticker}: {e}")
            return ("Unknown", "Unknown")

    def _get_price_and_market_cap(self, ticker: str) -> tuple[float, float]:
        """
        Fetch latest price and market cap from Polygon.

        Args:
            ticker: Stock symbol.

        Returns:
            Tuple of (price, market_cap). Returns (0.0, 0.0) on failure.
        """
        try:
            from src.ingestion.polygon_client import PolygonClient
            client  = PolygonClient()
            details = client._client.get_ticker_details(ticker)
            market_cap = float(getattr(details, "market_cap", 0) or 0)

            # Try to get latest price from daily bars
            from datetime import date
            df = client.fetch_latest_bar(ticker)
            price = float(df["close"].iloc[-1]) if not df.empty else 0.0

            return (price, market_cap)
        except Exception as e:
            logger.debug(f"[TrendScanner] Could not fetch price/market_cap for {ticker}: {e}")
            return (0.0, 0.0)
