"""
discovery/shadow_report.py — Scores shadow-run picks per source.

Takes what ShadowLog recorded and asks the only question that matters: did each
source's picks go up afterwards, and did they beat the benchmark? Forward
returns are measured at 5, 10 and 20 TRADING days (bars), not calendar days.

Everything here is read-only and expressed in percentages — it reads stored
OHLCV, falls back to Alpaca bars for tickers the store has never held, and
writes nothing.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Callable, Optional

import pandas as pd
from loguru import logger

from src.config import get_config
from src.discovery.shadow_log import ShadowLog


# Forward windows, in trading days
HORIZONS = (5, 10, 20)

# Calendar days of history to pull per ticker: the longest horizon plus slack
# for weekends, holidays and however long the pick has been on the books.
_FETCH_DAYS = 400


def _pct(a: float, b: float) -> Optional[float]:
    """Percentage change from a to b, or None when a is unusable."""
    if a is None or b is None or a <= 0:
        return None
    return (b / a - 1.0) * 100.0


class ShadowReport:
    """
    Compares discovery sources by how their shadow picks actually performed.

    The loader is injectable so the report can be tested without network access
    and so the dashboard and the CLI can share one cache.
    """

    def __init__(
        self,
        shadow_log: Optional[ShadowLog] = None,
        bars_loader: Optional[Callable[[str], pd.DataFrame]] = None,
    ) -> None:
        self.config = get_config()
        self.log    = shadow_log or ShadowLog()
        self._load_bars = bars_loader or self._default_bars_loader
        self._cache: dict[str, pd.DataFrame] = {}

    # ── Price access ──────────────────────────────────────────────────────────

    def _default_bars_loader(self, ticker: str) -> pd.DataFrame:
        """
        Load daily bars for a ticker: stored Parquet first, Alpaca as fallback.

        Args:
            ticker: Symbol to load.

        Returns:
            DataFrame indexed by date with a 'close' column, empty on failure.
        """
        try:
            from src.ingestion.storage import ParquetStore
            df = ParquetStore(self.config.data.storage_path).load_ohlcv(ticker)
            if not df.empty:
                return df
        except Exception as exc:
            logger.debug(f"[ShadowReport] Store read failed for {ticker}: {exc}")

        try:
            from src.ingestion.alpaca_client import AlpacaClient
            return AlpacaClient().get_recent_bars(ticker, days=_FETCH_DAYS)
        except Exception as exc:
            logger.debug(f"[ShadowReport] Bar fetch failed for {ticker}: {exc}")
            return pd.DataFrame()

    def _bars(self, ticker: str) -> pd.DataFrame:
        if ticker not in self._cache:
            self._cache[ticker] = self._load_bars(ticker)
        return self._cache[ticker]

    # ── Forward returns ───────────────────────────────────────────────────────

    def forward_returns(self, ticker: str, pick_date: str) -> dict[int, Optional[float]]:
        """
        Return percentage change from the first bar on or after pick_date to the
        bar N trading days later, for each horizon.

        Args:
            ticker:    Symbol.
            pick_date: YYYY-MM-DD of the pick.

        Returns:
            {horizon: pct_change or None}. None means not enough bars yet —
            a pick made 3 days ago has no 20-day number, and that is not a zero.
        """
        out: dict[int, Optional[float]] = {h: None for h in HORIZONS}

        df = self._bars(ticker)
        if df is None or df.empty or "close" not in df.columns:
            return out

        try:
            idx = pd.to_datetime(df.index)
        except Exception:
            return out

        try:
            cutoff = pd.Timestamp(pick_date)
        except Exception:
            return out

        if getattr(idx, "tz", None) is not None:
            cutoff = cutoff.tz_localize(idx.tz) if cutoff.tz is None else cutoff.tz_convert(idx.tz)

        closes = pd.Series(df["close"].to_numpy(), index=idx).sort_index()
        after  = closes[closes.index >= cutoff]
        if after.empty:
            return out

        entry = float(after.iloc[0])
        for h in HORIZONS:
            if len(after) > h:
                out[h] = _pct(entry, float(after.iloc[h]))
        return out

    # ── Report ────────────────────────────────────────────────────────────────

    def build(self, min_picks: int = 1) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Score every recorded pick and summarise by source.

        Args:
            min_picks: Drop sources with fewer scored picks than this from the
                       summary. The per-pick frame always keeps everything.

        Returns:
            (picks, summary).
            picks:   one row per pick with ret_5/10/20, bench_5/10/20 and
                     excess_5/10/20, all in percent (None where too recent).
            summary: one row per source with pick counts, median and mean
                     return, win rate and median excess vs the benchmark per
                     horizon. Empty when nothing has been recorded yet.
        """
        picks = self.log.load_all()
        if picks.empty:
            return (picks, pd.DataFrame())

        benchmark = getattr(self.config.discovery, "price_strength_benchmark", "SPY")

        rows = []
        for _, p in picks.iterrows():
            ticker    = str(p["ticker"])
            pick_date = str(p["pick_date"])
            own       = self.forward_returns(ticker, pick_date)
            bench     = self.forward_returns(benchmark, pick_date)

            row = dict(p)
            for h in HORIZONS:
                row[f"ret_{h}"]   = own[h]
                row[f"bench_{h}"] = bench[h]
                row[f"excess_{h}"] = (
                    None if own[h] is None or bench[h] is None else own[h] - bench[h]
                )
            rows.append(row)

        scored = pd.DataFrame(rows)
        return (scored, self._summarise(scored, min_picks))

    def _summarise(self, scored: pd.DataFrame, min_picks: int) -> pd.DataFrame:
        """Aggregate scored picks into one row per source."""
        out = []
        for source, grp in scored.groupby("primary_source", dropna=False):
            row: dict = {
                "source":      source,
                "picks":       int(len(grp)),
                "held_back":   int(grp["held_back"].fillna(False).astype(bool).sum()),
                "avg_score":   round(float(grp["discovery_score"].mean()), 2),
            }
            scored_any = 0
            for h in HORIZONS:
                vals   = grp[f"ret_{h}"].dropna()
                excess = grp[f"excess_{h}"].dropna()
                scored_any = max(scored_any, len(vals))
                row[f"n_{h}"]        = int(len(vals))
                row[f"median_{h}"]   = round(float(vals.median()), 2) if len(vals) else None
                row[f"mean_{h}"]     = round(float(vals.mean()), 2) if len(vals) else None
                row[f"win_rate_{h}"] = round(float((vals > 0).mean()), 3) if len(vals) else None
                row[f"excess_{h}"]   = round(float(excess.median()), 2) if len(excess) else None
            if scored_any >= min_picks or min_picks <= 0:
                out.append(row)

        if not out:
            return pd.DataFrame()

        df = pd.DataFrame(out)
        sort_key = "median_20" if "median_20" in df.columns else "picks"
        return df.sort_values(sort_key, ascending=False, na_position="last").reset_index(drop=True)

    # ── Convenience ───────────────────────────────────────────────────────────

    def status(self) -> dict:
        """
        Return a one-glance summary of the shadow run's progress.

        Returns:
            Dict with total picks, held-back count, distinct sources, first and
            last pick date, and how many picks are old enough to have a
            20-trading-day number.
        """
        picks = self.log.load_all()
        if picks.empty:
            return {"picks": 0, "held_back": 0, "sources": [], "first": None,
                    "last": None, "mature_20d": 0}

        scored, _ = self.build(min_picks=0)
        mature = int(scored["ret_20"].notna().sum()) if "ret_20" in scored.columns else 0
        return {
            "picks":      int(len(picks)),
            "held_back":  int(picks["held_back"].fillna(False).astype(bool).sum()),
            "sources":    sorted(str(s) for s in picks["primary_source"].dropna().unique()),
            "first":      str(picks["pick_date"].min()),
            "last":       str(picks["pick_date"].max()),
            "mature_20d": mature,
        }
