"""
discovery/universe_lists.py — Builds and caches the scan universe for the
price-strength source.

The strength scanner originally saw only tickers whose OHLCV the bot already
stored, which meant it could re-surface names found earlier but could never find
a steady climber it had never tracked. This module gives it a wide list to scan
instead.

The list is the most liquid US common shares, built from ONE Polygon
grouped-daily call — a single request returns every US ticker's close and volume
for a day, so ranking ~12,000 tickers by dollar volume costs one API call rather
than thousands. It is cached to disk with the date it was built and rebuilt when
stale, so a normal scan makes no universe calls at all.

Liquidity ranking is used deliberately in place of index membership: index
constituents need a data source the free tiers do not carry, and would have to
be hand-maintained. The top few hundred by dollar volume covers the large caps
an index list would give, stays current by itself, and needs no curation.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

from loguru import logger

from src.config import get_config
from src.discovery.ticker_filters import is_non_common_share


_HEADER_PREFIX = "# built:"


class StrengthUniverse:
    """
    The ticker list the price-strength scanner sweeps, cached on disk.

    The file is plain text, one ticker per line, with a `# built: YYYY-MM-DD`
    header. It is meant to be readable and hand-editable: dropping a ticker in
    or out by hand works, and is preserved until the next refresh.
    """

    def __init__(
        self,
        path: Optional[str] = None,
        max_tickers: Optional[int] = None,
        refresh_days: Optional[int] = None,
        polygon_client=None,
    ) -> None:
        self.config = get_config()
        disc = getattr(self.config, "discovery", None)

        default_path = Path(self.config.data.storage_path) / "universe" / "strength_universe.txt"
        self.path = Path(path) if path else Path(
            getattr(disc, "strength_universe_file", "") or default_path
        )
        self.max_tickers = int(
            max_tickers if max_tickers is not None
            else getattr(disc, "strength_universe_max", 600)
        )
        self.refresh_days = int(
            refresh_days if refresh_days is not None
            else getattr(disc, "strength_universe_refresh_days", 30)
        )
        self._polygon = polygon_client

    # ── Public API ────────────────────────────────────────────────────────────

    def load(self, allow_refresh: bool = True) -> list[str]:
        """
        Return the scan universe, rebuilding it when missing or stale.

        Args:
            allow_refresh: When False, never calls the API — returns whatever is
                           cached, or [] if nothing is.

        Returns:
            Ticker symbols, most liquid first. [] when the list cannot be built,
            which callers treat as "skip the wide scan", never as an error.
        """
        cached, built = self._read()

        if cached and not self._is_stale(built):
            logger.debug(f"[StrengthUniverse] Using cached list of {len(cached)} "
                         f"tickers (built {built})")
            return cached

        if not allow_refresh:
            if cached:
                logger.info(f"[StrengthUniverse] List is stale (built {built}) but "
                            f"refresh not allowed — using it anyway")
            return cached

        refreshed = self.refresh()
        if refreshed:
            return refreshed

        if cached:
            logger.warning("[StrengthUniverse] Refresh failed — falling back to the "
                           f"cached list of {len(cached)} tickers (built {built})")
        return cached

    def refresh(self) -> list[str]:
        """
        Rebuild the list from one Polygon grouped-daily call and cache it.

        Returns:
            The new ticker list, or [] on any failure. Never raises — a universe
            refresh must not break a discovery scan.
        """
        try:
            rows = self._grouped_daily()
            if not rows:
                return []

            ranked: list[tuple[float, str]] = []
            for row in rows:
                ticker = str(getattr(row, "ticker", "") or "").upper()
                close  = getattr(row, "close", None)
                volume = getattr(row, "volume", None)
                if not ticker or close is None or volume is None:
                    continue
                if is_non_common_share(ticker):
                    continue
                try:
                    turnover = float(close) * float(volume)
                except (TypeError, ValueError):
                    continue
                if turnover <= 0:
                    continue
                ranked.append((turnover, ticker))

            ranked.sort(reverse=True)
            tickers = [t for _, t in ranked[:self.max_tickers]]

            if not tickers:
                logger.warning("[StrengthUniverse] Grouped-daily returned no usable rows")
                return []

            self._write(tickers)
            logger.info(f"[StrengthUniverse] Rebuilt list: {len(tickers)} tickers "
                        f"from {len(rows)} scanned (1 Polygon call)")
            return tickers

        except Exception as exc:
            logger.warning(f"[StrengthUniverse] Refresh failed: {exc}")
            return []

    # ── Internals ─────────────────────────────────────────────────────────────

    def _grouped_daily(self, as_of: Optional[date] = None):
        """
        Fetch one grouped-daily snapshot, stepping back over non-trading days.

        Args:
            as_of: Day to request; defaults to the last completed session.

        Returns:
            Sequence of Polygon agg rows, or [] when nothing is available.
        """
        if self._polygon is None:
            from src.ingestion.polygon_client import PolygonClient
            self._polygon = PolygonClient()

        day = as_of or date.today() - timedelta(days=1)
        # Markets close, holidays happen: walk back up to a week for a session.
        for _ in range(7):
            try:
                rows = list(self._polygon._client.get_grouped_daily_aggs(
                    day.isoformat(), adjusted=True
                ))
            except Exception as exc:
                logger.debug(f"[StrengthUniverse] Grouped-daily {day} failed: {exc}")
                rows = []
            if rows:
                logger.debug(f"[StrengthUniverse] Grouped-daily {day}: {len(rows)} rows")
                return rows
            day -= timedelta(days=1)

        logger.warning("[StrengthUniverse] No grouped-daily session found in the last week")
        return []

    def _is_stale(self, built: Optional[date]) -> bool:
        if built is None:
            return True
        return (date.today() - built).days >= self.refresh_days

    def _read(self) -> tuple[list[str], Optional[date]]:
        """Return (tickers, built_date) from the cache file."""
        if not self.path.exists():
            return ([], None)
        try:
            tickers: list[str] = []
            built: Optional[date] = None
            for line in self.path.read_text().splitlines():
                line = line.strip()
                if not line:
                    continue
                if line.startswith(_HEADER_PREFIX):
                    try:
                        built = date.fromisoformat(line[len(_HEADER_PREFIX):].strip())
                    except ValueError:
                        built = None
                    continue
                if line.startswith("#"):
                    continue
                tickers.append(line.upper())
            return (list(dict.fromkeys(tickers)), built)
        except Exception as exc:
            logger.warning(f"[StrengthUniverse] Could not read {self.path}: {exc}")
            return ([], None)

    def _write(self, tickers: list[str]) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            body = "\n".join(tickers)
            self.path.write_text(
                f"{_HEADER_PREFIX} {date.today().isoformat()}\n"
                f"# Most liquid US common shares by dollar volume, from one Polygon\n"
                f"# grouped-daily call. Rebuilt automatically when older than\n"
                f"# discovery.strength_universe_refresh_days. Hand edits are kept\n"
                f"# until the next rebuild.\n"
                f"{body}\n"
            )
            logger.debug(f"[StrengthUniverse] Wrote {len(tickers)} tickers → {self.path}")
        except Exception as exc:
            logger.error(f"[StrengthUniverse] Could not write {self.path}: {exc}")
