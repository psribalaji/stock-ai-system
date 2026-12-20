"""
discovery/shadow_log.py — Records what each discovery source WOULD have picked.

A shadow run answers a question the literature cannot: do these sources help on
*this* account? Every candidate that clears the screener is recorded here with
the score that ranked it and the price at the moment it was picked. Sources
listed in discovery.shadow_sources are additionally held back from the trading
universe, so they can be observed for a few weeks without trading.

Nothing in this module places orders or changes the watchlist — it only writes
data/discovery/shadow/YYYY-MM.parquet. Scoring the picks afterwards is
shadow_report.py's job.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd
from loguru import logger

from src.config import get_config


# Schema columns for the shadow pick log
_SHADOW_COLS = [
    "picked_at",        # UTC timestamp of the scan that picked it
    "pick_date",        # YYYY-MM-DD, the dedup key alongside ticker + primary_source
    "ticker",
    "primary_source",   # highest-weighted source that found it — what the score reflects
    "sources",          # comma-separated, every source that found it
    "discovery_score",
    "mention_spike",
    "avg_sentiment",
    "price_at_pick",    # screener's latest close — no extra API call
    "market_cap",
    "held_back",        # True = recorded only, kept out of the trading universe
]


def _empty_df() -> pd.DataFrame:
    """Return an empty DataFrame with the shadow-log schema."""
    return pd.DataFrame(columns=_SHADOW_COLS)


class ShadowLog:
    """
    Append-only record of discovery picks, partitioned by month.

    One row per (ticker, primary_source, pick_date): a source that re-picks the
    same ticker on the same day updates that row rather than adding another, so
    the 30-minute re-scan cadence does not inflate a source's pick count.
    """

    def __init__(self, base_path: Optional[str] = None, sync_to_s3: bool | None = None) -> None:
        self.config = get_config()
        base = base_path if base_path is not None else getattr(self.config.data, "storage_path", "./data")
        self.base = Path(base)
        self.dir = self.base / "discovery" / "shadow"
        self._sync = self.config.data.sync_to_s3 if sync_to_s3 is None else sync_to_s3

    # ── Paths ─────────────────────────────────────────────────────────────────

    def path_for(self, when: datetime) -> Path:
        """
        Return the parquet path for a given month.

        Args:
            when: Any timestamp in the month.

        Returns:
            Path to data/discovery/shadow/YYYY-MM.parquet.
        """
        return self.dir / f"{when.strftime('%Y-%m')}.parquet"

    # ── Public API ────────────────────────────────────────────────────────────

    def record(self, screened: Iterable, held_back_tickers: Iterable[str] = ()) -> int:
        """
        Record screened candidates as shadow picks.

        Args:
            screened: ScreenedTicker objects. Rows that failed screening are skipped.
            held_back_tickers: Tickers kept out of the trading universe this scan.

        Returns:
            Count of rows written or refreshed. Never raises — a shadow-log
            failure must not break a live discovery scan.
        """
        try:
            now      = datetime.now(timezone.utc)
            held     = set(held_back_tickers)
            path     = self.path_for(now)
            df       = self._load(path)
            pick_day = now.strftime("%Y-%m-%d")
            written  = 0

            for st in screened:
                if not getattr(st, "passed", False):
                    continue

                tt      = st.trending_data
                sources = list(getattr(tt, "sources", []) or [])
                primary = self._primary_source(sources)
                row = {
                    "picked_at":       now,
                    "pick_date":       pick_day,
                    "ticker":          st.ticker,
                    "primary_source":  primary,
                    "sources":         ",".join(sources),
                    "discovery_score": round(self._score(tt, sources), 3),
                    "mention_spike":   float(getattr(tt, "mention_spike", 0.0) or 0.0),
                    "avg_sentiment":   float(getattr(tt, "avg_sentiment", 0.0) or 0.0),
                    "price_at_pick":   float(getattr(st, "latest_price", 0.0) or 0.0),
                    "market_cap":      float(getattr(st, "market_cap", 0.0) or 0.0),
                    "held_back":       st.ticker in held,
                }

                dup = pd.Series(False, index=df.index)
                if not df.empty:
                    dup = (
                        (df["ticker"] == st.ticker)
                        & (df["primary_source"] == primary)
                        & (df["pick_date"] == pick_day)
                    )

                if dup.any():
                    idx = df.index[dup][-1]
                    for col, val in row.items():
                        df.loc[idx, col] = val
                else:
                    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
                written += 1

            if written > 0:
                self._save(df, path)
                logger.info(f"[ShadowLog] Recorded {written} picks → {path.name} "
                            f"({len(held)} held back)")

            return written
        except Exception as exc:
            logger.warning(f"[ShadowLog] Failed to record picks: {exc}")
            return 0

    def load_all(self) -> pd.DataFrame:
        """
        Load every recorded month, oldest first.

        Returns:
            DataFrame with the shadow-log schema (empty when nothing recorded).
        """
        # The picks are recorded by the bot and read by the dashboard, which
        # runs elsewhere — pull the months from S3 before globbing, or the
        # scorecard reads empty on a machine that recorded nothing itself.
        self._s3_sync()

        if not self.dir.exists():
            return _empty_df()

        frames = [self._load(p) for p in sorted(self.dir.glob("*.parquet"))]
        frames = [f for f in frames if not f.empty]
        if not frames:
            return _empty_df()

        df = pd.concat(frames, ignore_index=True)
        return df.sort_values("picked_at").reset_index(drop=True)

    # ── Scoring helpers ───────────────────────────────────────────────────────

    def _weights(self) -> dict:
        return getattr(self.config.discovery, "source_weights", {}) or {}

    def _primary_source(self, sources: list[str]) -> str:
        """Return the highest-weighted source — the one the score reflects."""
        if not sources:
            return "unknown"
        weights = self._weights()
        return max(sources, key=lambda s: float(weights.get(s, 1.0)))

    def _score(self, tt, sources: list[str]) -> float:
        """Return the candidate's discovery score, recomputing it if absent."""
        score = float(getattr(tt, "discovery_score", 0.0) or 0.0)
        if score > 0:
            return score
        weights = self._weights()
        weight  = max((float(weights.get(s, 1.0)) for s in sources), default=1.0)
        return float(getattr(tt, "mention_spike", 0.0) or 0.0) * weight

    # ── Internal I/O ──────────────────────────────────────────────────────────

    def _load(self, path: Path) -> pd.DataFrame:
        if not path.exists():
            return _empty_df()
        try:
            df = pd.read_parquet(path, engine="pyarrow")
            for col in _SHADOW_COLS:
                if col not in df.columns:
                    df[col] = None
            return df[_SHADOW_COLS]
        except Exception as exc:
            logger.warning(f"[ShadowLog] Could not read {path.name}: {exc}")
            return _empty_df()

    def _save(self, df: pd.DataFrame, path: Path) -> None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(path, engine="pyarrow", compression="snappy", index=False)
            self._s3_upload(path)
        except Exception as exc:
            logger.error(f"[ShadowLog] Failed to save {path.name}: {exc}")

    def _s3_upload(self, path: Path) -> None:
        if not self._sync:
            return
        try:
            from src.ingestion.storage import ParquetStore
            ParquetStore(str(self.base))._s3_upload(path)
        except Exception as exc:
            logger.debug(f"[ShadowLog] S3 upload skipped: {exc}")

    def _s3_sync(self) -> None:
        """Pull recorded months from S3 before reading. Never raises."""
        if not self._sync:
            return
        try:
            from src.ingestion.storage import ParquetStore
            rel = self.dir.relative_to(self.base).as_posix()
            ParquetStore(str(self.base))._s3_sync_dir(rel)
        except Exception as exc:
            logger.debug(f"[ShadowLog] S3 sync skipped: {exc}")
