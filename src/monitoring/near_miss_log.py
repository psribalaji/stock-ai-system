"""
monitoring/near_miss_log.py — Records what the bot decided NOT to trade.

The account only shows what the bot did. It says nothing about what it declined,
so a gate that is too tight is invisible: a losing trade is obvious, a missed
winner is not. This records every near miss — a signal just under the confidence
floor, a signal that cleared the floor and was stopped by a gate, a discovery
pick held back, a watchlist name followed for comparison — with the price at the
moment it was declined and the stop and target the bot's own rules would have
used.

Writing a row changes nothing. Nothing here places, blocks or sizes an order;
the gates make their decisions exactly as before and this is told about them
afterwards. Scoring the picks forward is missed_trades.py's job.

The file is data/analysis/near_miss/YYYY-MM.parquet, written by the bot on the
server and read by the dashboard elsewhere, so it is uploaded after each save
and pulled from S3 before each read.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd
from loguru import logger

from src.config import get_config


# Why a pick did not become a trade. The slug is what gets stored and grouped
# on; the detail column holds the gate's own sentence.
GATE_CONFIDENCE_FLOOR = "confidence_floor"    # scored below the minimum to trade
GATE_REGIME_DOWNTREND = "regime_downtrend"    # index below its 200-day MA
GATE_PATTERN_DISABLED = "pattern_disabled"    # pattern switched off in config
GATE_RISK             = "risk_rules"          # RiskManager said no (size, exposure, limits)
GATE_COOLDOWN         = "cooldown"            # re-entry blocked after an exit
GATE_REENTRY_BAR      = "reentry_bar"         # higher bar for 30 days after a stop
GATE_ALREADY_HOLDING  = "already_holding"     # position already open
GATE_STALE_PRICE      = "stale_price"         # price moved too far from the signal
GATE_NO_POSITION      = "no_position"         # SELL with nothing to sell
GATE_TOO_SMALL        = "position_too_small"  # computed quantity rounded to nothing
GATE_OTHER            = "other"               # a gate this module has not been taught

# Where the pick came from. Only "signal" picks were ever candidates for a trade;
# the other two are followed for comparison and were never going to be bought.
SOURCE_SIGNAL    = "signal"
SOURCE_SHADOW    = "shadow"
SOURCE_WATCHLIST = "watchlist"

_COLS = [
    "recorded_at",       # UTC timestamp of the cycle that declined it
    "pick_date",         # YYYY-MM-DD — dedup key with ticker + gate + direction
    "ticker",
    "source",            # SOURCE_*
    "gate",              # GATE_*
    "gate_detail",       # the gate's own words, for the dashboard
    "direction",         # BUY | SELL | "" for a watchlist row
    "strategy",
    "pattern",
    "confidence",        # the score it got, or NaN when it was never scored
    "confidence_floor",  # the floor in force at the time
    "price_at_pick",
    "would_stop_at",     # the stop the bot's own rules would have set, or NaN
    "would_target_at",   # the take-profit it would have set, or NaN
]

# Which gate a skip reason from OrderExecutor belongs to. Matched as a substring
# of the reason, in this order, so the first match wins.
_REASON_TO_GATE: tuple[tuple[str, str], ...] = (
    ("in cooldown",            GATE_COOLDOWN),
    ("below re-entry bar",     GATE_REENTRY_BAR),
    ("skipping duplicate BUY", GATE_ALREADY_HOLDING),
    ("stale signal",           GATE_STALE_PRICE),
    ("would be short",         GATE_NO_POSITION),
    ("too small to trade",     GATE_TOO_SMALL),
)


def gate_for_reason(reason: str) -> str:
    """
    Classify an OrderExecutor skip reason.

    Args:
        reason: The sentence the executor returned.

    Returns:
        A GATE_* slug. GATE_OTHER when nothing matches, so a new skip reason is
        still recorded rather than dropped.
    """
    text = (reason or "").lower()
    for needle, gate in _REASON_TO_GATE:
        if needle.lower() in text:
            return gate
    return GATE_OTHER


def empty_log() -> pd.DataFrame:
    """Return an empty DataFrame with the near-miss schema."""
    return pd.DataFrame(columns=_COLS)


class NearMissLog:
    """
    Append-only record of declined picks, partitioned by month.

    One row per (ticker, gate, direction, day): the scoring pipeline runs every
    30 minutes and declines the same ticker for the same reason each time, so a
    repeat updates that row instead of adding another. Without that a single
    quiet day would write a few hundred rows that all say one thing.
    """

    def __init__(
        self,
        base_path: Optional[str] = None,
        sync_to_s3: bool | None = None,
        enabled: bool | None = None,
    ) -> None:
        self.config = get_config()
        base = base_path if base_path is not None else getattr(self.config.data, "storage_path", "./data")
        self.base = Path(base)
        self.dir = self.base / "analysis" / "near_miss"
        self._sync = self.config.data.sync_to_s3 if sync_to_s3 is None else sync_to_s3
        self._enabled = (
            enabled if enabled is not None
            # getattr on `.analysis` itself: an older src.config in memory has no
            # such section, and reading the log must not depend on it.
            else bool(getattr(getattr(self.config, "analysis", None),
                              "near_miss_log_enabled", False))
        )

    @property
    def enabled(self) -> bool:
        """Whether record() writes anything."""
        return self._enabled

    def path_for(self, when: datetime) -> Path:
        """
        Return the parquet path for a month.

        Args:
            when: Any timestamp in the month.

        Returns:
            Path to data/analysis/near_miss/YYYY-MM.parquet.
        """
        return self.dir / f"{when.strftime('%Y-%m')}.parquet"

    # ── Public API ────────────────────────────────────────────────────────────

    def record(
        self,
        ticker: str,
        gate: str,
        *,
        source: str = SOURCE_SIGNAL,
        gate_detail: str = "",
        direction: str = "",
        strategy: str = "",
        pattern: str = "",
        confidence: Optional[float] = None,
        price_at_pick: Optional[float] = None,
        would_stop_at: Optional[float] = None,
        would_target_at: Optional[float] = None,
        when: Optional[datetime] = None,
    ) -> bool:
        """
        Record one declined pick.

        Args:
            ticker: Symbol.
            gate: A GATE_* slug — what stopped it.
            source: SOURCE_* — where the pick came from.
            gate_detail: The gate's own sentence, shown on the dashboard.
            direction: BUY or SELL, empty for a comparison row.
            strategy: Strategy that fired, when there was one.
            pattern: Pattern name, when there was one.
            confidence: The score it got. None means it was never scored —
                stored as NaN and never read as a zero score.
            price_at_pick: Price at the moment it was declined. None when no
                price could be read; the row is still written, and scoring
                reports it as unmeasurable rather than inventing a price.
            would_stop_at: The stop the bot's rules would have set.
            would_target_at: The take-profit it would have set.
            when: Timestamp, defaults to now.

        Returns:
            True when a row was written or refreshed. Never raises — a logging
            failure must not touch the trading path.
        """
        if not self._enabled:
            return False

        try:
            now  = when or datetime.now(timezone.utc)
            day  = now.strftime("%Y-%m-%d")
            path = self.path_for(now)
            df   = self._load(path)

            floor = float(getattr(self.config.effective_risk, "min_confidence", 0.0) or 0.0)
            row = {
                "recorded_at":      now,
                "pick_date":        day,
                "ticker":           ticker,
                "source":           source,
                "gate":             gate,
                "gate_detail":      gate_detail,
                "direction":        direction,
                "strategy":         strategy,
                "pattern":          pattern,
                "confidence":       float("nan") if confidence is None else float(confidence),
                "confidence_floor": floor,
                "price_at_pick":    float("nan") if price_at_pick is None else float(price_at_pick),
                "would_stop_at":    float("nan") if would_stop_at is None else float(would_stop_at),
                "would_target_at":  float("nan") if would_target_at is None else float(would_target_at),
            }

            dup = pd.Series(False, index=df.index)
            if not df.empty:
                dup = (
                    (df["ticker"] == ticker)
                    & (df["gate"] == gate)
                    & (df["direction"] == direction)
                    & (df["pick_date"] == day)
                )

            if dup.any():
                idx = df.index[dup][-1]
                # Keep the FIRST price of the day: that is the price the bot
                # declined at, and the forward return is measured from it. The
                # later cycles are the same decision repeated.
                keep = {"price_at_pick", "would_stop_at", "would_target_at", "recorded_at"}
                for col, val in row.items():
                    if col not in keep:
                        df.loc[idx, col] = val
            else:
                df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)

            self._save(df, path)
            return True
        except Exception as exc:
            logger.warning(f"[NearMissLog] Could not record {ticker} ({gate}): {exc}")
            return False

    def load_all(self) -> pd.DataFrame:
        """
        Load every recorded month, oldest first.

        Returns:
            DataFrame with the near-miss schema, empty when nothing is recorded.
        """
        # Recorded by the bot, read by the dashboard on another machine.
        self._s3_sync()

        if not self.dir.exists():
            return empty_log()

        frames = [self._load(p) for p in sorted(self.dir.glob("*.parquet"))]
        frames = [f for f in frames if not f.empty]
        if not frames:
            return empty_log()

        df = pd.concat(frames, ignore_index=True)
        return df.sort_values("recorded_at").reset_index(drop=True)

    # ── Internal I/O ──────────────────────────────────────────────────────────

    def _load(self, path: Path) -> pd.DataFrame:
        if not path.exists():
            return empty_log()
        try:
            df = pd.read_parquet(path, engine="pyarrow")
            for col in _COLS:
                if col not in df.columns:
                    df[col] = None
            return df[_COLS]
        except Exception as exc:
            logger.warning(f"[NearMissLog] Could not read {path.name}: {exc}")
            return empty_log()

    def _save(self, df: pd.DataFrame, path: Path) -> None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(path, engine="pyarrow", compression="snappy", index=False)
            self._s3_upload(path)
        except Exception as exc:
            logger.error(f"[NearMissLog] Failed to save {path.name}: {exc}")

    def _s3_upload(self, path: Path) -> None:
        if not self._sync:
            return
        try:
            from src.ingestion.storage import ParquetStore
            ParquetStore(str(self.base))._s3_upload(path)
        except Exception as exc:
            logger.debug(f"[NearMissLog] S3 upload skipped: {exc}")

    def _s3_sync(self) -> None:
        """Pull recorded months from S3 before reading. Never raises."""
        if not self._sync:
            return
        try:
            from src.ingestion.storage import ParquetStore
            rel = self.dir.relative_to(self.base).as_posix()
            ParquetStore(str(self.base))._s3_sync_dir(rel)
        except Exception as exc:
            logger.debug(f"[NearMissLog] S3 sync skipped: {exc}")
