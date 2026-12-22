"""
discovery/universe_manager.py — Manages the dynamic ticker watchlist.
Persists to data/discovery/watchlist.parquet.
"""
from __future__ import annotations

from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd
from loguru import logger

from src.config import get_config
from src.discovery.stock_screener import ScreenedTicker


# Status values
STATUS_CANDIDATE = "CANDIDATE"
STATUS_WATCHLIST = "WATCHLIST"
STATUS_APPROVED  = "APPROVED"
STATUS_IGNORED   = "IGNORED"
STATUS_EXPIRED   = "EXPIRED"

# What add_candidates() did with a ticker, recorded per ticker in
# UniverseManager.last_outcome. Only the first three put a ticker on the
# watchlist that was not already there.
OUTCOME_ADDED            = "added"             # new row, waiting for approval
OUTCOME_AUTO_APPROVED    = "auto_approved"     # new row, approved on the spot
OUTCOME_PROMOTED         = "promoted"          # was a candidate, now approved
OUTCOME_REFRESHED        = "refreshed"         # already a candidate, figures updated
OUTCOME_HELD_BACK        = "held_back"         # found only by a shadowed source
OUTCOME_ALREADY_APPROVED = "already_approved"  # already trading
OUTCOME_IGNORED          = "ignored"           # a human said no to it

# The outcomes that mean "this ticker is newly on the watchlist".
OUTCOMES_NEW = (OUTCOME_ADDED, OUTCOME_AUTO_APPROVED, OUTCOME_PROMOTED)

# Schema columns
_SCHEMA_COLS = [
    "ticker", "company_name", "sector", "status",
    "added_at", "approved_at",
    "mention_spike", "avg_sentiment", "sources",
    "market_cap", "avg_volume", "latest_price",
    "signal_count", "notes",
    "discovery_score",
]


def _empty_df() -> pd.DataFrame:
    """Return empty DataFrame with the correct watchlist schema."""
    return pd.DataFrame(columns=_SCHEMA_COLS)


class UniverseManager:
    """
    Manages the dynamic ticker watchlist.
    Persists discovered candidates to data/discovery/watchlist.parquet.

    Approval is hybrid. With discovery.auto_approve true, a candidate is
    auto-approved only when its discovery score reaches
    discovery.auto_approve_min_score; weaker candidates are stored as
    CANDIDATE and wait for a human to click Approve in the dashboard. With
    auto_approve false, every candidate waits for a human, as before.

    Either way the discovery score is not trade confidence: an approved ticker
    still has to clear signals.min_confidence and every RiskManager rule before
    an order is placed.
    """

    def __init__(
        self,
        base_path: str = "./data",
        sync_to_s3: bool | None = None,
        auto_approve: bool | None = None,
        auto_approve_min_score: float | None = None,
        shadow_log_enabled: bool | None = None,
        shadow_sources: list[str] | None = None,
    ) -> None:
        self.config = get_config()
        self.base = Path(base_path)
        self.watchlist_path = self.base / "discovery" / "watchlist.parquet"
        self.watchlist_path.parent.mkdir(parents=True, exist_ok=True)
        self._sync = self.config.data.sync_to_s3 if sync_to_s3 is None else sync_to_s3
        self._auto_approve = auto_approve if auto_approve is not None else self.config.discovery.auto_approve
        self._auto_approve_min_score = (
            auto_approve_min_score
            if auto_approve_min_score is not None
            else getattr(self.config.discovery, "auto_approve_min_score", 0.0)
        )
        self._shadow_log_enabled = (
            shadow_log_enabled
            if shadow_log_enabled is not None
            else bool(getattr(self.config.discovery, "shadow_log_enabled", False))
        )
        self._shadow_sources = set(
            shadow_sources
            if shadow_sources is not None
            else (getattr(self.config.discovery, "shadow_sources", []) or [])
        )
        # What the most recent add_candidates() call did with each ticker it was
        # given: ticker -> one of OUTCOME_*. add_candidates returns only a count,
        # and that count mixes genuinely new rows with refreshed ones, so a
        # caller that wants to say WHICH tickers were added — the scan alert —
        # reads this instead of guessing from the number.
        self.last_outcome: dict[str, str] = {}

    # ── Shadow run ────────────────────────────────────────────────────────────

    def _is_shadow_only(self, st: ScreenedTicker) -> bool:
        """
        True when every source that found this candidate is a shadow source.

        A candidate another, non-shadow source also found is NOT held back —
        shadowing a new source must not suppress names the live sources find.

        Args:
            st: Screened candidate.

        Returns:
            Whether the candidate should be recorded but kept out of the universe.
        """
        if not self._shadow_sources:
            return False
        sources = set(getattr(st.trending_data, "sources", []) or [])
        if not sources:
            return False
        return sources.issubset(self._shadow_sources)

    # ── Approval gate ─────────────────────────────────────────────────────────

    def _candidate_score(self, st: ScreenedTicker) -> float:
        """
        Return the discovery score used by the approval gate.

        Prefers the score TrendScanner already computed. Falls back to
        mention_spike x source weight so a ScreenedTicker built outside
        TrendScanner.scan() is still scored the same way.

        Args:
            st: Screened candidate.

        Returns:
            Discovery score (>= 0.0).
        """
        tt = st.trending_data
        score = float(getattr(tt, "discovery_score", 0.0) or 0.0)
        if score > 0:
            return score

        weights = getattr(self.config.discovery, "source_weights", {}) or {}
        sources = list(getattr(tt, "sources", []) or [])
        weight  = max((float(weights.get(s, 1.0)) for s in sources), default=1.0)
        return float(getattr(tt, "mention_spike", 0.0) or 0.0) * weight

    def _should_auto_approve(self, st: ScreenedTicker) -> tuple[bool, float]:
        """
        Decide whether a candidate skips human approval.

        Args:
            st: Screened candidate.

        Returns:
            (auto_approve, discovery_score). auto_approve is True only when
            auto-approval is enabled AND the score reaches the configured cutoff.
        """
        score = self._candidate_score(st)
        if not self._auto_approve:
            return (False, score)
        return (score >= self._auto_approve_min_score, score)

    # ── Public API ────────────────────────────────────────────────────────────

    def add_candidates(
        self,
        screened: list[ScreenedTicker],
        per_ticker_alerts: bool = True,
    ) -> int:
        """
        Add passed screened tickers to the watchlist as CANDIDATE status.
        Skips if ticker already present with a non-EXPIRED status.

        Args:
            screened: List of ScreenedTicker from StockScreener.
            per_ticker_alerts: Send one notification per ticker added or
                promoted. Pass False when the caller sends its own summary of
                the whole scan, or the same event is announced twice.

        Returns:
            Count of new tickers added. Note this counts a re-trending candidate
            that was only refreshed as well, so it is a "surfaced" count rather
            than a count of new rows — read self.last_outcome for what actually
            happened to each ticker.
        """
        df = self._load()
        now = datetime.now(timezone.utc)
        added = 0
        changed: set[str] = set()
        self.last_outcome = {}

        # Shadow run: record what every source picked, then drop the candidates
        # that only a shadowed source found. Recording happens before the
        # approval gate so the log shows the picks as the scanner saw them.
        held_back = {st.ticker for st in screened if st.passed and self._is_shadow_only(st)}
        if self._shadow_log_enabled:
            try:
                from src.discovery.shadow_log import ShadowLog
                ShadowLog(base_path=str(self.base), sync_to_s3=self._sync).record(
                    screened, held_back_tickers=held_back
                )
            except Exception as exc:
                logger.warning(f"[UniverseManager] Shadow logging skipped: {exc}")

        for st in screened:
            if not st.passed:
                continue

            if st.ticker in held_back:
                logger.info(
                    f"[UniverseManager] {st.ticker} held back — found only by shadowed "
                    f"source(s) {','.join(st.trending_data.sources)}; recorded, not traded"
                )
                self.last_outcome[st.ticker] = OUTCOME_HELD_BACK
                continue

            if not df.empty:
                existing_mask = df["ticker"] == st.ticker
                if existing_mask.any():
                    existing_status = df.loc[existing_mask, "status"].iloc[-1]

                    if existing_status in (STATUS_APPROVED,):
                        # Already in the trading pipeline — don't touch it
                        logger.debug(f"[UniverseManager] {st.ticker} already APPROVED — skipping")
                        self.last_outcome[st.ticker] = OUTCOME_ALREADY_APPROVED
                        continue

                    if existing_status == STATUS_IGNORED:
                        # User explicitly ignored — respect that decision
                        logger.debug(f"[UniverseManager] {st.ticker} IGNORED by user — skipping")
                        self.last_outcome[st.ticker] = OUTCOME_IGNORED
                        continue

                    if existing_status == STATUS_CANDIDATE:
                        # Re-trending: refresh mention spike + sentiment so dashboard shows fresh data
                        auto, score = self._should_auto_approve(st)
                        idx = df.index[existing_mask][-1]
                        df.loc[idx, "mention_spike"]   = st.trending_data.mention_spike
                        df.loc[idx, "avg_sentiment"]   = st.trending_data.avg_sentiment
                        df.loc[idx, "sources"]         = ",".join(st.trending_data.sources)
                        df.loc[idx, "latest_price"]    = st.latest_price
                        df.loc[idx, "discovery_score"] = round(score, 3)

                        if auto:
                            # It was parked below the cutoff and has since trended
                            # harder — promote it rather than leave it waiting.
                            df.loc[idx, "status"]      = STATUS_APPROVED
                            df.loc[idx, "approved_at"] = now
                            logger.info(
                                f"[UniverseManager] {st.ticker} promoted CANDIDATE → APPROVED "
                                f"(score={score:.2f} now reaches cutoff "
                                f"{self._auto_approve_min_score:.2f})"
                            )
                            if per_ticker_alerts:
                                try:
                                    from src.notifications import notify
                                    notify(f"{st.ticker} auto-approved on re-scan "
                                           f"(score {score:.1f} reached the cutoff)",
                                           level="approval", ticker=st.ticker)
                                except Exception:
                                    pass
                            self.last_outcome[st.ticker] = OUTCOME_PROMOTED
                        else:
                            logger.debug(
                                f"[UniverseManager] {st.ticker} refreshed as CANDIDATE "
                                f"(spike={st.trending_data.mention_spike:.1f}x, score={score:.2f})"
                            )
                            self.last_outcome[st.ticker] = OUTCOME_REFRESHED
                        added += 1  # count as "surfaced" for the scan summary
                        changed.add(st.ticker)
                        continue

                    # STATUS_EXPIRED — fall through to re-add as fresh candidate

            sources_str = ",".join(st.trending_data.sources)
            auto, score = self._should_auto_approve(st)
            new_row = {
                "ticker":        st.ticker,
                "company_name":  st.company_name,
                "sector":        st.sector,
                "status":        STATUS_APPROVED if auto else STATUS_CANDIDATE,
                "added_at":      now,
                "approved_at":   now if auto else None,
                "mention_spike": st.trending_data.mention_spike,
                "avg_sentiment": st.trending_data.avg_sentiment,
                "sources":       sources_str,
                "market_cap":    st.market_cap,
                "avg_volume":    st.avg_volume_30d,
                "latest_price":  st.latest_price,
                "signal_count":  0,
                "notes":         "",
                "discovery_score": round(score, 3),
            }

            df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
            added += 1
            changed.add(st.ticker)
            self.last_outcome[st.ticker] = (
                OUTCOME_AUTO_APPROVED if auto else OUTCOME_ADDED
            )
            status_label = "auto-approved" if auto else "candidate"
            logger.info(f"[UniverseManager] Added {status_label}: {st.ticker} "
                        f"(spike={st.trending_data.mention_spike:.1f}x, "
                        f"score={score:.2f}, cutoff={self._auto_approve_min_score:.2f})")

            if not per_ticker_alerts:
                continue

            try:
                from src.notifications import notify
                if auto:
                    notify(f"{st.ticker} auto-approved for trading "
                           f"(score {score:.1f}, {st.trending_data.mention_spike:.1f}x spike, "
                           f"sentiment {st.trending_data.avg_sentiment:+.2f})",
                           level="approval", ticker=st.ticker)
                elif self._auto_approve:
                    notify(f"{st.ticker} needs approval — score {score:.1f} is below the "
                           f"auto-approve cutoff {self._auto_approve_min_score:.1f} "
                           f"({st.trending_data.mention_spike:.1f}x spike)",
                           level="approval", ticker=st.ticker)
                else:
                    notify(f"{st.ticker} needs approval "
                           f"(score {score:.1f}, {st.trending_data.mention_spike:.1f}x spike)",
                           level="approval", ticker=st.ticker)
            except Exception:
                pass

        if added > 0:
            self._save(df, changed=changed)

        return added

    def approve(self, ticker: str) -> bool:
        """
        Approve a ticker for the trading universe.
        Sets status=APPROVED and approved_at=now.

        Args:
            ticker: Stock symbol to approve.

        Returns:
            True if found and updated, False otherwise.
        """
        df = self._load()
        if df.empty:
            return False

        mask = df["ticker"] == ticker
        if not mask.any():
            logger.warning(f"[UniverseManager] approve: ticker {ticker} not found")
            return False

        df.loc[mask, "status"]      = STATUS_APPROVED
        df.loc[mask, "approved_at"] = datetime.now(timezone.utc)
        self._save(df, changed={ticker})
        logger.info(f"[UniverseManager] Approved: {ticker}")
        try:
            from src.notifications import notify
            notify(f"✅ {ticker} approved — added to trading universe", level="approval", ticker=ticker)
        except Exception:
            pass
        return True

    def ignore(self, ticker: str) -> bool:
        """
        Mark a ticker as IGNORED to exclude from future candidates.

        Args:
            ticker: Stock symbol to ignore.

        Returns:
            True if found and updated, False otherwise.
        """
        df = self._load()
        if df.empty:
            return False

        mask = df["ticker"] == ticker
        if not mask.any():
            logger.warning(f"[UniverseManager] ignore: ticker {ticker} not found")
            return False

        df.loc[mask, "status"] = STATUS_IGNORED
        self._save(df, changed={ticker})
        logger.info(f"[UniverseManager] Ignored: {ticker}")
        try:
            from src.notifications import notify
            notify(f"🚫 {ticker} ignored — excluded from future candidates", level="warning", ticker=ticker)
        except Exception:
            pass
        return True

    def expire_old(self, days: int = 14) -> int:
        """
        Expire CANDIDATE rows older than `days` days.

        Args:
            days: Age threshold in days.

        Returns:
            Count of rows expired.
        """
        df = self._load()
        if df.empty:
            return 0

        cutoff = datetime.now(timezone.utc) - timedelta(days=days)

        # Ensure added_at is tz-aware
        df["added_at"] = pd.to_datetime(df["added_at"], utc=True)

        mask = (df["status"] == STATUS_CANDIDATE) & (df["added_at"] < cutoff)
        count = int(mask.sum())

        if count > 0:
            df.loc[mask, "status"] = STATUS_EXPIRED
            self._save(df, changed=set(df.loc[mask, "ticker"].tolist()))
            logger.info(f"[UniverseManager] Expired {count} stale candidates")

        return count

    def get_tradeable_universe(self) -> list[str]:
        """
        Return the full tradeable universe: config assets + APPROVED tickers.

        Returns:
            Deduplicated list of ticker symbols.
        """
        base = list(self.config.assets.all_tradeable)
        df   = self._load()

        if not df.empty:
            approved = df[df["status"] == STATUS_APPROVED]["ticker"].tolist()
            base = list(dict.fromkeys(base + approved))  # deduplicate preserving order

        return base

    def get_watchlist(self, status_filter: Optional[str] = None) -> pd.DataFrame:
        """
        Load the watchlist, optionally filtered by status.

        Args:
            status_filter: One of CANDIDATE | WATCHLIST | APPROVED | IGNORED | EXPIRED.
                           None returns all rows.

        Returns:
            DataFrame (empty if file doesn't exist).
        """
        df = self._load()
        if df.empty:
            return df

        if status_filter is not None:
            df = df[df["status"] == status_filter].reset_index(drop=True)

        return df

    def get_stats(self) -> dict:
        """
        Return counts by status and approval rate.

        Returns:
            Dict with keys: total, candidate, watchlist, approved, ignored, expired, approval_rate
        """
        df = self._load()
        if df.empty:
            return {
                "total":         0,
                "candidate":     0,
                "watchlist":     0,
                "approved":      0,
                "ignored":       0,
                "expired":       0,
                "approval_rate": 0.0,
            }

        counts = df["status"].value_counts().to_dict()
        total    = len(df)
        approved = counts.get(STATUS_APPROVED,  0)
        ignored  = counts.get(STATUS_IGNORED,   0)
        decided  = approved + ignored
        approval_rate = (approved / decided) if decided > 0 else 0.0

        return {
            "total":         total,
            "candidate":     counts.get(STATUS_CANDIDATE, 0),
            "watchlist":     counts.get(STATUS_WATCHLIST, 0),
            "approved":      approved,
            "ignored":       ignored,
            "expired":       counts.get(STATUS_EXPIRED,  0),
            "approval_rate": round(approval_rate, 3),
        }

    # ── Internal I/O ──────────────────────────────────────────────────────────

    def _load(self) -> pd.DataFrame:
        """
        Load watchlist.parquet — pulls from S3 if missing locally, and re-checks
        S3 for a newer copy when this process is a reader (the dashboard).
        """
        self._s3_download()

        if not self.watchlist_path.exists():
            return _empty_df()

        try:
            df = pd.read_parquet(self.watchlist_path, engine="pyarrow")
            for col in _SCHEMA_COLS:
                if col not in df.columns:
                    df[col] = None
            return df[_SCHEMA_COLS]
        except Exception as e:
            logger.warning(f"[UniverseManager] Failed to load watchlist: {e}")
            return _empty_df()

    def _save(self, df: pd.DataFrame, changed: Optional[set[str]] = None) -> None:
        """
        Save watchlist.parquet locally and upload to S3, merging first.

        The watchlist is one object written from two places: the bot's scans and
        the dashboard's Approve / Ignore / Remove buttons. Writing a whole frame
        over the shared object replaces every row the other side added — a
        dashboard approval could wipe a scan's new candidates, and a scan could
        wipe the approval. So the rows this call changed are re-applied on top of
        the current S3 copy, and everything else in S3 is kept.

        Args:
            df:      The full watchlist as this process now believes it.
            changed: Tickers this call actually modified. Without it the frame is
                     written as-is (no merge), which is only safe when nothing
                     else can be writing.
        """
        try:
            upload = True
            if changed:
                df, upload = self._merge_with_remote(df, changed)

            self.watchlist_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(
                self.watchlist_path,
                engine="pyarrow",
                compression="snappy",
                index=False,
            )
            logger.debug(f"[UniverseManager] Saved watchlist ({len(df)} rows) → {self.watchlist_path}")
            if upload:
                self._s3_upload()
            else:
                logger.warning(
                    "[UniverseManager] Skipping watchlist upload — S3 copy "
                    "unreadable, not overwriting it. Change kept locally."
                )
        except Exception as e:
            logger.error(f"[UniverseManager] Failed to save watchlist: {e}")

    def _merge_with_remote(
        self, df: pd.DataFrame, changed: set[str]
    ) -> tuple[pd.DataFrame, bool]:
        """
        Re-apply the changed rows on top of the current S3 watchlist.

        Args:
            df:      This process's full watchlist, already edited.
            changed: Tickers whose rows in df must win.

        Returns:
            (merged frame, safe_to_upload). safe_to_upload is False when the S3
            copy exists but could not be read, in which case uploading would
            replace rows this process never saw.
        """
        if not self._sync:
            return df, True

        store = self._store()
        if store is None:
            return df, True

        try:
            remote, status = store.s3_read_parquet(self.watchlist_path)
        except Exception as e:
            logger.warning(f"[UniverseManager] Watchlist read from S3 failed: {e}")
            return df, False

        if status == "error":
            return df, False
        if status != "ok" or remote.empty:
            return df, True

        for col in _SCHEMA_COLS:
            if col not in remote.columns:
                remote[col] = None
        remote = remote[_SCHEMA_COLS]

        mine = df[df["ticker"].isin(changed)]
        theirs = remote[~remote["ticker"].isin(changed)]
        others = df[~df["ticker"].isin(changed) & ~df["ticker"].isin(remote["ticker"])]

        merged = pd.concat([theirs, others, mine], ignore_index=True)
        merged = merged.drop_duplicates(subset=["ticker"], keep="last")
        logger.debug(
            f"[UniverseManager] Merged watchlist: {len(remote)} in S3 + "
            f"{len(changed)} changed here → {len(merged)} rows"
        )
        return merged.reset_index(drop=True), True

    def _store(self):
        """ParquetStore for the S3 sync, or None if it cannot be built."""
        try:
            from src.ingestion.storage import ParquetStore
            return ParquetStore(str(self.watchlist_path.parent.parent))
        except Exception as e:
            logger.debug(f"[UniverseManager] No store for watchlist sync: {e}")
            return None

    def _s3_upload(self) -> None:
        """Upload watchlist to S3 if sync is enabled."""
        if not self._sync:
            return
        store = self._store()
        if store is None:
            return
        try:
            store._s3_upload(self.watchlist_path)
        except Exception as e:
            logger.debug(f"[UniverseManager] S3 upload skipped: {e}")

    def _s3_download(self) -> None:
        """
        Pull the watchlist from S3 when it is missing locally, and — for a
        reader such as the dashboard — when the S3 copy is newer.
        """
        if not self._sync:
            return
        store = self._store()
        if store is None:
            return
        try:
            store._s3_download(self.watchlist_path)
        except Exception as e:
            logger.debug(f"[UniverseManager] S3 download skipped: {e}")
