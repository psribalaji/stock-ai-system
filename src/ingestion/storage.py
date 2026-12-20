"""
storage.py — Parquet-based data store.
All read/write operations for OHLCV, signals, news, and audit data go here.
No database required — Parquet files are faster for time-series analytics
and cost a fraction of RDS.
"""
from __future__ import annotations
import io
import os
import time
from pathlib import Path
from datetime import date, datetime, timezone
from typing import Iterable, Optional
import pandas as pd
from loguru import logger


# ── Freshness of reads ────────────────────────────────────────────
#
# A reader (the dashboard) and a writer (the bot) run on different machines and
# share the S3 objects. The reader's container keeps its own local copies, and
# the old rule — download only what is missing locally — meant that today's
# signals file, this month's audit file and the watchlist went stale for the
# life of that container: fetched once, never looked at again.
#
# refresh_reads=True makes a store re-check S3 before a read, at most once per
# _REFRESH_TTL_S per object, and replace the local copy only when the remote one
# is genuinely newer. The check is a HEAD (ETag + LastModified), not a download.
# Default False, so the bot's own reads are unchanged: it is the writer, and its
# local copy is the newest there is.
_REFRESH_TTL_S = 60.0

# key → {"checked_at": monotonic seconds, "etag": str}. Module level so it is
# shared by every store in the process; Streamlit rebuilds these objects freely.
_REMOTE_CHECKS: dict[str, dict] = {}


def invalidate_refresh_cache() -> None:
    """Forget every recorded S3 check, so the next read re-checks immediately."""
    _REMOTE_CHECKS.clear()


# Public: the dashboard switches reader mode on by setting this variable. It is
# part of the contract between the two packages, so it is not underscored.
# _REFRESH_ENV_VAR stays as an alias for anything that imported the old name.
REFRESH_ENV_VAR = "STOCKAI_S3_REFRESH_READS"
_REFRESH_ENV_VAR = REFRESH_ENV_VAR

_ON_VALUES = {"1", "on", "true", "yes"}


def _env_refresh_reads() -> bool:
    """Process-wide default for refresh_reads, set by the dashboard at startup."""
    return os.environ.get(REFRESH_ENV_VAR, "").strip().lower() in _ON_VALUES


class ParquetStore:
    """
    Handles all Parquet storage — local disk with optional S3 sync.

    When sync_to_s3=True (set in config.yaml):
      - Every save uploads to S3 after writing locally
      - Every load pulls from S3 if the local file is missing

    Directory structure:
      data/
        raw/       TICKER.parquet        — OHLCV price data
        signals/   YYYY-MM-DD.parquet   — Daily signals
        news/      TICKER_YYYY-MM.parquet — News cache
        audit/     YYYY-MM.parquet      — Trade audit log
    """

    def __init__(
        self,
        base_path: str = "./data",
        sync_to_s3: bool | None = None,
        refresh_reads: bool | None = None,
    ):
        self.base = Path(base_path)
        self._init_dirs()

        from src.config import get_config
        cfg = get_config()
        # sync_to_s3 param overrides config — used by tests to disable S3
        self._sync        = cfg.data.sync_to_s3 if sync_to_s3 is None else sync_to_s3
        self._bucket      = cfg.s3_bucket_effective   # live bucket when mode=live
        self._prefix      = cfg.data.s3_prefix.rstrip("/")
        self._s3 = None  # lazy — created on first use
        # Readers (the dashboard) re-check S3 before a read; the writer does not.
        self._refresh_reads = (
            _env_refresh_reads() if refresh_reads is None else bool(refresh_reads)
        )

    def _init_dirs(self) -> None:
        for subdir in ["raw", "signals", "news", "audit", "discovery"]:
            (self.base / subdir).mkdir(parents=True, exist_ok=True)

    # ── S3 helpers ────────────────────────────────────────────────

    def _get_s3(self):
        """Return a boto3 S3 client, refreshing role credentials if expired."""
        import boto3, os
        from datetime import datetime, timezone
        from src.secrets import Secrets, _load_dotenv
        _load_dotenv()

        role_arn = Secrets.aws_role_arn()
        region   = os.environ.get("AWS_REGION", "us-east-1")

        if role_arn:
            # Re-assume role if no client or credentials expire within 5 minutes
            now = datetime.now(timezone.utc)
            expiry = getattr(self, "_s3_creds_expiry", None)
            if self._s3 is None or (expiry and (expiry - now).total_seconds() < 300):
                try:
                    sts   = boto3.client("sts", region_name=region)
                    creds = sts.assume_role(
                        RoleArn=role_arn,
                        RoleSessionName="stockai-parquet-store",
                        DurationSeconds=3600,
                    )["Credentials"]
                    self._s3 = boto3.client(
                        "s3",
                        region_name=region,
                        aws_access_key_id=creds["AccessKeyId"],
                        aws_secret_access_key=creds["SecretAccessKey"],
                        aws_session_token=creds["SessionToken"],
                    )
                    self._s3_creds_expiry = creds["Expiration"]
                    logger.debug("[S3] Role credentials refreshed")
                except Exception as e:
                    logger.error(f"[S3] Failed to assume role: {e}")
                    raise
        else:
            if self._s3 is None:
                self._s3 = boto3.client("s3", region_name=region)

        return self._s3

    def _s3_key(self, local_path: Path) -> str:
        """Convert a local path to an S3 key."""
        rel = local_path.relative_to(self.base)
        return f"{self._prefix}/{rel}"

    def _s3_upload(self, local_path: Path) -> None:
        """Upload a local file to S3. Silently skips if sync disabled."""
        if not self._sync:
            return
        try:
            key = self._s3_key(local_path)
            self._get_s3().upload_file(str(local_path), self._bucket, key)
            logger.debug(f"[S3] Uploaded → s3://{self._bucket}/{key}")
        except Exception as e:
            logger.warning(f"[S3] Upload failed for {local_path.name}: {e}")
            try:
                from src.notifications import notify
                notify(f"S3 upload failed: {local_path.name} — {e}", level="warning")
            except Exception:
                pass

    def _s3_download(self, local_path: Path, refresh: bool | None = None) -> None:
        """
        Download a single file from S3 if missing locally.

        Args:
            local_path: File to fetch.
            refresh:    Also re-check an existing local file against S3 and
                        replace it when the remote copy is newer. Defaults to
                        the store's refresh_reads setting.
        """
        if not self._sync:
            return
        if refresh is None:
            refresh = self._refresh_reads
        if local_path.exists():
            if refresh:
                self.s3_refresh(local_path)
            return
        try:
            key = self._s3_key(local_path)
            local_path.parent.mkdir(parents=True, exist_ok=True)
            self._get_s3().download_file(self._bucket, key, str(local_path))
            logger.debug(f"[S3] Downloaded ← s3://{self._bucket}/{key}")
        except Exception as e:
            logger.debug(f"[S3] Not found in S3 or download failed for {local_path.name}: {e}")

    def s3_refresh(
        self,
        local_path: Path,
        max_age_s: float | None = None,
        force: bool = False,
    ) -> bool:
        """
        Re-check one object in S3 and replace the local copy if it is older.

        Cheap by design: a HEAD at most once per max_age_s per object, and a
        download only when the ETag has changed AND the remote object is newer
        than the local file. That last condition matters on the writer's own
        machine — a local file it just wrote must never be replaced by an older
        remote copy.

        Args:
            local_path: Local path whose S3 key should be checked.
            max_age_s:  How long a previous check stays good. Default 60s.
            force:      Ignore the recorded check and HEAD again.

        Returns:
            True if the local file was replaced from S3.
        """
        if not self._sync:
            return False

        key = self._s3_key(local_path)
        ttl = _REFRESH_TTL_S if max_age_s is None else max_age_s
        now = time.monotonic()
        seen = _REMOTE_CHECKS.get(key)

        if (
            not force
            and seen is not None
            and (now - seen["checked_at"]) < ttl
            and local_path.exists()
        ):
            return False

        try:
            head = self._get_s3().head_object(Bucket=self._bucket, Key=key)
        except Exception as e:
            if not self._is_missing_key_error(e):
                logger.debug(f"[S3] Freshness check failed for {key}: {e}")
            _REMOTE_CHECKS[key] = {"checked_at": now, "etag": (seen or {}).get("etag", "")}
            return False

        etag = str(head.get("ETag", "")).strip('"')
        remote_mtime = head.get("LastModified")
        _REMOTE_CHECKS[key] = {"checked_at": now, "etag": etag}

        if local_path.exists():
            if seen is not None and seen.get("etag") == etag:
                return False  # unchanged since the last look
            if remote_mtime is not None:
                local_mtime = datetime.fromtimestamp(
                    local_path.stat().st_mtime, tz=timezone.utc
                )
                if local_mtime >= remote_mtime:
                    # Local copy is the newer one — this process wrote it.
                    return False

        try:
            local_path.parent.mkdir(parents=True, exist_ok=True)
            self._get_s3().download_file(self._bucket, key, str(local_path))
            logger.debug(f"[S3] Refreshed ← s3://{self._bucket}/{key}")
            return True
        except Exception as e:
            logger.warning(f"[S3] Refresh download failed for {key}: {e}")
            return False

    def s3_latest_modified(self, subdirs: Iterable[str]) -> Optional[datetime]:
        """
        Newest LastModified across the given S3 subdirectories.

        Used by the dashboard to say when the bot last wrote anything. Returns
        None when S3 sync is off, nothing is there, or S3 cannot be reached —
        the caller shows "unknown" rather than a wrong time.
        """
        if not self._sync:
            return None
        newest: Optional[datetime] = None
        try:
            paginator = self._get_s3().get_paginator("list_objects_v2")
            for subdir in subdirs:
                prefix = f"{self._prefix}/{subdir}/"
                for page in paginator.paginate(Bucket=self._bucket, Prefix=prefix):
                    for obj in page.get("Contents", []):
                        ts = obj.get("LastModified")
                        if ts is not None and (newest is None or ts > newest):
                            newest = ts
        except Exception as e:
            logger.debug(f"[S3] Could not list for freshness: {e}")
            return newest
        return newest

    def s3_read_parquet(self, local_path: Path) -> tuple[pd.DataFrame, str]:
        """
        Read the S3 copy of a file into a DataFrame without touching the local one.

        Used by writers that share an object with another machine and must merge
        rather than overwrite. The status lets the caller tell "there is nothing
        in S3 yet" (safe to upload) from "S3 could not be read" (NOT safe to
        upload — uploading would replace rows this process never saw).

        Args:
            local_path: Local path whose S3 key should be read.

        Returns:
            (DataFrame, status) where status is one of:
              "disabled" — S3 sync is off, nothing was read
              "missing"  — no such object in S3 yet
              "ok"       — object read into the DataFrame
              "error"    — S3 was unreachable or the object was unreadable
            The DataFrame is empty for every status but "ok".
        """
        if not self._sync:
            return pd.DataFrame(), "disabled"

        key = self._s3_key(local_path)
        try:
            obj = self._get_s3().get_object(Bucket=self._bucket, Key=key)
            body = obj["Body"].read()
        except Exception as e:
            if self._is_missing_key_error(e):
                logger.debug(f"[S3] No object yet at s3://{self._bucket}/{key}")
                return pd.DataFrame(), "missing"
            logger.warning(f"[S3] Read failed for {key}: {e}")
            return pd.DataFrame(), "error"

        try:
            df = pd.read_parquet(io.BytesIO(body), engine="pyarrow")
        except Exception as e:
            logger.warning(f"[S3] Could not parse {key}: {e}")
            return pd.DataFrame(), "error"

        logger.debug(f"[S3] Read {len(df)} rows ← s3://{self._bucket}/{key}")
        return df, "ok"

    @staticmethod
    def _is_missing_key_error(exc: Exception) -> bool:
        """True when an S3 exception means 'the object does not exist'."""
        code = ""
        response = getattr(exc, "response", None)
        if isinstance(response, dict):
            error = response.get("Error") or {}
            code = str(error.get("Code", ""))
            if not code:
                meta = response.get("ResponseMetadata") or {}
                code = str(meta.get("HTTPStatusCode", ""))
        return code in {"NoSuchKey", "404", "NoSuchBucket"} or (
            exc.__class__.__name__ in {"NoSuchKey", "ClientError404"}
        )

    def _s3_sync_dir(self, subdir: str, refresh: bool | None = None) -> None:
        """
        Download files in an S3 prefix that are missing locally.

        With refresh on (a reader), also replace local files whose remote copy
        has changed since the last look — otherwise today's signals file and this
        month's audit file are fetched once and never looked at again. The
        listing itself is throttled to one call per _REFRESH_TTL_S per prefix.

        Args:
            subdir:  Subdirectory under the storage root, e.g. "signals".
            refresh: Re-check files that already exist locally. Defaults to the
                     store's refresh_reads setting.
        """
        if not self._sync:
            return
        if refresh is None:
            refresh = self._refresh_reads

        s3_prefix = f"{self._prefix}/{subdir}/"
        if refresh:
            now = time.monotonic()
            seen = _REMOTE_CHECKS.get(s3_prefix)
            if seen is not None and (now - seen["checked_at"]) < _REFRESH_TTL_S:
                return
            _REMOTE_CHECKS[s3_prefix] = {"checked_at": now, "etag": ""}

        try:
            paginator = self._get_s3().get_paginator("list_objects_v2")
            for page in paginator.paginate(Bucket=self._bucket, Prefix=s3_prefix):
                for obj in page.get("Contents", []):
                    key = obj["Key"]
                    filename = key.split("/")[-1]
                    if not filename.endswith(".parquet"):
                        continue
                    local_path = self.base / subdir / filename
                    if not local_path.exists():
                        local_path.parent.mkdir(parents=True, exist_ok=True)
                        self._get_s3().download_file(self._bucket, key, str(local_path))
                        _REMOTE_CHECKS[key] = {
                            "checked_at": time.monotonic(),
                            "etag": str(obj.get("ETag", "")).strip('"'),
                        }
                        logger.debug(f"[S3] Downloaded ← s3://{self._bucket}/{key}")
                    elif refresh and self._remote_is_newer(local_path, obj):
                        self._get_s3().download_file(self._bucket, key, str(local_path))
                        _REMOTE_CHECKS[key] = {
                            "checked_at": time.monotonic(),
                            "etag": str(obj.get("ETag", "")).strip('"'),
                        }
                        logger.debug(f"[S3] Refreshed ← s3://{self._bucket}/{key}")
        except Exception as e:
            logger.debug(f"[S3] Dir sync failed for {subdir}: {e}")

    @staticmethod
    def _remote_is_newer(local_path: Path, obj: dict) -> bool:
        """True when a listed S3 object has changed and is newer than the local file."""
        key = obj.get("Key", "")
        etag = str(obj.get("ETag", "")).strip('"')
        seen = _REMOTE_CHECKS.get(key)
        if seen is not None and seen.get("etag") == etag:
            return False
        remote_mtime = obj.get("LastModified")
        if remote_mtime is None:
            return False
        try:
            local_mtime = datetime.fromtimestamp(
                local_path.stat().st_mtime, tz=timezone.utc
            )
        except OSError:
            return True
        return remote_mtime > local_mtime

    # ── OHLCV ────────────────────────────────────────────────────

    def save_ohlcv(self, ticker: str, df: pd.DataFrame) -> Path:
        """
        Save OHLCV data. Merges with existing data to avoid duplicates.
        Files partitioned by ticker (one file per ticker, all years).
        """
        if df.empty:
            logger.warning(f"Empty DataFrame for {ticker} — skipping save")
            return Path()

        df = self._normalize_ohlcv(df, ticker)
        path = self.base / "raw" / f"{ticker}.parquet"

        if path.exists():
            existing = pd.read_parquet(path)
            combined = pd.concat([existing, df]).drop_duplicates(
                subset=["timestamp"]
            ).sort_values("timestamp")
        else:
            combined = df

        combined.to_parquet(path, engine="pyarrow", compression="snappy", index=False)
        logger.info(f"Saved {len(combined)} rows for {ticker} → {path}")
        self._s3_upload(path)
        return path

    def load_ohlcv(
        self,
        ticker: str,
        start: Optional[date] = None,
        end: Optional[date] = None,
    ) -> pd.DataFrame:
        """Load OHLCV for a ticker with optional date range filter."""
        path = self.base / "raw" / f"{ticker}.parquet"
        self._s3_download(path)
        if not path.exists():
            logger.warning(f"No OHLCV data found for {ticker}")
            return pd.DataFrame()

        df = pd.read_parquet(path, engine="pyarrow")
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

        # Convert nullable Int64 volume to float64 so pandas-ta can handle NA values
        if "volume" in df.columns:
            df["volume"] = df["volume"].astype("float64")

        if start:
            df = df[df["timestamp"].dt.date >= start]
        if end:
            df = df[df["timestamp"].dt.date <= end]

        return df.sort_values("timestamp").reset_index(drop=True)

    def load_ohlcv_multi(
        self,
        tickers: list[str],
        start: Optional[date] = None,
        end: Optional[date] = None,
    ) -> dict[str, pd.DataFrame]:
        """Load OHLCV for multiple tickers at once."""
        return {t: self.load_ohlcv(t, start, end) for t in tickers}

    # ── SIGNALS ──────────────────────────────────────────────────

    def save_signals(self, df: pd.DataFrame, signal_date: Optional[date] = None) -> Path:
        """Save signals for a given date."""
        if df.empty:
            return Path()
        d = signal_date or date.today()
        path = self.base / "signals" / f"{d.isoformat()}.parquet"
        df.to_parquet(path, engine="pyarrow", compression="snappy", index=False)
        logger.info(f"Saved {len(df)} signals → {path}")
        self._s3_upload(path)
        return path

    def load_signals(
        self,
        start: Optional[date] = None,
        end: Optional[date] = None,
    ) -> pd.DataFrame:
        """Load all signals across a date range."""
        sig_dir = self.base / "signals"
        self._s3_sync_dir("signals")
        files = sorted(sig_dir.glob("*.parquet"))
        if not files:
            return pd.DataFrame()

        dfs = []
        for f in files:
            file_date = date.fromisoformat(f.stem)
            if start and file_date < start:
                continue
            if end and file_date > end:
                continue
            dfs.append(pd.read_parquet(f))

        if not dfs:
            return pd.DataFrame()
        return pd.concat(dfs).sort_values("timestamp").reset_index(drop=True)

    # ── NEWS ─────────────────────────────────────────────────────

    def save_news(self, ticker: str, df: pd.DataFrame) -> Path:
        """Cache news articles for a ticker, partitioned by month."""
        if df.empty:
            return Path()
        month = datetime.now().strftime("%Y-%m")
        path = self.base / "news" / f"{ticker}_{month}.parquet"
        if path.exists():
            existing = pd.read_parquet(path)
            df = pd.concat([existing, df]).drop_duplicates(subset=["id"])
        df.to_parquet(path, engine="pyarrow", compression="snappy", index=False)
        self._s3_upload(path)
        return path

    def load_news(self, ticker: str, days_back: int = 7) -> pd.DataFrame:
        """Load recent news for a ticker."""
        news_dir = self.base / "news"
        self._s3_sync_dir("news")
        files = sorted(news_dir.glob(f"{ticker}_*.parquet"))
        if not files:
            return pd.DataFrame()
        # Load last 2 monthly files to be safe
        dfs = [pd.read_parquet(f) for f in files[-2:]]
        df = pd.concat(dfs).drop_duplicates(subset=["id"])
        cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days_back)
        if "datetime" in df.columns:
            df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
            df = df[df["datetime"] >= cutoff]
        return df.sort_values("datetime", ascending=False).reset_index(drop=True)

    # ── AUDIT LOG ────────────────────────────────────────────────

    def save_audit(self, df: pd.DataFrame) -> Path:
        """Append trade records to the monthly audit log."""
        if df.empty:
            return Path()
        month = datetime.now().strftime("%Y-%m")
        path = self.base / "audit" / f"{month}.parquet"
        if path.exists():
            existing = pd.read_parquet(path)
            df = pd.concat([existing, df]).drop_duplicates(subset=["trade_id"])
        df.to_parquet(path, engine="pyarrow", compression="snappy", index=False)
        logger.info(f"Audit log updated → {path}")
        self._s3_upload(path)
        return path

    def load_audit(
        self,
        start: Optional[date] = None,
        end: Optional[date] = None,
    ) -> pd.DataFrame:
        """Load audit log across months."""
        audit_dir = self.base / "audit"
        self._s3_sync_dir("audit")
        files = sorted(audit_dir.glob("*.parquet"))
        if not files:
            return pd.DataFrame()
        dfs = [pd.read_parquet(f) for f in files]
        df = pd.concat(dfs).drop_duplicates(subset=["trade_id"])
        df["timestamp_submitted"] = pd.to_datetime(df["timestamp_submitted"], utc=True)
        if start:
            df = df[df["timestamp_submitted"].dt.date >= start]
        if end:
            df = df[df["timestamp_submitted"].dt.date <= end]
        return df.sort_values("timestamp_submitted", ascending=False).reset_index(drop=True)

    def close_open_trade(
        self,
        ticker: str,
        exit_price: float,
        close_reason: str,
    ) -> bool:
        """
        Find the most recent submitted BUY for ticker and write exit data in-place.

        Searches monthly parquet files newest-first so it finds recent trades fast.
        Uses fill_price (actual Alpaca fill) as the entry basis when available,
        falling back to the signal entry_price.

        Returns True if a matching open trade was found and updated.
        """
        from datetime import timezone
        audit_dir = self.base / "audit"
        self._s3_sync_dir("audit")

        for path in sorted(audit_dir.glob("*.parquet"), reverse=True):
            df = pd.read_parquet(path)
            if df.empty or "ticker" not in df.columns:
                continue

            mask = (
                (df["ticker"] == ticker)
                & (df["status"] == "submitted")
                & (df["direction"] == "BUY")
            )
            candidates = df[mask]
            if candidates.empty:
                continue

            if "timestamp_submitted" in df.columns:
                idx = pd.to_datetime(candidates["timestamp_submitted"]).sort_values(
                    ascending=False
                ).index[0]
            else:
                idx = candidates.index[0]

            row = df.loc[idx]
            fill = float(row["fill_price"]) if "fill_price" in row and row["fill_price"] else 0.0
            entry = fill or float(row["entry_price"])
            pnl_pct = (exit_price - entry) / entry if entry > 0 else 0.0

            df.loc[idx, "status"]       = "closed"
            df.loc[idx, "exit_price"]   = round(exit_price, 4)
            df.loc[idx, "pnl_pct"]      = round(pnl_pct, 6)
            df.loc[idx, "close_reason"] = close_reason
            df.loc[idx, "closed_at"]    = datetime.now(timezone.utc).isoformat()
            # Record win/loss outcome so the ConfidenceScorer can learn real
            # win rates from history instead of relying on seed defaults forever.
            df.loc[idx, "outcome"]      = "WIN" if pnl_pct > 0 else "LOSS"

            df.to_parquet(path, engine="pyarrow", compression="snappy", index=False)
            self._s3_upload(path)
            logger.info(
                f"[ParquetStore] Trade closed — {ticker}: "
                f"exit=${exit_price:.2f}, pnl={pnl_pct:+.2%}, reason={close_reason}"
            )
            return True

        logger.warning(f"[ParquetStore] No open submitted BUY found for {ticker}")
        return False

    def get_open_trade_tickers(self) -> set[str]:
        """Return the set of tickers that have a submitted (open) BUY in the audit log."""
        audit = self.load_audit()
        if audit.empty or "status" not in audit.columns:
            return set()
        open_buys = audit[
            (audit["status"] == "submitted") & (audit["direction"] == "BUY")
        ]
        return set(open_buys["ticker"].unique())

    def get_open_trade_entries(self) -> dict[str, "pd.Timestamp"]:
        """
        Map each open (submitted) BUY ticker to its most recent entry timestamp.

        Used by the broker-closed detector so an exit is only recorded when a SELL
        fill post-dates the entry — a stale SELL from an earlier round-trip must
        not close a position that is still held.
        """
        audit = self.load_audit()
        if audit.empty or "status" not in audit.columns:
            return {}
        open_buys = audit[
            (audit["status"] == "submitted") & (audit["direction"] == "BUY")
        ].copy()
        if open_buys.empty:
            return {}
        open_buys["timestamp_submitted"] = pd.to_datetime(
            open_buys["timestamp_submitted"], utc=True
        )
        return (
            open_buys.groupby("ticker")["timestamp_submitted"].max().to_dict()
        )

    # ── DATA VALIDATION ──────────────────────────────────────────

    def validate_ohlcv(self, df: pd.DataFrame, ticker: str) -> dict:
        """
        Validate OHLCV data quality.
        Returns a report dict with issues found.
        """
        report = {"ticker": ticker, "rows": len(df), "issues": []}

        if df.empty:
            report["issues"].append("EMPTY: No data")
            report["valid"] = False
            return report

        # Check required columns
        required = ["timestamp", "open", "high", "low", "close", "volume"]
        missing_cols = [c for c in required if c not in df.columns]
        if missing_cols:
            report["issues"].append(f"MISSING COLUMNS: {missing_cols}")

        # Check for null values
        null_counts = df[required].isnull().sum()
        nulls = null_counts[null_counts > 0]
        if not nulls.empty:
            report["issues"].append(f"NULL VALUES: {nulls.to_dict()}")

        # Check for zero prices
        zero_prices = (df["close"] == 0).sum()
        if zero_prices > 0:
            report["issues"].append(f"ZERO PRICES: {zero_prices} rows")

        # Check for price spikes (> 3 std deviations)
        if len(df) > 10:
            returns = df["close"].pct_change().dropna()
            std = returns.std()
            spikes = (returns.abs() > 3 * std).sum()
            if spikes > 0:
                report["issues"].append(
                    f"PRICE SPIKES: {spikes} bars > 3σ — manual review suggested"
                )

        # Check for date gaps (weekdays only)
        if "timestamp" in df.columns and len(df) > 1:
            df_sorted = df.sort_values("timestamp")
            dates = pd.to_datetime(df_sorted["timestamp"]).dt.normalize().unique()
            business_days = pd.bdate_range(dates[0], dates[-1])
            missing_days = len(business_days) - len(dates)
            if missing_days > 5:
                report["issues"].append(f"DATE GAPS: ~{missing_days} missing business days")

        report["valid"] = len(report["issues"]) == 0
        return report

    # ── HELPERS ──────────────────────────────────────────────────

    @staticmethod
    def _normalize_ohlcv(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
        """Normalize column names and types for consistent storage."""
        # Rename common column variations
        rename_map = {
            "t": "timestamp", "time": "timestamp", "date": "timestamp",
            "o": "open", "h": "high", "l": "low", "c": "close",
            "v": "volume", "vw": "vwap",
        }
        df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

        # Ensure timestamp is UTC datetime
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

        # Add ticker column
        df["ticker"] = ticker

        # Ensure numeric types
        for col in ["open", "high", "low", "close"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        if "volume" in df.columns:
            df["volume"] = pd.to_numeric(df["volume"], errors="coerce").round(0).astype("Int64")

        # Drop duplicates
        df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp")

        return df

    def get_stats(self) -> dict:
        """Quick summary of what's in the store."""
        raw_files = list((self.base / "raw").glob("*.parquet"))
        signal_files = list((self.base / "signals").glob("*.parquet"))
        audit_files = list((self.base / "audit").glob("*.parquet"))

        tickers = [f.stem for f in raw_files]
        total_rows = sum(
            len(pd.read_parquet(f)) for f in raw_files
        ) if raw_files else 0

        return {
            "tickers_stored": tickers,
            "total_ohlcv_rows": total_rows,
            "signal_files": len(signal_files),
            "audit_files": len(audit_files),
            "storage_path": str(self.base.absolute()),
        }
