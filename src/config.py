"""
config.py — Central configuration loader.
Reads config.yaml and exposes typed config objects to all modules.
"""
from __future__ import annotations
from pathlib import Path
from functools import lru_cache
import yaml
from pydantic import BaseModel, Field
from typing import List, Optional


# ── Pydantic models for typed config ─────────────────────────────

class TradingConfig(BaseModel):
    mode: str = "paper"
    broker: str = "alpaca"
    timezone: str = "America/New_York"

class AssetsConfig(BaseModel):
    stocks: List[str] = []
    crypto: List[str] = []
    etfs: List[str] = []
    watchlist: List[str] = []

    @property
    def all_tradeable(self) -> List[str]:
        return self.stocks + self.crypto + self.etfs

    @property
    def all_symbols(self) -> List[str]:
        return self.stocks + self.crypto + self.etfs + self.watchlist

class RiskConfig(BaseModel):
    max_position_pct: float = 0.05
    max_sector_pct: float = 0.25
    max_crypto_pct: float = 0.10
    max_open_positions: int = 5
    min_confidence: float = 0.60
    stop_loss_pct: float = 0.07
    trailing_stop_atr_mult: float = 2.0
    reward_risk_ratio: float = 2.0
    daily_loss_limit: float = 0.02
    max_drawdown_pct: float = 0.15
    max_portfolio_corr: float = 0.70
    # Volatility-targeted sizing: a name whose ATR% equals this reference gets the
    # full max_position_pct; more volatile names are scaled down proportionally
    # (never scaled above the cap). 0 disables vol-targeting.
    reference_atr_pct: float = 0.03

class LiveRiskConfig(BaseModel):
    """Tighter risk settings used when trading.mode = live."""
    max_position_pct: float = 0.04
    max_sector_pct: float = 0.30
    max_crypto_pct: float = 0.10
    max_open_positions: int = 5
    min_confidence: float = 0.70
    stop_loss_pct: float = 0.06
    trailing_stop_atr_mult: float = 3.0
    reward_risk_ratio: float = 2.0
    daily_loss_limit: float = 0.015
    max_drawdown_pct: float = 0.08
    max_portfolio_corr: float = 0.70
    reference_atr_pct: float = 0.03

class SignalsConfig(BaseModel):
    lookback_days: int = 252
    confidence_lookback: int = 60
    min_volume_ratio: float = 1.5
    rsi_oversold: int = 35
    rsi_overbought: int = 70
    ma_short: int = 50
    ma_long: int = 200
    # Patterns blocked from trading regardless of confidence (manual kill list)
    disabled_patterns: List[str] = []

class BacktestConfig(BaseModel):
    train_start: str = "2015-01-01"
    train_end: str = "2022-12-31"
    validation_start: str = "2023-01-01"
    validation_end: str = "2024-06-30"
    test_start: str = "2024-07-01"
    test_end: str = "2025-12-31"
    slippage_pct: float = 0.0008
    commission: float = 0.0

class QualityGateConfig(BaseModel):
    min_cagr: float = 0.15
    min_sharpe: float = 1.0
    max_drawdown: float = 0.25
    min_win_rate: float = 0.45
    min_profit_factor: float = 1.5
    min_calmar: float = 0.5
    min_trades: int = 30

class DriftConfig(BaseModel):
    sharpe_floor: float = 0.5
    win_rate_drop: float = 0.15
    drawdown_pause: float = 0.15
    benchmark_lag: float = 0.10
    check_frequency: str = "weekly"

class DataConfig(BaseModel):
    storage_path: str = "./data"
    s3_bucket: str = "stock-ai-system-data"
    s3_prefix: str = "market-data"
    s3_bucket_live: str = "stock-ai-system-live"
    sync_to_s3: bool = False
    s3_role_arn: str = ""
    polygon_timeframe: str = "day"
    alpaca_feed: str = "iex"

class ScheduleConfig(BaseModel):
    data_sync_hour: int = 5
    signal_interval_min: int = 30
    position_check_interval_min: int = 5
    force_market_hours: bool = False
    drift_check_day: str = "sun"
    drift_check_hour: int = 20
    recalibration_months: List[int] = [1, 4, 7, 10]

class LoggingConfig(BaseModel):
    level: str = "INFO"
    log_path: str = "./logs"
    rotation: str = "1 week"
    retention: str = "1 month"

class NotificationsConfig(BaseModel):
    telegram_enabled: bool = False
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""

class MLEnsembleConfig(BaseModel):
    enabled: bool = False
    min_training_trades: int = 300
    buy_threshold: float = 0.55
    sell_threshold: float = 0.45
    model_path: str = "./data/ml_ensemble_model.pkl"

class DiscoveryConfig(BaseModel):
    enabled:              bool       = True
    scan_interval_min:    int        = 30
    pre_market_scan_hour: int        = 8
    min_market_cap:       float      = 500_000_000.0
    min_avg_volume:       float      = 500_000.0
    min_price:            float      = 5.0
    max_candidates:       int        = 20
    mention_spike_factor: float      = 3.0
    movers_min_change_pct: float     = 5.0   # market-movers scanner: min |%| daily move
    reddit_subreddits:    List[str]  = ["wallstreetbets", "investing", "stocks", "stockmarket"]
    news_lookback_hours:  int        = 48
    auto_approve:         bool       = False  # True for paper trading, False for live

    # ── Hybrid approval gate ─────────────────────────────────────
    # With auto_approve true, only candidates whose discovery_score reaches this
    # cutoff are auto-approved into the trading universe. Anything below it is
    # parked as CANDIDATE and waits for a human to click Approve in the
    # dashboard. This is the DISCOVERY score (raw source signal x source weight),
    # not the per-signal trade confidence — signals.min_confidence still gates
    # every order afterwards, for auto-approved and hand-approved names alike.
    # 7.5 is the lowest score an earnings beat at earnings_min_surprise_pct can
    # reach (5.0 x 1.5), so fundamental evidence clears it while ordinary
    # chatter does not. Set to 0.0 to auto-approve everything (old behaviour).
    auto_approve_min_score: float = 7.5

    # ── Earnings momentum scanner (Finnhub) ──────────────────────
    # Tickers that recently beat EPS estimates, optionally confirmed by an
    # improving analyst recommendation mix. Opt-in: see config.yaml.
    earnings_scanner_enabled:   bool  = False
    earnings_lookback_days:     int   = 7
    earnings_min_surprise_pct:  float = 5.0
    earnings_max_enrich_calls:  int   = 10    # cap on recommendation_trends calls per scan
    earnings_spike_cap:         float = 50.0  # cap a huge surprise so it can't dwarf the ranking

    # ── Price strength scanner (stored OHLCV, no API calls) ──────
    # Tickers near a 52-week high on above-average volume that are also
    # outperforming the benchmark over ~3 and ~6 months. Opt-in.
    price_strength_enabled:          bool  = False
    price_strength_benchmark:        str   = "SPY"
    price_strength_pct_of_52w_high:  float = 0.95   # close >= 95% of the 52w high
    # 0.8, not 1.2: a steady climber grinds higher on QUIET volume. Replaying
    # Jul-Oct 2026, PANW sat near its 52-week high on 29 days with a median
    # volume ratio of 0.81 and beat SPY by 80-154pp, yet a 1.2 threshold flagged
    # it on 1 day out of 88 and ANET on none. 1.2 is a breakout filter and it
    # excludes exactly the names this source exists to find. At 0.8 PANW is
    # flagged on 15 days (first 2026-07-01) and ANET on 9, while names on
    # collapsing volume are still excluded.
    price_strength_min_volume_ratio: float = 0.8    # recent volume vs 50-bar average
    price_strength_min_rel_3m:       float = 0.05   # +5pp vs benchmark over ~3 months
    price_strength_min_rel_6m:       float = 0.10   # +10pp vs benchmark over ~6 months

    # ── Wide scan universe for the price-strength source ─────────
    # Off: strength sees only tickers whose OHLCV is already stored, so it can
    # only re-surface names found earlier. On: it sweeps the most liquid US
    # common shares, which is what lets it find a steady climber the bot has
    # never tracked. The list is rebuilt from ONE Polygon grouped-daily call
    # (one request covers every US ticker) and cached; the fetched bars are
    # cached too, so a 30-minute re-scan costs no API calls.
    strength_universe_enabled:      bool  = False
    strength_universe_file:         str   = ""      # "" = <storage>/universe/strength_universe.txt
    strength_universe_max:          int   = 600     # top N by dollar volume
    strength_universe_refresh_days: int   = 30      # rebuild the list this often
    strength_universe_days:         int   = 400     # calendar days of bars to fetch
    strength_universe_cache_hours:  float = 20.0    # reuse fetched bars this long

    # ── Recent-IPO scanner (Finnhub calendar + Alpaca bars) ──────
    # A new listing has no 52-week high and no 6-month history, so the strength
    # source cannot see it at all. This applies the same idea over the life of
    # the listing: still above its first traded price, on strong volume, and
    # beating the benchmark since it listed.
    ipo_scanner_enabled:      bool  = False
    ipo_min_age_days:         int   = 30    # needs a few weeks of trading to judge
    ipo_max_age_days:         int   = 180   # after ~6 months, strength can see it
    ipo_min_volume_ratio:     float = 1.0   # recent volume vs its own settled average
    ipo_min_rel_benchmark:    float = 0.0   # must at least match the benchmark
    ipo_min_hold_pct_of_open: float = 1.0   # must hold its first-day open
    ipo_max_candidates:       int   = 40    # cap bars fetched per scan

    # ── Shadow run ───────────────────────────────────────────────
    # shadow_log_enabled records every screened candidate — ticker, source,
    # score, date, price at pick — to data/discovery/shadow/YYYY-MM.parquet so
    # each source can be scored on its own picks later. Recording alone changes
    # no behaviour.
    # shadow_sources additionally HOLDS BACK the named sources: a candidate
    # found only by these is recorded and then dropped, never entering the
    # watchlist or the trading universe. A candidate another source also found
    # is unaffected. Use it to observe a new source for a few weeks before
    # trusting it, e.g. ["earnings", "strength"].
    # A new source defaults to shadow-only: enabling its flag starts it
    # recording, not trading, until it is taken off this list deliberately.
    shadow_log_enabled: bool      = False
    shadow_sources:     List[str] = ["earnings", "strength", "ipo"]

    # ── Candidate ranking ────────────────────────────────────────
    # Multiplier applied to each source's raw signal when ranking candidates.
    # Reddit chatter is deliberately the lowest-weighted source: it is a small
    # extra signal, not a reason to buy. Unlisted sources default to 1.0.
    source_weights: dict[str, float] = {
        "earnings": 1.5,
        "strength": 1.4,
        "ipo":      1.2,
        "news":     1.0,
        "movers":   0.8,
        "reddit":   0.5,
    }

class AnalysisConfig(BaseModel):
    """
    Looking back at what the bot did NOT do.

    Recording a near miss changes no decision: the gates behave exactly as
    before and the log is told about them afterwards. It is on by default
    because a gate that is too tight is otherwise invisible — a losing trade
    shows up in the account, a missed winner never does.
    """

    near_miss_log_enabled: bool = True

    # Record a declined signal only when it was close to getting through. A
    # signal that scored 0.20 says nothing about the floor being too high, and
    # recording every one of them would bury the near misses that matter.
    near_miss_confidence_margin: float = 0.15

    # Names followed for comparison only. They are recorded with the declined
    # picks and scored the same way, and they are NEVER traded or approved by
    # being here — the watchlist is a measuring stick, not a universe.
    #
    # Empty by default, and a name that is already in assets.all_tradeable does
    # not belong here: it is already scored every cycle, so a gate that turns it
    # down is already recorded with its real confidence. PANW, the first name
    # asked for, is already tradeable (see config.yaml assets.stocks), which is
    # strictly better than watching it. tests/test_missed_trades.py fails if a
    # tradeable ticker is ever added here.
    missed_trade_watchlist: list[str] = []

    # What a missed pick is measured against, and how long the weekly summary
    # looks back.
    benchmark: str = "SPY"
    weekly_summary_days: int = 7


class AppConfig(BaseModel):
    trading: TradingConfig = Field(default_factory=TradingConfig)
    assets: AssetsConfig = Field(default_factory=AssetsConfig)
    risk: RiskConfig = Field(default_factory=RiskConfig)
    live_risk: LiveRiskConfig = Field(default_factory=LiveRiskConfig)
    signals: SignalsConfig = Field(default_factory=SignalsConfig)
    backtest: BacktestConfig = Field(default_factory=BacktestConfig)
    quality_gate: QualityGateConfig = Field(default_factory=QualityGateConfig)
    drift: DriftConfig = Field(default_factory=DriftConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    schedule: ScheduleConfig = Field(default_factory=ScheduleConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    ml_ensemble: MLEnsembleConfig = Field(default_factory=MLEnsembleConfig)
    notifications: NotificationsConfig = Field(default_factory=NotificationsConfig)
    discovery: DiscoveryConfig = Field(default_factory=DiscoveryConfig)
    analysis: AnalysisConfig = Field(default_factory=AnalysisConfig)

    @property
    def is_live(self) -> bool:
        return self.trading.mode == "live"

    @property
    def is_paper(self) -> bool:
        return self.trading.mode == "paper"

    @property
    def effective_risk(self) -> RiskConfig:
        """Return live_risk when in live mode, otherwise paper risk config."""
        return self.live_risk if self.is_live else self.risk  # type: ignore[return-value]

    @property
    def s3_bucket_effective(self) -> str:
        """Return the correct S3 bucket for the current trading mode."""
        return self.data.s3_bucket_live if self.is_live else self.data.s3_bucket


# ── Loader ───────────────────────────────────────────────────────

_CONFIG_PATH = Path(__file__).parent.parent / "config.yaml"

@lru_cache(maxsize=1)
def get_config(config_path: Optional[str] = None) -> AppConfig:
    """Load and cache config. Call get_config() from anywhere."""
    path = Path(config_path) if config_path else _CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Config not found at {path}")
    with open(path) as f:
        raw = yaml.safe_load(f)
    return AppConfig(**raw)


def reload_config() -> AppConfig:
    """Force reload — clears cache. Use when config changes at runtime."""
    get_config.cache_clear()
    return get_config()


# ── Documented risk policy (CLAUDE.md § "Risk Rules") ────────────
# CLAUDE.md states these as hard limits, but they are in fact read from
# config.yaml (risk / live_risk), so the two can drift apart silently —
# and did. These constants make the documented policy machine-checkable.
#
# Config may be STRICTER than the documented policy (a 6% stop is tighter
# than the documented 7% ceiling, a 0.62 confidence floor is above the
# documented 0.60). Anything LOOSER raises risk beyond what the project
# documents and is reported by check_documented_risk_limits().
DOCUMENTED_MAX_POSITION_PCT   = 0.05
DOCUMENTED_MAX_CRYPTO_PCT     = 0.10
DOCUMENTED_MAX_OPEN_POSITIONS = 5
DOCUMENTED_MIN_CONFIDENCE     = 0.60
DOCUMENTED_STOP_LOSS_PCT      = 0.07
DOCUMENTED_DAILY_LOSS_LIMIT   = 0.02
DOCUMENTED_MAX_DRAWDOWN_PCT   = 0.15


def check_documented_risk_limits(config: Optional[AppConfig] = None) -> List[str]:
    """
    Compare the effective risk settings against the limits documented in CLAUDE.md.

    Args:
        config: Config to check. Defaults to the loaded config.

    Returns:
        One human-readable string per setting that is LOOSER than the documented
        policy. An empty list means the effective settings comply.
    """
    cfg = config or get_config()
    r = cfg.effective_risk
    violations: List[str] = []

    def _over(name: str, value: float, limit: float) -> None:
        if value > limit:
            violations.append(f"{name}={value} exceeds documented limit {limit}")

    _over("max_position_pct", r.max_position_pct, DOCUMENTED_MAX_POSITION_PCT)
    _over("max_crypto_pct", r.max_crypto_pct, DOCUMENTED_MAX_CRYPTO_PCT)
    _over("max_open_positions", r.max_open_positions, DOCUMENTED_MAX_OPEN_POSITIONS)
    _over("stop_loss_pct", r.stop_loss_pct, DOCUMENTED_STOP_LOSS_PCT)
    _over("daily_loss_limit", r.daily_loss_limit, DOCUMENTED_DAILY_LOSS_LIMIT)
    _over("max_drawdown_pct", r.max_drawdown_pct, DOCUMENTED_MAX_DRAWDOWN_PCT)

    if r.min_confidence < DOCUMENTED_MIN_CONFIDENCE:
        violations.append(
            f"min_confidence={r.min_confidence} is below documented floor "
            f"{DOCUMENTED_MIN_CONFIDENCE}"
        )

    return violations
