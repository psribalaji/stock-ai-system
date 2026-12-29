# StockAI — Claude Code Project Briefing

> Read this entire file before doing anything. This is the source of truth
> for all architecture decisions, conventions, and current project state.

---

## What This Project Is

An AI-assisted trading intelligence system built in Python. It fetches market
data, computes technical indicators, generates trade signals with confidence
scores, enriches them with LLM analysis, enforces risk rules, and executes
paper/live trades via Alpaca. A Streamlit dashboard provides visibility.

**Owner:** Sribalaji Prabhakar  
**Current phase:** Phase 1 — Signal Intelligence (starting now)  
**Trading mode:** PAPER only until Phase 2 gate passes  

---

## Project Structure

```
stock-ai-system/
├── CLAUDE.md                  ← you are here
├── config.yaml                ← single source of truth for ALL settings
├── requirements.txt
├── .env                       ← API keys (never commit this)
├── .env.example               ← template (safe to commit)
├── .gitignore
│
├── src/
│   ├── config.py              ← typed Pydantic config loader
│   ├── secrets.py             ← API key manager (.env locally, AWS prod)
│   │
│   ├── ingestion/             ← PHASE 0 — COMPLETE
│   │   ├── storage.py         ← Parquet read/write (OHLCV, signals, audit)
│   │   ├── polygon_client.py  ← historical OHLCV from Polygon.io
│   │   ├── alpaca_client.py   ← real-time data + order execution
│   │   ├── market_data_service.py ← orchestrates all data fetching
│   │   └── news_service.py    ← Finnhub news + basic sentiment
│   │
│   ├── features/              ← PHASE 0 — COMPLETE
│   │   └── feature_engine.py  ← 30+ technical indicators (RSI, MACD, BB, ATR...)
│   │
│   ├── signals/               ← PHASE 1 — BUILD THIS NEXT
│   │   ├── signal_detector.py     ← pattern matching on features per strategy
│   │   ├── confidence_scorer.py   ← statistical win-rate scoring (NOT LLM)
│   │   └── strategies/            ← one file per strategy
│   │       ├── momentum.py
│   │       ├── trend_following.py
│   │       └── volatility_breakout.py
│   │
│   ├── llm/                   ← PHASE 1 — BUILD THIS NEXT
│   │   └── llm_analysis_service.py ← Claude API for news enrichment only
│   │
│   ├── risk/                  ← PHASE 1 — BUILD THIS NEXT
│   │   └── risk_manager.py    ← position sizing, exposure, circuit breaker
│   │
│   ├── execution/             ← PHASE 1 — BUILD THIS NEXT
│   │   └── decision_engine.py ← combines signal + confidence + risk
│   │
│   ├── monitoring/            ← PHASE 2
│   │   └── model_monitor.py   ← drift detection, win-rate tracking
│   │
│   └── scheduler/             ← PHASE 2
│       └── scheduler.py       ← APScheduler jobs
│
├── lean/                      ← PHASE 1.5
│   └── strategies/            ← LEAN algorithm files
│
├── dashboard/                 ← PHASE 2
│   └── app.py                 ← Streamlit dashboard
│
├── tests/
│   ├── test_phase0.py         ← 22 tests — ALL PASSING
│   ├── test_phase1.py         ← BUILD THIS with Phase 1 code
│   └── test_backtest.py       ← BUILD THIS with Phase 1.5
│
├── scripts/
│   └── setup.py               ← one-time data fetch + health check
│
└── data/                      ← gitignored — local Parquet storage
    ├── raw/                   ← TICKER.parquet (OHLCV, 4 years)
    ├── signals/               ← YYYY-MM-DD.parquet
    ├── news/                  ← TICKER_YYYY-MM.parquet
    └── audit/                 ← YYYY-MM.parquet
```

---

## Technology Stack

| Component | Tool | Notes |
|---|---|---|
| Language | Python 3.11+ | |
| Historical data | Polygon.io | Always use for backtesting |
| Real-time data | Alpaca (free IEX feed) | Use for live signal compute |
| Order execution | Alpaca | Paper and live, same API |
| News | Finnhub | Free tier sufficient |
| LLM enrichment | Anthropic Claude API | Sonnet model, enrichment only |
| Indicators | pandas-ta | 130+ indicators available |
| Storage | Parquet (pyarrow) | No database — Parquet is faster |
| Backtesting | LEAN engine | Free, open source |
| Scheduling | APScheduler | Not Step Functions — overkill |
| Dashboard | Streamlit | Not React — overkill for personal tool |
| Hosting | AWS Lightsail | Single Python process |
| Secrets (prod) | AWS Secrets Manager | Never .env in production |

---

## Architecture Rules — NEVER Violate These

### LLM Boundaries (critical)
- LLM **DOES**: summarize news, explain signals, generate reasoning text for dashboard
- LLM **DOES NOT**: calculate indicators, generate confidence scores, make trade decisions
- Confidence scores are computed **statistically** (historical win rate × regime adjustment)
- If you find yourself asking the LLM to score confidence — STOP and use ConfidenceScorer

### Risk Rules — Hardcoded, Never Configurable at Runtime
- Max position size: 5% of portfolio per trade
- Max crypto exposure: 10% of portfolio total
- Max open positions: 5 simultaneously
- Daily loss circuit breaker: -2% triggers pause
- Max drawdown kill switch: -15% closes all positions
- Minimum confidence to trade: 0.60
- Stop loss on every trade: 7% below entry price

These limits are **not** hardcoded in practice — they are read from `config.yaml`
(`risk:`, and `live_risk:` when `trading.mode = live`), so config can drift away
from this policy. The limits above are mirrored as constants in `src/config.py`
(`DOCUMENTED_*`), and `check_documented_risk_limits()` runs at startup to report
any effective setting that is **looser** than this policy. Config may be stricter
(a 6% stop is tighter than the 7% ceiling; a 0.62 confidence floor is above 0.60).

As of 2026-12-19 the `live_risk` overrides comply: position size and open
positions were tightened from 10%/7 back to the documented 5%/5, so the startup
check reports nothing. The 10%/7 values came from a 2026-10-22 backtest; see the
`live_risk` comments in `config.yaml` before raising them again.

### Data Rules
- Historical backtest data: **always** from Polygon.io (adjusted=True)
- Real-time signal data: Alpaca recent bars (last 60 days)
- Never use Yahoo Finance — unreliable adjusted prices
- Storage: Parquet only, no SQLite, no RDS, no DynamoDB

### Code Rules
- Every module imports config via `from src.config import get_config`
- Every module gets secrets via `from src.secrets import Secrets`
- All data goes through `ParquetStore` — no direct file I/O elsewhere
- Use `loguru` for all logging — never `print()` in production code
- Outbound notifications are suppressed unless the process is the live bot.
  `src.notifications.suppression_reason()` returns a reason (and `notify()`
  sends nothing, writes no feed row) when pytest is in the process, or when
  `STOCKAI_NOTIFY` is `0/off/false/no`. Set `STOCKAI_NOTIFY=0` in a dev `.env`;
  leave it unset on the server. `tests/conftest.py` additionally fails any test
  that reaches a sender. Never bypass this to "test a real alert" — a fake kill
  switch in the real channel teaches you to ignore the real one.
- The activity feed (`data/notifications/YYYY-MM.parquet`) is ONE object shared
  with S3 and written by more than one machine. `Notifier._log_to_parquet` reads
  the S3 copy first, merges, dedupes on timestamp+level+message+ticker, then
  writes and uploads — never append locally and upload over the top, which
  replaces every row the other writer added. When the S3 copy cannot be read the
  upload is skipped rather than risked, and the row waits locally for the next
  write. `data/discovery/watchlist.parquet` follows the same rule:
  `UniverseManager._save(df, changed={...})` re-applies only the changed tickers
  on top of the current S3 copy, so a dashboard approval cannot wipe a scan's new
  candidates and a scan cannot wipe the approval.
- The dashboard is READ-ONLY unless `STOCKAI_DASHBOARD_ALLOW_ACTIONS=1` is set
  (env var or Streamlit secret) — the opposite default to `STOCKAI_NOTIFY`,
  because the Streamlit Cloud copy is reachable by anyone with the link. Every
  control that places orders, edits `config.yaml` or changes the trading
  universe calls `dashboard.permissions.actions_allowed()` first: the kill
  switch, Go Live, both Config Editor saves, Discovery's Approve/Ignore/Remove
  and Run Scan Now. Read-only pages (Backtest included) need no check. A new
  action-shaped control goes behind the same gate.
- The dashboard runs on Streamlit Cloud and the bot writes on the server, so
  every shared object has a reader on another machine. `ParquetStore` fetches
  only what is missing locally unless `refresh_reads` is on, which the dashboard
  sets process-wide at startup via `dashboard.data_access.enable_fresh_reads()`
  (env `STOCKAI_S3_REFRESH_READS`, spelled out as a literal in both packages —
  code that runs at dashboard import must not import a symbol from `src`, since
  Streamlit Cloud has been seen serving new dashboard files against an older
  `src` held in memory, which turned one import into a blank page).
  In that mode a read re-checks S3 with a HEAD
  at most once per 60s per object and replaces the local copy only when the
  remote one is genuinely newer — never the other way round, so the writer's own
  file is safe. A new file the bot writes and the dashboard shows needs BOTH an
  upload after the save and an S3-aware read, not just the upload.
- Dashboard pages that show risk limits read `cfg.effective_risk`, never
  `cfg.risk` — in live mode the bot trades on `live_risk`, and a page showing
  the paper stop tells you a stop sits where it does not.
- The dashboard's menu lives in `dashboard/page_map.py` and nowhere else: six
  pages, each with sections, read by the sidebar, by `main()`'s dispatch and by
  the tests. A new view is added there — not with another `if page ==` branch —
  and then CI renders it automatically. `LEGACY_PAGES` maps each pre-merge menu
  name to the section that now holds it, so a bookmark or an open browser tab
  still lands somewhere. Sections are a picker, not `st.tabs`: tabs build every
  tab's contents on each run, which here would mean one page load fetching
  positions, audit history, drift reports and sentiment at once.
- The money figures on Today come from `dashboard/money.py`, which does the
  arithmetic on plain numbers and calls nothing: callers fetch, the page
  formats. It rests on one identity — account value = money paid in + realised
  result + unrealised result — so "realised" is derived, and absorbs fees and
  dividends; it is labelled "banked", never presented as a clean trading
  result. "Paid in" comes from the broker's own deposit records
  (`AlpacaClient.get_funding_history()`, CSD/CSW/JNLC) or it is absent: asked
  for in one request, and when that returns nothing each type is asked for again
  on its own path (`/account/activities/CSD`) — the same data, asked a second
  way — before the account is called unfunded. There is no estimate behind it;
  see the no-fallback rule below. A day's change is shown only while the market is
  open: a bare `+0` on a Sunday reads as a flat day instead of no day at all.
  No real amounts belong in code, comments, tests, commits or PR text — the
  repo is public.
- **No fallback or estimated data, anywhere.** When data the page needs cannot
  be had, it shows no figure, says plainly what failed and why — in the API's
  own words where it gave any — and the cause gets fixed. A stand-in is read as
  the answer however it is labelled, and every figure derived from it inherits
  the error while looking like a result, so nobody goes looking for a cause.
  Two stand-ins for "paid in" were built and both removed for this reason: the
  first value the account was ever recorded at (missed later deposits) and cash
  plus cost basis (counted closed trades as break-even). `summarise()` takes no
  stand-in arguments, and `money_problem()` is what the page shows in their
  place. Retrying a failed read in a different shape is not a fallback — it
  fetches the SAME data (the per-type activities paths, a period re-asked as
  explicit dates); substituting a different quantity is. This applies to money
  figures first but holds generally: a missing input is an error to surface,
  not a gap to fill.
- A broker read the dashboard is allowed to survive without must say why it is
  empty, never just be empty. `get_funding_history` and `get_portfolio_history`
  mark every frame `status` ok/empty/error (with `reason`) in `DataFrame.attrs`,
  and `dashboard.views.today`'s loaders mark their own `except` the same way and
  return the status beside the frame, not only in `attrs`. Without this an
  exception, an older `src` in memory and a genuinely unfunded account all
  render as "the broker records no deposits for this account" — the one wording
  that sends the reader to Alpaca to look for a fault that is on this side.
  `dashboard.data_access.broker_module_mismatch()` catches the stale-module case
  by name, as `storage_module_mismatch()` does for storage: an older client
  still answers `get_account()`, so the page shows live equity while every newer
  read comes back empty.
- Streamlit Cloud serves new dashboard files against the `src` modules the
  container already has in memory — confirmed in production, and the cause of
  the blank "paid in". `dashboard/app.py` therefore calls
  `data_access.refresh_stale_source()` BEFORE its first `from src…` import and
  `record_source_versions()` straight after, so a release is picked up without a
  manual reboot: a loaded module whose file on disk is newer is dropped from
  `sys.modules` (the whole package, since a dependent still holds the old
  objects) and both Streamlit caches are cleared. Recording has to happen at
  import, not on the next rerun, or the stamp is of a file that was already
  replaced. The reboot message stays as the backstop for what a reload cannot
  fix, and `_SOURCE_PREFIX` exists so tests can point this at a package of their
  own — dropping the real `src` mid-suite would take `conftest`'s S3 guard with
  it.
- A NEW `config.yaml` SECTION IS A DASHBOARD HAZARD, because of the rule above.
  A submodule the container has never imported is read from disk even beside a
  stale sibling, so "new `src.monitoring.*` plus the old `src.config` already in
  memory" is a real state, and in it `get_config()` returns an `AppConfig` with
  no such attribute at all. `cfg.analysis.benchmark` then raises `AttributeError`
  and Streamlit replaces the WHOLE PAGE with a redacted error — this took the
  Missed Trades page down the day it shipped. Reach a young section through
  `getattr(getattr(cfg, "analysis", None), "field", default)`, never
  `getattr(cfg.analysis, "field", default)`, which raises before the default can
  apply. The smoke suite cannot catch it: it renders against the current config,
  where the section always exists, so the cover is a unit test with a config
  object that refuses the attribute (`tests/test_missed_trades.py`,
  `_ConfigWithoutAnalysis` — patch the `get_config` each module BOUND at import,
  not `src.config`'s). A read path must degrade to the default; a write path may
  switch itself off, as `NearMissLog` does.
- The dashboard is read by someone who does not speak the trade. Labels say what
  a figure is, not what the industry calls it: "Up or down on what you hold",
  not "Open P&L"; "The market (S&P 500)", not "SPY"; "You did N% better than the
  market", not a bare percentage-point badge (`today.market_comparison`). Every
  metric
  carries one plain sentence of `help`. `BENCHMARK` stays the ticker — that is
  what the data is fetched under — and `MARKET_LABEL` is what the reader sees.
  The equity chart scales to the window's own range (`today.equity_axis_range`),
  because an axis anchored at zero flattens a real account into a straight line;
  the axis keeps real money labels and the caption says it does not start at
  zero.
- A result "over a period" takes out any deposit or withdrawal dated inside the
  window (`money.flows_between`), or new money reads as profit. Two rules hold
  it together, and breaking either produces a plausible wrong number:
  - The window opens on the equity recorded the day BEFORE its first day, so
    `dashboard.views.today._load_history` fetches `_BASELINE_LOOKBACK_DAYS`
    before the window (a Monday must see over the weekend). The extra days are
    the baseline only; `window_performance` filters the window itself.
  - Flows are counted from the day AFTER that opening value, never from the
    window's first day. When the opening value is the first day inside the
    window it already contains that day's deposit, and counting it again
    doubled the all-time loss.
  A window with no recorded day (a weekend, a holiday) reports the last
  recorded day with `in_window` False and `as_of` naming it, rather than an
  empty panel. When the account held nothing at the start, the percentage is
  against what was paid in during the window, and when even that is zero there
  is no percentage to show.
- A window's dates are what the reader asked for; `window_performance`'s
  `opened_on` and `as_of` are the two days the result is actually measured
  between, and they differ whenever the account has no record at an end of the
  window. Anything shown beside that result is measured between THOSE two days
  — the benchmark above all: a year-to-date window on an account funded
  part-way through the year measured the account from the funding day and the
  market from 1 January, so a market that barely moved over the account's own
  life showed a large gain the account appeared to have missed. `_render_period` passes `opened_on`/`as_of`
  to `_load_benchmark_window_pct`, and when the measured start is later than the
  asked one `period_lines` says so rather than letting the label imply the
  longer stretch. A benchmark price is refused when no source has that day:
  `today._price_on` returns the last close at or before the day only within
  `_PRICE_STALENESS_DAYS`, because the stored OHLCV file ends wherever the last
  sync left it and its final row was being returned as the close for any later
  date — a price from another season presented as the answer.
- `dashboard/views/today.py` is the dashboard's home screen and the default
  page. It only reads, and it stays cheap: the shadow-run line counts recorded
  picks and never scores them, because scoring fetches price history and this is
  the page that loads on every visit. Shaping lives in Streamlit-free helpers
  (`position_rows`, `approval_summary`, `shadow_headline`, `alert_rows`) so the
  numbers can be tested without a runtime; every loader returns an empty value
  rather than raising, so a missing file renders an empty state. A distance that
  cannot be computed is `None`, never `0` — "no stop recorded" and "stop at
  zero" are different things.
- `scripts/post_deploy_check.py` runs from `auto_deploy.sh` after the restart:
  it asks the broker the home page's questions, and alerts ONCE when a figure
  the page would show is blank or cash plus holdings disagrees with the account
  value. Silence means healthy — an alert after every deploy is an alert nobody
  reads. It makes three reads and nothing else (`ALLOWED_BROKER_CALLS`), and a
  test fails if the script so much as names an order call. Alerting is gated
  POSITIVELY on `STOCKAI_POST_DEPLOY`, which only `auto_deploy.sh` sets: a
  hand-run anywhere else reports to the console. That is deliberate —
  `STOCKAI_NOTIFY=0` is the documented dev switch but it is a setting someone
  has to remember, and the owner's Mac turned out not to have it, so the one
  thing here that can reach a phone does not depend on remembering. Its exit
  status is logged and never fails the deploy; the release is already out.
- `tests/fixtures_account.py` is one invented account shaped like a real one:
  funded ONCE mid-June and never topped up, fractional quantities, weekends and
  public holidays absent from the equity history, a quiet stretch, a drawdown and
  a recovery, and cash that makes "cash + holdings = account value" hold. Every
  window bug that reached the hosted page needed one of those shapes, so a money
  or period change is covered there (`tests/test_money_realistic.py`) as well as
  in `tests/test_money.py`, which stays small and arithmetic. A day's value does
  not depend on the range requested — a fixture that recomputes per window
  measures itself. All amounts are invented; nothing from the real account.
- `tests/test_broker_account.py` pins that one `TradingClient` is built from one
  mode and one pair of keys and that every account call goes through it, so the
  theory that different reads were hitting different accounts can never become
  true. It counts `TradingClient(` in the class source and fails when a new
  public method is neither listed as an account call nor excluded, so the check
  does not quietly stop covering the client as it grows.
- Tests never reach the shared S3 bucket. `tests/conftest.py` makes
  `ParquetStore._s3_upload` a no-op and `_get_s3` raise, because several tests
  build a real store against the repo's own `data/` with sync on — so a save
  inside a test used to upload over an object the live bot shares. Inject a fake
  client (see `tests/test_fresh_reads.py`) rather than lifting the guard.
- A position leaves by one of two paths and must look the same either way. The
  stop-loss path records the exit when it sees the fill; when the fill confirms
  later than the wait allows, that path records nothing and the broker-closed
  reconciliation in `job_position_check` writes the exit on a later cycle. Both
  write the exit, clear the trailing stop and take-profit, AND set the 4-hour
  re-entry cooldown. The cooldown was missing from the second path, so the
  exits slowest to confirm — in practice the largest losses, which move fastest
  at the open — were the only ones the bot could buy straight back. Anything a
  new exit path does must be done by both.
- The confidence score's sentiment term takes `None` for "not measured" and
  `0.0` for "the news was read and came out neutral", and the two must never be
  conflated. `DecisionEngine._sentiment_for()` reads it once per ticker and
  returns None — logging which of the three cases it was — when there are no
  articles, when the stored value is unusable, or when the read failed;
  `NewsService.get_sentiment_summary()` reports `avg_sentiment: 0.0` for an
  empty frame, which is a placeholder and must not be scored as a measurement.
  An unmeasured sentiment applies no adjustment and does NOT block the signal:
  news is a ±10% adjustment and never a gate, and a quiet ticker or a Finnhub
  outage must not halt trading. What it does is stay visible — the log line
  reads "sentiment=not measured", `ScoredSignal.sentiment_known` is False and
  the stored row carries it — because for over 38,000 scores the parameter was
  never passed at all, the multiplier read exactly 1.00 every time, and a dead
  input was indistinguishable from a working one.
- **Whether the market is open is the venue's answer, not a weekday test.**
  `src/scheduler/market_calendar.py` reads Alpaca's own calendar and
  `_is_market_hours()` asks it. The old check was `weekday() < 5` and a fixed
  9:30-16:00, which is wrong on two kinds of day and was wrong on both in the
  same week: Friday 2026-12-25 was Christmas Day, a weekday with the market
  shut, and the bot ran thirteen full scoring cycles and recorded seventy
  declined picks dated that day; Thursday 2026-12-24 shut at 13:00 ET and the
  bot ran six more cycles after the close, to 20:32 UTC. Nothing was approved
  either day, so no order went out after a close — luck, not design. No holiday
  table is kept here and none is guessed: a guessed trading day is a fallback
  like any other, and this one places real orders on a holiday. A calendar that
  cannot be read therefore means NOT KNOWN, and the gate stands down with a
  warning rather than assuming a session; once a fetch has succeeded its
  answers are cached for the day, so a blip at Alpaca mid-session does not stop
  trading and only a cold start with no successful fetch halts it.
  `schedule.force_market_hours` still overrides everything, for simulation.
  The same calendar counts how old a price is: the staleness audit measures
  TRADING SESSIONS, not calendar days. Its threshold was 3 calendar days,
  commented "allow weekends (Sat+Sun = 2 days gap)", so the first session after
  a holiday weekend put every ticker 4 days behind and all 306 tripped it — a
  critical alert to a phone on a healthy Monday, when the Thursday close was
  the most recent close in existence. One session behind is normal: the sync
  runs pre-market, so during a session the newest stored close is the previous
  session's. Without a calendar the audit reports nothing rather than guessing,
  since a false all-clear is worse than a false alarm.
- Protection for a position outlives the position unless something clears it.
  `OrderExecutor.prune_unheld(held)` drops trailing stops and take-profit
  targets for tickers the broker no longer reports, and `job_position_check`
  calls it each cycle. On 2026-12-24 a take-profit hit its target for a stock
  the account did not hold and `_exit_position` refused the SELL — correct, but
  it should never have been asked; the file held targets for five times as many
  tickers as there were positions. It is called ONLY on a non-empty positions read, because an empty
  list is also what a transient broker error looks like and acting on it would
  clear the protection on every position actually held — the same caution the
  broker-closed reconciliation beside it already takes.
- A test that cannot fail is worse than no test. `job_missed_trade_review`
  catches everything and logs it, so the test asserting it "does not raise"
  passed for the whole time the job was dead — it died every Sunday on
  `name 'timezone' is not defined`, a name `scheduler.py` never imported. A
  test for a job that swallows its own failures watches `logger.error`, and it
  must get far enough to reach the failure: this one returned at
  `if log.empty`, which is what the near-miss log reads as under the test
  guard, so it stopped before the bug every time. Feed such a job a row.
- The recurring scheduler jobs are anchored to the clock, not to process
  start: `TradingScheduler._every()` turns an interval into
  `CronTrigger(minute="*/N")` via `clock_aligned_trigger()`, so a deploy
  restart cannot push the next run back. With `IntervalTrigger` each restart
  began the interval again, and on a day of frequent deploys the scoring cycles
  drifted and thinned out. An interval that does not divide the hour cannot be
  expressed this way (`*/7` fires :00 to :56 then waits 11 minutes) and keeps
  the interval, saying so at WARNING rather than running a lopsided schedule.
  `coalesce` and `misfire_grace_time` cover lateness inside the RUNNING process
  only; the job store is `MemoryJobStore`, so each start registers the jobs
  afresh and a run due during downtime is skipped, not made up — which is right
  here, since a catch-up cycle recomputes from current prices and would just be
  an extra cycle at an arbitrary minute.
- The bot records what it turned DOWN, because the account only shows what it
  did: a losing trade is obvious, a winner that was declined is invisible.
  `src/monitoring/near_miss_log.py` writes one row per
  (ticker, gate, direction, day) to `data/analysis/near_miss/YYYY-MM.parquet`,
  and `missed_trades.py` scores them forward at 1/3/5/10 TRADING days against
  `analysis.benchmark`, with what the bot's own stop and target would have
  done. Three rules hold it together:
  - **Recording never decides anything.** The gates decide first and the log is
    told afterwards (`DecisionEngine._record_near_miss`,
    `OrderExecutor._record_near_miss`); both swallow their own failures, and
    `tests/test_missed_trades.py` pins that the same decision is reached with
    no log at all and with one that raises. Nothing in the trading path reads
    this file.
  - **An unmeasurable figure is `None`, never `0.0`.** A pick too recent to
    have 10 trading days behind it, a price read that failed, a stock that was
    never scored — each reads as blank with a reason. **Waiting and failing are
    different reasons**, and `_why_nothing_after` separates them, because one
    message covered both and every pick made today — the whole page on its
    first real day — read "no price history", the wording for a broken feed, on
    the one day nothing was broken. A pick dated today, or one the stored
    history already reaches, is waiting (`too_recent`, and it says the figure
    lands after the next trading day's close); a pick in the past the history
    does not reach names the last day held and asks for a sync; a read that
    returned nothing says it could not be read. No trading calendar is guessed
    to decide this. The blank itself must also be blank: `pick_rows` returns
    `None`, which in an all-unknown column lands as dtype object and Streamlit
    prints the literal "None" in every cell, so `pick_table` forces the figure
    columns to float and NaN renders as an empty cell. A `0.0` says "it went
    nowhere", which would be counted as a loss for the gate that blocked it.
    The pick day's own bar is not day 1: stored bars carry a time (02:00,
    05:00, sometimes a timezone), so both sides are normalised to dates in
    `_as_days`, without which day 1 read back the price the pick was made at
    and every move came out as exactly 0.00%.
  - **A comparison name is not a universe.** `analysis.missed_trade_watchlist`
    is followed and scored but never traded, approved or sized, and a ticker
    already in `assets.all_tradeable` does not belong on it — it is already
    scored every cycle, so a gate that turns it down is already recorded with
    its real confidence. PANW, the first name asked for, is already tradeable;
    a test fails if a tradeable ticker is added to that list.
  - **The gate recorded is the one that actually stopped it.** A near-miss row
    is only worth having if the gate name is true, and the scorer's own log
    line was not: a disabled pattern sets `blocked` with a message about the
    pattern, yet the line still read `confidence=0.669 < 0.6` and the recorder
    believed it, filing 13 of the first 18 rows under `confidence_floor` at
    scores ABOVE the floor. `_record_blocked_signal_near_misses` therefore tests
    `signals.disabled_patterns` BEFORE the floor and records
    `GATE_PATTERN_DISABLED`, whatever the score — the near-floor margin does not
    apply, since the score had nothing to do with the refusal, and a 0.67 setup
    turned down is the most interesting row on the page. A new gate goes in
    ahead of the floor the same way.
  `GATES_THAT_COULD_HAVE_TRADED` is what the per-gate win rate counts: a SELL
  the bot could not place, or a stock it already held, is not a missed
  opportunity and would flatter or damn a gate it says nothing about.
  A disabled pattern DOES count: it was switched off on evidence, and whether
  that still holds is exactly the question this page exists to answer.
  `reads_as_too_tight` needs ten scored picks, a win rate over 60% and a
  positive median excess — it starts a look, it does not win an argument about
  loosening a risk rule.
- Use `tenacity` for all API retry logic
- Pydantic models for all data validation

---

## CI

`.github/workflows/ci.yml` runs on every pull request and every push to `main`:
install `requirements.txt` on Python 3.12, then two steps.

1. `pytest tests/ -m "not smoke"` — the unit suite.
2. `pytest tests/ -m smoke` — `tests/test_dashboard_smoke.py`, in its own
   process, so `dashboard/app.py` is imported cold the way Streamlit Cloud
   imports it. It renders the sidebar, every `(page, section)` pair in
   `dashboard/page_map.py` and every old menu name it redirects (so a section
   added to the map is covered without anyone remembering to add a test)
   through `streamlit.testing.v1.AppTest`, with S3, Alpaca, Finnhub, Anthropic
   and the notification senders stubbed, and fails on any uncaught exception or
   any attempt to open a socket.

No secrets, no network. Eight tests that already failed before CI existed are
marked `xfail(strict=False)` with the reason in the mark — they are stale test
harnesses, not product bugs, and fixing one turns it into an xpass rather than
breaking the build.

---

## Asset Universe

**Stocks (tradeable):** NVDA, QQQ, GOOGL, CRWD, ORCL, MSFT, AAPL, META, AMD  
**Crypto (tradeable):** BTC, SOL  
**Watchlist (signals only, no trades):** AVGO, AMZN, TSLA  

---

## Signal Pipeline Flow

```
MarketDataService
    → loads OHLCV from ParquetStore
    → FeatureEngine.compute_all()        # 30+ indicators
    → SignalDetector.detect()            # BUY / SELL / HOLD per strategy
    → ConfidenceScorer.score()           # 0.0–1.0 statistical score
    → NewsService.get_sentiment_summary() # fast keyword sentiment
    → LLMAnalysisService.enrich()        # reasoning text only
    → RiskManager.validate()             # position size, exposure, limits
    → DecisionEngine.decide()            # APPROVE / BLOCK + reason
    → ParquetStore.save_signals()        # persist for dashboard + audit
```

---

## Confidence Scoring — How It Works

The confidence score is **NOT** from an LLM. It is computed as:

```
base_confidence    = historical_win_rate(pattern, strategy, lookback=60_trades)
regime_multiplier  = 1.0 if bull_regime else 0.85
volume_multiplier  = 1.05 if high_volume else 0.95
final_confidence   = base_confidence × regime_multiplier × volume_multiplier
                     clamped to [0.0, 1.0]
```

Signals below the floor are **blocked** — never reach DecisionEngine. The floor
is `effective_risk.min_confidence`, not `risk.min_confidence`: in live mode the
bot trades on `live_risk` (0.62), and `ConfidenceScorer` gating on the paper
0.60 printed a block line that disagreed with the floor in force, and labelled
the near-miss row with a threshold the bot was not using. `RiskManager.validate()`
already applied the effective floor, so a 0.60-0.62 signal was stopped either
way — the same outcome under the wrong reason, one step late. Anything else
reading a limit the bot trades on uses `effective_risk` too.

---

## Quality Gate — Backtest Must Pass All 7

| Metric | Threshold |
|---|---|
| CAGR | ≥ 15% |
| Sharpe Ratio | ≥ 1.0 |
| Max Drawdown | ≤ 25% |
| Win Rate | ≥ 45% |
| Profit Factor | ≥ 1.5 |
| Calmar Ratio | ≥ 0.5 |
| Min Trades | ≥ 30 |

---

## Phase Status

| Phase | Status | What Was Built |
|---|---|---|
| 0 — Data Pipeline | ✅ COMPLETE | Polygon, Alpaca, Parquet store, FeatureEngine, NewsService, 22 tests |
| 1 — Signal Intelligence | 🔲 IN PROGRESS | SignalDetector, ConfidenceScorer, LLMAnalysisService, RiskManager, DecisionEngine |
| 1.5 — Backtesting | 🔲 PENDING | LEAN strategies, LEANBridge, QualityGate |
| 2 — Paper Trading | 🔲 PENDING | Scheduler, ModelMonitor, live Streamlit dashboard |
| 3 — Live Trading | 🔲 PENDING | Flip config to live, S3 sync, CloudWatch alerts |

---

## Dynamic Universe Discovery (Phase 2.5)

Files: src/discovery/trend_scanner.py, stock_screener.py, universe_manager.py
Dashboard: dashboard/pages/discovery.py
Tests: tests/test_discovery.py

Purpose: Automatically surface trending stocks NOT in the predefined universe.
Flow: TrendScanner → StockScreener → UniverseManager → approval gate → signal pipeline

Sources, in ranking order (discovery.source_weights; highest first):
- earnings (1.5) — recent EPS beats via Finnhub, confirmed where possible by an
  improving analyst recommendation mix. Off by default
  (discovery.earnings_scanner_enabled). One calendar call per scan plus at most
  earnings_max_enrich_calls recommendation calls, to stay in the free tier.
- strength (1.4) — near a 52-week high, on volume at least
  price_strength_min_volume_ratio of its own average, outperforming
  discovery.price_strength_benchmark over ~3 and ~6 months. Off by default
  (discovery.price_strength_enabled). Two reaches:
  - narrow (default): stored OHLCV only, no API calls, so it only sees tickers
    whose history is already stored — it re-surfaces, it does not discover.
  - wide (discovery.strength_universe_enabled): sweeps the most liquid US common
    shares, so it can find a climber never tracked before. The list comes from
    ONE Polygon grouped-daily call (one request covers every US ticker), cached
    and rebuilt every strength_universe_refresh_days; bars come from Alpaca's
    multi-symbol endpoint and are cached strength_universe_cache_hours, so the
    30-minute re-scan costs nothing.
  The volume floor is 0.8, NOT above-average: a steady climber grinds higher on
  quiet volume. Replaying Jul-Oct 2026, PANW sat near its 52-week high on 29
  days at a median volume ratio of 0.81 and beat SPY by 80-154pp, yet a 1.2
  threshold flagged it on 1 day of 88 and ANET on none. Check any such claim
  with scripts/check_strength_history.py before changing this.
- ipo (1.2) — listings 30-180 days old still holding above their first-day open,
  on volume at least ipo_min_volume_ratio of their own settled average, and
  beating the benchmark since listing. A new listing has no 52-week high and no
  6-month history, so the strength source cannot see it at all; this is the same
  idea measured over the life of the listing. One Finnhub calendar call per scan
  plus one bulk Alpaca bar fetch. Off by default (discovery.ipo_scanner_enabled).
  SPACs, units, warrants and anything that never priced are filtered out.
- news (1.0) — Finnhub mention velocity. movers (0.8) — Alpaca top gainers.
- reddit (0.5) — ApeWisdom mention spikes. Deliberately the lowest-weighted
  source: a small extra signal, never on its own a reason to buy.

Approval is a hybrid gate (UniverseManager._should_auto_approve), not all-or-nothing:
- discovery.auto_approve false → every discovered ticker waits for a human to
  click Approve in the dashboard. This is the default in src/config.py.
- discovery.auto_approve true (what config.yaml sets) → a ticker is approved
  automatically only if its discovery_score reaches
  discovery.auto_approve_min_score (currently 7.5). Anything weaker is stored
  as CANDIDATE and waits for a human, with the score shown on the dashboard so
  it is clear why. A parked candidate that later re-trends above the cutoff is
  promoted to APPROVED on that scan.
- The cutoff is on the DISCOVERY score (raw source signal × source weight), not
  on trade confidence. 7.5 is the lowest an earnings beat at
  earnings_min_surprise_pct can score (5.0 × 1.5), so fundamental evidence
  clears it unaided while chatter needs roughly a 15x mention spike.
- Lower the cutoff as the bot earns trust; auto_approve_min_score 0.0 restores
  approve-everything behaviour, and auto_approve false restores approve-nothing.

Shadow run (src/discovery/shadow_log.py, shadow_report.py — both off by default):
- discovery.shadow_log_enabled records every screened candidate (ticker,
  primary source, score, date, price at pick) to
  data/discovery/shadow/YYYY-MM.parquet. Recording alone changes no behaviour.
- discovery.shadow_sources defaults to ["earnings", "strength", "ipo"]: a new,
  evidence-based source records before it trades, and only leaves that list
  deliberately. It HOLDS BACK the named sources: a
  candidate only they found is recorded and dropped, never entering the
  watchlist or the universe. A candidate a live source also found is
  unaffected, so shadowing never suppresses live finds.
- Score the picks with `python scripts/shadow_report.py` or the Shadow Run
  section of the dashboard's Discovery page: forward return at 5, 10 and 20
  TRADING days per source, win rate, and median excess vs
  discovery.price_strength_benchmark. A pick too recent to score reads as None,
  never 0.
- Use it to judge a new source on this account's own picks before trusting it.

Key rules:
- Auto-approval never skips the rest of the pipeline: approved tickers still
  need confidence >= 0.60 to generate orders
- All existing RiskManager rules apply to dynamically approved tickers
- Reddit scanning degrades gracefully if PRAW not installed (logs warning, returns [])
- Never modify config.yaml automatically — approved tickers stored in data/discovery/watchlist.parquet
- A scan speaks up only when a stock is newly on the watchlist, and then it
  names it. `add_candidates` returns a count that bumps for a re-trending
  candidate it merely refreshed, so the count cannot say what was added;
  `UniverseManager.last_outcome` records an `OUTCOME_*` per ticker and
  `src/discovery/scan_report.py` turns that into the words — the log line names
  every ticker that passed screening and why each was or was not added, the
  alert names only the new ones. The alert distinguishes approved (can produce
  signals) from waiting (does nothing until a human approves it), and says no
  shares were bought, because the old `20 trending, 3 passed, 0 new` named no
  stock and read as though a trade might have happened. The scan runs every 30
  minutes, so an alert either way is ~19 a day that say nothing. The scheduler
  passes `per_ticker_alerts=False` since its grouped alert covers the same
  event; the dashboard's Run Scan Now keeps the per-ticker ones.
- Ticker blocklist for Reddit parsing (common English words that look like tickers):
  IT, AT, BE, DO, GO, IF, IN, IS, ME, MY, NO, OF, ON, OR, SO, TO, UP, US, WE,
  ARE, FOR, THE, CAN, BIG, ALL, NEW, NOW, WHO, HOW, WHY, GET, SET, GOOD, REAL,
  COST, MOVE, HIGH, FULL, OPEN, JUST, LAST, NEXT, ALSO, THEN, WELL, BACK, INTO

---

## Current Task — Build Phase 1

Files to create (in order):
1. `src/signals/strategies/momentum.py`
2. `src/signals/strategies/trend_following.py`
3. `src/signals/strategies/volatility_breakout.py`
4. `src/signals/signal_detector.py`
5. `src/signals/confidence_scorer.py`
6. `src/llm/llm_analysis_service.py`
7. `src/risk/risk_manager.py`
8. `src/execution/decision_engine.py`
9. `tests/test_phase1.py`

After writing each module, run: `pytest tests/test_phase1.py -v`
Fix all failures before moving to the next module.

---

## API Keys Setup

Keys live in `.env` (local dev). Copy `.env.example` → `.env` and fill in:
- `ALPACA_API_KEY` + `ALPACA_SECRET_KEY` — from paper trading dashboard
- `POLYGON_API_KEY` — from polygon.io
- `FINNHUB_API_KEY` — from finnhub.io
- `ANTHROPIC_API_KEY` — from console.anthropic.com

---

## How to Run Things

```powershell
# Activate virtual environment (Windows)
.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run all tests
pytest tests/ -v

# Run only Phase 0 tests
pytest tests/test_phase0.py -v

# First-time data fetch (needs API keys in .env)
python scripts/setup.py

# Start Streamlit dashboard (Phase 2+)
streamlit run dashboard/app.py
```

---

## Coding Conventions

- Type hints on all function signatures
- Docstrings on all public methods (what it does, args, returns)
- Loguru for logging: `from loguru import logger`
- Retry with tenacity on all external API calls
- Return empty DataFrame (not None) when no data available
- Never raise exceptions silently — log then re-raise or return safe default
- Test files mirror src structure: `src/signals/x.py` → `tests/test_phase1.py`
