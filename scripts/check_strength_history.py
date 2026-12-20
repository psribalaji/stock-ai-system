#!/usr/bin/env python
"""
scripts/check_strength_history.py — Would the wide strength scan have flagged a
ticker, on each day of a past window?

Discovery never surfaced steady climbers while the bot ran, because it only
watched Reddit spikes, news mentions and the day's top gainers. This replays the
price-strength rules day by day over a past window, so the claim that the wide
scan would have caught a given name can be checked rather than asserted.

Read-only: fetches bars, writes nothing, places no orders.

Usage:
    python scripts/check_strength_history.py PANW --from 2026-07-01 --to 2026-10-31
    python scripts/check_strength_history.py PANW ANET CRWD --from 2026-07-01 --to 2026-10-31
"""
from __future__ import annotations

import argparse
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

_ROOT = Path(__file__).parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import pandas as pd  # noqa: E402

from src.config import get_config  # noqa: E402
from src.discovery.trend_scanner import TrendScanner  # noqa: E402


def _as_of(df: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Return only the bars that existed on cutoff — no lookahead."""
    idx = pd.to_datetime(df["timestamp"], utc=True)
    return df[idx <= cutoff].reset_index(drop=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Replay the price-strength rules over a past window.")
    ap.add_argument("tickers", nargs="+", help="symbols to check")
    ap.add_argument("--from", dest="start", required=True, help="window start, YYYY-MM-DD")
    ap.add_argument("--to", dest="end", required=True, help="window end, YYYY-MM-DD")
    ap.add_argument("--every", type=int, default=5, help="check every N trading days (default 5)")
    args = ap.parse_args()

    cfg       = get_config().discovery
    benchmark = str(getattr(cfg, "price_strength_benchmark", "SPY") or "SPY").upper()
    pct_high  = float(getattr(cfg, "price_strength_pct_of_52w_high", 0.95))
    min_vol   = float(getattr(cfg, "price_strength_min_volume_ratio", 1.2))
    min_3m    = float(getattr(cfg, "price_strength_min_rel_3m", 0.05))
    min_6m    = float(getattr(cfg, "price_strength_min_rel_6m", 0.10))

    start = date.fromisoformat(args.start)
    end   = date.fromisoformat(args.end)
    # Enough history before the window for a 52-week high to exist on day one.
    days  = (date.today() - start).days + 400

    from src.ingestion.alpaca_client import AlpacaClient

    symbols = [t.upper() for t in args.tickers]
    print(f"Fetching {len(symbols) + 1} tickers x {days}d ...")
    bars = AlpacaClient().get_daily_bars_multi([benchmark] + symbols, days=days)

    bench = bars.get(benchmark)
    if bench is None or bench.empty:
        print(f"No {benchmark} bars — cannot measure relative strength.")
        return 1

    print(f"\nRules: close >= {pct_high:.0%} of 52w high, volume ratio >= {min_vol}, "
          f"vs {benchmark} >= +{min_3m:.0%} (3m) and +{min_6m:.0%} (6m)\n")

    scanner = TrendScanner.__new__(TrendScanner)   # rules only, no API clients
    scanner.config = get_config()

    exit_code = 0
    for symbol in symbols:
        df = bars.get(symbol)
        if df is None or df.empty:
            print(f"{symbol}: no bars returned")
            exit_code = 1
            continue

        idx   = pd.to_datetime(df["timestamp"], utc=True)
        window = sorted({d.date() for d in idx if start <= d.date() <= end})
        checked = window[::max(1, args.every)]

        hits = []
        rows = []
        for day in checked:
            cutoff   = pd.Timestamp(day, tz="UTC") + timedelta(days=1)
            tdf      = _as_of(df, cutoff)
            bdf      = _as_of(bench, cutoff)
            if tdf.empty or bdf.empty:
                continue
            bench_close = bdf["close"].astype(float).reset_index(drop=True)
            m = scanner._strength_metrics(tdf, bench_close, pct_high)
            if m is None:
                rows.append((day, None))
                continue
            qualified = (m["volume_ratio"] >= min_vol
                         and m["rel_3m"] >= min_3m
                         and m["rel_6m"] >= min_6m)
            rows.append((day, (m, qualified)))
            if qualified:
                hits.append(day)

        print(f"=== {symbol} ===")
        print(f"{'date':12s} {'close':>9s} {'vol ratio':>10s} {'vs bm 3m':>9s} {'vs bm 6m':>9s}  flagged")
        for day, payload in rows:
            if payload is None:
                print(f"{day!s:12s} {'—':>9s} {'—':>10s} {'—':>9s} {'—':>9s}  "
                      f"no (not near 52w high / too little history)")
                continue
            m, ok = payload
            print(f"{day!s:12s} {m['close']:9.2f} {m['volume_ratio']:10.2f} "
                  f"{m['rel_3m'] * 100:+8.1f}pp {m['rel_6m'] * 100:+8.1f}pp  "
                  f"{'YES' if ok else 'no'}")

        if hits:
            print(f"\n{symbol}: would have been flagged on {len(hits)} of "
                  f"{len(rows)} checked days, first on {hits[0]}.\n")
        else:
            print(f"\n{symbol}: never qualified in this window.\n")

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
