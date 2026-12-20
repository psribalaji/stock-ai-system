#!/usr/bin/env python
"""
scripts/shadow_report.py — Score the discovery shadow run, per source.

Read-only: reads data/discovery/shadow/*.parquet plus price history, prints a
table, writes nothing and places no orders.

Usage:
    python scripts/shadow_report.py                 # summary per source
    python scripts/shadow_report.py --picks         # also list every pick
    python scripts/shadow_report.py --min-picks 5   # hide thin sources
    python scripts/shadow_report.py --csv out.csv   # save the summary
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import pandas as pd  # noqa: E402

from src.discovery.shadow_report import ShadowReport, HORIZONS  # noqa: E402


def _fmt(v, suffix: str = "%") -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "—"
    return f"{v:+.2f}{suffix}" if suffix == "%" else f"{v}"


def main() -> int:
    ap = argparse.ArgumentParser(description="Score discovery shadow-run picks per source.")
    ap.add_argument("--picks", action="store_true", help="list every scored pick too")
    ap.add_argument("--min-picks", type=int, default=1,
                    help="hide sources with fewer scored picks than this (default 1)")
    ap.add_argument("--csv", type=str, default=None, help="write the summary to this CSV path")
    args = ap.parse_args()

    report = ShadowReport()
    status = report.status()

    print("\n=== Discovery shadow run ===")
    if status["picks"] == 0:
        print("No picks recorded yet.")
        print("Turn it on with discovery.shadow_log_enabled: true in config.yaml,")
        print("and name the sources to hold back in discovery.shadow_sources.")
        return 0

    print(f"Picks recorded : {status['picks']}  ({status['held_back']} held back from trading)")
    print(f"Window         : {status['first']} → {status['last']}")
    print(f"Sources         : {', '.join(status['sources'])}")
    print(f"Old enough for a 20-day number: {status['mature_20d']}")

    picks, summary = report.build(min_picks=args.min_picks)

    if summary.empty:
        print("\nNothing scoreable yet — picks need at least 6 trading days of history.")
        return 0

    print("\n--- Per source: forward return after N trading days ---")
    header = f"{'source':10s} {'picks':>6s} {'held':>5s} {'score':>6s}"
    for h in HORIZONS:
        header += f" | {f'{h}d med':>8s} {f'{h}d win':>7s} {f'{h}d vs bm':>9s} {f'n':>4s}"
    print(header)
    print("-" * len(header))

    for _, r in summary.iterrows():
        line = f"{str(r['source']):10s} {int(r['picks']):6d} {int(r['held_back']):5d} {r['avg_score']:6.1f}"
        for h in HORIZONS:
            win = r.get(f"win_rate_{h}")
            line += (
                f" | {_fmt(r.get(f'median_{h}')):>8s}"
                f" {('—' if win is None or pd.isna(win) else f'{win*100:.0f}%'):>7s}"
                f" {_fmt(r.get(f'excess_{h}')):>9s}"
                f" {int(r.get(f'n_{h}') or 0):4d}"
            )
        print(line)

    print("\n'med' = median forward return, 'win' = share of picks positive,")
    print("'vs bm' = median return minus the benchmark over the same window,")
    print("'n' = picks with enough history to score at that horizon.")
    print("A source only earns trust on 'vs bm' being positive across horizons.")

    if args.picks:
        cols = ["pick_date", "ticker", "primary_source", "discovery_score", "held_back"]
        cols += [f"ret_{h}" for h in HORIZONS] + [f"excess_{h}" for h in HORIZONS]
        have = [c for c in cols if c in picks.columns]
        print("\n--- Every pick ---")
        print(picks[have].to_string(index=False))

    if args.csv:
        summary.to_csv(args.csv, index=False)
        print(f"\nSummary written to {args.csv}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
