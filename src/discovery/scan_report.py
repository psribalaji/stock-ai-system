"""
discovery/scan_report.py — Turns the result of a discovery scan into words.

A discovery scan looks for stocks that are trending and puts the promising ones
on the watchlist. It never places an order. The alert it used to send read

    Discovery scan — 20 trending, 3 passed, 0 new

which names no stock, does not say what "passed" means, and does not say whether
a trade happened. Since the scan runs every 30 minutes on the clock it also
arrived around 19 times a day saying nothing had changed.

This module builds two strings from one scan:

  * ``log_line`` — always written to the log, and it names every ticker that
    passed screening along with the reason it was or was not added.
  * ``alert``    — sent to the phone ONLY when a stock is newly on the
    watchlist. It names the stocks, says whether they can produce signals yet,
    and says in plain words that no trade happened.

No Streamlit, no I/O, no config: callers do the scanning and the sending, this
only does the wording, so the wording can be tested.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from src.discovery.universe_manager import (
    OUTCOME_ADDED,
    OUTCOME_ALREADY_APPROVED,
    OUTCOME_AUTO_APPROVED,
    OUTCOME_HELD_BACK,
    OUTCOME_IGNORED,
    OUTCOME_PROMOTED,
    OUTCOME_REFRESHED,
)

# Why a ticker that passed screening did not end up newly on the watchlist,
# in words someone who does not follow the code can read.
_NOT_ADDED_REASONS: dict[str, str] = {
    OUTCOME_HELD_BACK:        "found only by a source that is still being trialled, "
                              "so it was recorded but not acted on",
    OUTCOME_REFRESHED:        "already on the watchlist waiting for your approval",
    OUTCOME_ALREADY_APPROVED: "already approved and able to trade",
    OUTCOME_IGNORED:          "you ignored it earlier",
}

# Not an outcome of add_candidates: the scheduler drops these before calling it.
REASON_IN_UNIVERSE = "already one of the stocks in the config universe"

# The fallback, so an outcome this module has not been taught still reads as
# something rather than silently vanishing from the log line.
_REASON_UNKNOWN = "not added (no reason recorded)"


@dataclass
class ScanReport:
    """
    What to log and what — if anything — to send after a discovery scan.

    Attributes:
        log_line: Always log this. Names every ticker that passed screening.
        alert: Send this to the notification channel, or None to send nothing.
        alert_level: The notify() level to send `alert` at.
        newly_watched: Tickers newly on the watchlist, approved or not.
        not_added: Plain-words reason -> the tickers it applies to, for every
            ticker that passed screening but did not end up newly watched.
    """

    log_line: str
    alert: Optional[str] = None
    alert_level: str = "discovery"
    newly_watched: list[str] = field(default_factory=list)
    not_added: dict[str, list[str]] = field(default_factory=dict)

    def not_added_lines(self) -> str:
        """
        Render not_added as markdown bullets for the dashboard.

        Returns:
            One bullet per reason, or "" when every passed ticker was added.
        """
        return "\n".join(
            f"- **{_join(tickers)}** — {reason}" for reason, tickers in self.not_added.items()
        )


def _join(tickers: list[str]) -> str:
    """
    Join tickers the way a person writes a list.

    Args:
        tickers: Ticker symbols, already in the order to show.

    Returns:
        "ABC", "ABC and DEF", or "ABC, DEF and GHI".
    """
    if not tickers:
        return ""
    if len(tickers) == 1:
        return tickers[0]
    return f"{', '.join(tickers[:-1])} and {tickers[-1]}"


def build_scan_report(
    trending: int,
    passed: list[str],
    outcome: dict[str, str],
    in_universe: list[str],
) -> ScanReport:
    """
    Describe one discovery scan in plain words.

    Args:
        trending: How many tickers the scanners surfaced before screening.
        passed: Tickers that passed screening, in the order found.
        outcome: UniverseManager.last_outcome — ticker -> OUTCOME_*. Covers the
            tickers handed to add_candidates, so not the ones in `in_universe`.
        in_universe: Tickers that passed but were dropped before the watchlist
            because they are already in the config universe.

    Returns:
        A ScanReport. `alert` is None unless at least one ticker is newly on the
        watchlist, so a scan that changed nothing stays in the log.
    """
    approved = [t for t in passed if outcome.get(t) in (OUTCOME_AUTO_APPROVED, OUTCOME_PROMOTED)]
    waiting  = [t for t in passed if outcome.get(t) == OUTCOME_ADDED]
    newly_watched = approved + waiting

    # ── The log line: every passed ticker, with its reason ────────────────────
    in_universe_set = set(in_universe)
    not_added: dict[str, list[str]] = {}
    for ticker in passed:
        if ticker in newly_watched:
            continue
        if ticker in in_universe_set:
            reason = REASON_IN_UNIVERSE
        else:
            reason = _NOT_ADDED_REASONS.get(outcome.get(ticker, ""), _REASON_UNKNOWN)
        not_added.setdefault(reason, []).append(ticker)

    parts = [
        f"[Discovery] Scan complete: {trending} trending, "
        f"{len(passed)} passed screening, {len(newly_watched)} newly on the watchlist"
    ]
    if passed:
        parts.append(f"passed: {_join(passed)}")
    if approved:
        parts.append(f"added and able to trade: {_join(approved)}")
    if waiting:
        parts.append(f"added, waiting for approval: {_join(waiting)}")
    for reason, tickers in not_added.items():
        parts.append(f"not added — {reason}: {_join(tickers)}")
    log_line = ". ".join(parts) + "."

    if not newly_watched:
        return ScanReport(log_line=log_line, alert=None, newly_watched=[], not_added=not_added)

    # ── The alert: only when something is newly on the watchlist ──────────────
    count = len(newly_watched)
    noun = "stock" if count == 1 else "stocks"
    lines = [f"Discovery scan: {count} new {noun} on the watchlist."]
    if approved:
        verb = "It can" if len(approved) == 1 else "They can"
        lines.append(
            f"Approved: {_join(approved)}. {verb} produce signals from the next "
            f"scoring cycle, if the numbers justify one."
        )
    if waiting:
        pronoun = "it" if len(waiting) == 1 else "them"
        lines.append(
            f"Waiting for you: {_join(waiting)}. Nothing happens with "
            f"{pronoun} until you approve {pronoun} on the dashboard's Discovery page."
        )
    lines.append("No shares were bought or sold — a discovery scan only picks what to watch.")

    return ScanReport(
        log_line=log_line,
        alert="\n".join(lines),
        alert_level="discovery",
        newly_watched=newly_watched,
        not_added=not_added,
    )
