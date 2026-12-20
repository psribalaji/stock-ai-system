"""
discovery/ticker_filters.py — Shared symbol filters for discovery sources.

Lives in its own module so the scanners and the universe builder can share one
definition without importing each other.
"""
from __future__ import annotations


def is_non_common_share(symbol: str) -> bool:
    """
    True for symbols that aren't plain common stock.

    Excludes anything with a '.', '/' or digit, and 5-letter Nasdaq symbols
    whose 5th letter marks a warrant (W), right (R) or unit (U) — e.g. FVNNU,
    BIAFW, IRHOR. These dominate the daily top-gainers and IPO calendars but
    fail screening and waste rate-limited API calls.

    Args:
        symbol: Ticker symbol.

    Returns:
        Whether the symbol should be skipped.
    """
    if not symbol or not symbol.isalpha():
        return True
    return len(symbol) == 5 and symbol[-1] in "WRU"
