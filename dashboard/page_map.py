"""
dashboard/page_map.py — What the dashboard's menu holds, in one place.

The sidebar used to list 19 pages, which is more than a person can scan, and
several of them answered the same question from different angles. They are now
six pages, each with sections picked inside the page. Nothing was removed: every
view that used to be a menu entry is a section of one of the six.

The map lives in its own module, imports nothing but the standard library, and
is read by three callers: the sidebar, the dispatch in app.py, and the tests
(including the CI page-load check, so a new section is covered the moment it is
added here).

A target is either "function_name" — a page function defined in app.py — or
"module.path:function_name", imported when that section is rendered and not
before, so opening one page does not import the others.
"""
from __future__ import annotations

from typing import Optional

# page → ordered sections, each a (label, target) pair. Order matters: the
# first page is the home screen, and the first section is what a page opens on.
PAGES: dict[str, list[tuple[str, str]]] = {
    "Today": [
        ("Overview", "dashboard.views.today:render_today_page"),
        ("Activity", "dashboard.views.activity_feed:render_activity_feed_page"),
    ],
    "Positions": [
        ("Portfolio", "page_portfolio"),
        ("Stops & Targets", "dashboard.views.stops_tp:render_stops_tp_page"),
        ("P&L", "dashboard.views.pnl_tracker:render_pnl_tracker_page"),
        ("Risk", "dashboard.views.risk:render_risk_page"),
    ],
    "Signals": [
        ("Today's Signals", "page_signals"),
        ("Sentiment", "dashboard.views.sentiment:render_sentiment_page"),
        ("ML Ensemble", "dashboard.views.ml_ensemble_status:render_ml_ensemble_page"),
    ],
    "Discovery": [
        ("Candidates", "dashboard.views.discovery:render_discovery_page"),
        ("Watchlist Alerts",
         "dashboard.views.watchlist_alerts:render_watchlist_alerts_page"),
    ],
    "Performance": [
        ("Report Card", "dashboard.views.report_card:render_report_card_page"),
        ("Strategies",
         "dashboard.views.strategy_performance:render_strategy_performance_page"),
        ("Missed Trades", "dashboard.views.missed_trades:render_missed_trades_page"),
        ("Monitor", "page_monitor"),
        ("Backtest", "dashboard.views.backtest:render_backtest_page"),
        ("Audit Log", "page_audit"),
    ],
    "Settings": [
        ("Config Editor", "dashboard.views.config_editor:render_config_editor_page"),
        ("Live Trading", "page_live_trading"),
        ("How It Works", "dashboard.views.onboarding:render_onboarding_page"),
    ],
}

# Sidebar icons, kept beside the map rather than in the sidebar code so a new
# page cannot be added without one.
PAGE_ICONS: dict[str, str] = {
    "Today": "🏠",
    "Positions": "💼",
    "Signals": "🎯",
    "Discovery": "🔍",
    "Performance": "📈",
    "Settings": "⚙️",
}

# The page the dashboard opens on.
HOME = "Today"

# Where an old menu entry went, so a bookmark, a link in a page's text or an
# older session_state value still lands somewhere sensible instead of a blank
# screen. Keyed by the page name as the sidebar used to spell it.
LEGACY_PAGES: dict[str, tuple[str, str]] = {
    "Signals Today": ("Signals", "Today's Signals"),
    "Activity Feed": ("Today", "Activity"),
    "Portfolio": ("Positions", "Portfolio"),
    "Stops & TPs": ("Positions", "Stops & Targets"),
    "P&L Tracker": ("Positions", "P&L"),
    "Risk": ("Positions", "Risk"),
    "Sentiment": ("Signals", "Sentiment"),
    "ML Ensemble": ("Signals", "ML Ensemble"),
    "Watchlist Alerts": ("Discovery", "Watchlist Alerts"),
    "Report Card": ("Performance", "Report Card"),
    "Strategy Performance": ("Performance", "Strategies"),
    "Monitor": ("Performance", "Monitor"),
    "Backtest": ("Performance", "Backtest"),
    "Audit Log": ("Performance", "Audit Log"),
    "Config Editor": ("Settings", "Config Editor"),
    "Live Trading": ("Settings", "Live Trading"),
    "How It Works": ("Settings", "How It Works"),
}


def section_key(page: str) -> str:
    """The session_state key holding which section of a page is showing."""
    return f"section::{page}"


def sections(page: str) -> list[str]:
    """Section labels for a page, in order. Empty for an unknown page."""
    return [label for label, _ in PAGES.get(page, [])]


def target_for(page: str, section: Optional[str] = None) -> Optional[str]:
    """
    The render target for a section, or for a page's first section.

    Args:
        page:    Page name as the sidebar spells it.
        section: Section label, or None for the page's opening section.

    Returns:
        The target string, or None when the page or section is unknown.
    """
    entries = PAGES.get(page)
    if not entries:
        return None
    if section is None:
        return entries[0][1]
    for label, target in entries:
        if label == section:
            return target
    return None


def resolve_legacy(page: str) -> Optional[tuple[str, str]]:
    """Map an old menu entry to its (page, section) home, or None."""
    return LEGACY_PAGES.get(page)


def all_sections() -> list[tuple[str, str]]:
    """Every (page, section) pair the menu can reach, in menu order."""
    return [(page, label) for page, entries in PAGES.items() for label, _ in entries]
