"""
tests/test_dashboard_smoke.py — Does the dashboard still start, and does every
page render?

The hosted dashboard went down after a release with an ImportError raised at
app import: the page was correct on main, but nothing in the suite ever imported
app.py, so no test could have caught it. This renders the real app through
Streamlit's own test harness and fails on any uncaught exception, on the sidebar
and on every (page, section) pair the menu can reach.

Everything outside the process is stubbed: S3, Alpaca, Finnhub, Anthropic and
the notification senders. A socket guard records any attempt to open a network
connection and the tests assert there were none, so a page that quietly swallows
a failed API call still fails the suite rather than passing for the wrong reason.

Run on its own in CI (`-m smoke`) so the app is imported into a fresh process,
the way Streamlit Cloud imports it.
"""
from __future__ import annotations

import socket
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

_ROOT = Path(__file__).parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

_APP = _ROOT / "dashboard" / "app.py"

pytestmark = pytest.mark.smoke


# ── Stubs ─────────────────────────────────────────────────────────


class _MissingKey(Exception):
    """Stands in for botocore's NoSuchKey."""
    response = {"Error": {"Code": "NoSuchKey"}}


class _FakeS3:
    """An S3 client that holds nothing and reaches nothing."""

    def head_object(self, **_kwargs):
        raise _MissingKey()

    def get_object(self, **_kwargs):
        raise _MissingKey()

    def download_file(self, *_args, **_kwargs):
        raise _MissingKey()

    def upload_file(self, *_args, **_kwargs):
        raise AssertionError("the dashboard must not upload to S3")

    def list_objects_v2(self, **_kwargs):
        return {"Contents": []}

    def get_paginator(self, _name):
        paginator = MagicMock()
        paginator.paginate.return_value = [{"Contents": []}]
        return paginator

    def assume_role(self, **_kwargs):
        return {"Credentials": {
            "AccessKeyId": "test", "SecretAccessKey": "test",
            "SessionToken": "test",
            "Expiration": datetime.now(timezone.utc) + timedelta(hours=1),
        }}


def _fake_account():
    account = MagicMock()
    account.portfolio_value = "1000"
    account.last_equity = "1000"
    account.cash = "500"
    account.equity = "1000"
    account.buying_power = "1000"
    account.trading_blocked = False
    account.account_blocked = False
    account.status = "ACTIVE"
    return account


class _FakeAlpaca:
    """Enough of AlpacaClient for every page that touches it."""

    def __init__(self, *_args, **_kwargs):
        self._trading_client = MagicMock()
        self._trading_client.get_account.return_value = _fake_account()
        self._trading_client.get_all_positions.return_value = []
        self._trading_client.get_orders.return_value = []
        self._trading_client.get_asset.return_value = MagicMock(tradable=True)
        # Shapes match the real client's: an empty equity curve, not a mock.
        self._trading_client.get_portfolio_history.return_value = MagicMock(
            timestamp=[], equity=[], profit_loss=[],
        )

    def get_account(self):
        # The real client returns a plain dict, not the broker's object: the
        # dashboard caches this, and a mock cannot be pickled.
        account = _fake_account()
        return {
            "portfolio_value": float(account.portfolio_value),
            "cash": float(account.cash),
            "buying_power": float(account.buying_power),
            "equity": float(account.equity),
            "last_equity": float(account.last_equity),
            "daytrade_count": 0,
            "trading_blocked": False,
        }

    def get_positions(self):
        # The real client returns a DataFrame, empty when flat.
        return pd.DataFrame()

    def get_funding_history(self, *_args, **_kwargs):
        # An account the broker records no deposits for is a state the money
        # section has to render — marked the way the real client marks it, so
        # the page takes the same branch here as it does in the wild.
        return self._marked_empty()

    def get_portfolio_history(self, *_args, **_kwargs):
        return self._marked_empty()

    @staticmethod
    def _marked_empty() -> pd.DataFrame:
        frame = pd.DataFrame()
        frame.attrs["status"] = "empty"
        frame.attrs["reason"] = None
        return frame

    def get_recent_bars(self, *_args, **_kwargs):
        return pd.DataFrame()

    def get_daily_bars_multi(self, *_args, **_kwargs):
        return {}

    def get_latest_price(self, *_args, **_kwargs):
        return 0.0

    def get_top_movers(self, *_args, **_kwargs):
        return []

    def close_all_positions(self):
        raise AssertionError("the dashboard must not close positions in a test")


class _FakeFinnhub:
    def __init__(self, *_args, **_kwargs):
        pass

    def company_news(self, *_args, **_kwargs):
        return []

    def earnings_calendar(self, *_args, **_kwargs):
        return {"earningsCalendar": []}

    def ipo_calendar(self, *_args, **_kwargs):
        return {"ipoCalendar": []}

    def recommendation_trends(self, *_args, **_kwargs):
        return []


@pytest.fixture
def connections():
    """Record and block every attempt to open a network connection."""
    attempts: list = []
    real_connect = socket.socket.connect

    def _blocked(self, address, *args, **kwargs):
        attempts.append(address)
        raise OSError("network access is blocked in tests")

    socket.socket.connect = _blocked
    try:
        yield attempts
    finally:
        socket.socket.connect = real_connect


@pytest.fixture
def app(monkeypatch, tmp_path, connections):
    """
    The dashboard with every outside dependency stubbed.

    Storage points at an empty tmp directory and S3 sync is off, so a page that
    reads data finds none — which is a state it must render, not crash on.
    """
    import boto3

    monkeypatch.setenv("STOCKAI_NOTIFY", "0")
    monkeypatch.delenv("STOCKAI_DASHBOARD_ALLOW_ACTIONS", raising=False)

    monkeypatch.setattr(boto3, "client", lambda *a, **k: _FakeS3())

    import src.ingestion.alpaca_client as alpaca_module
    monkeypatch.setattr(alpaca_module, "AlpacaClient", _FakeAlpaca)

    try:
        import finnhub
        monkeypatch.setattr(finnhub, "Client", _FakeFinnhub)
    except ImportError:  # pragma: no cover
        pass

    try:
        import anthropic
        monkeypatch.setattr(anthropic, "Anthropic", lambda *a, **k: MagicMock())
    except ImportError:  # pragma: no cover
        pass

    # Fresh, empty storage. Config is loaded once and cached, so adjust the
    # cached object rather than rewriting config.yaml.
    from src.config import get_config
    cfg = get_config()
    monkeypatch.setattr(cfg.data, "storage_path", str(tmp_path), raising=False)
    monkeypatch.setattr(cfg.data, "sync_to_s3", False, raising=False)
    monkeypatch.setattr(cfg.trading, "mode", "paper", raising=False)

    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(str(_APP), default_timeout=60)


# ── Pages, read from the app itself ───────────────────────────────


def _sidebar_pages() -> list[str]:
    """Every page the sidebar can reach, as the page map registers them."""
    from dashboard.page_map import PAGES

    assert PAGES, "the page map is empty — did the sidebar change shape?"
    return list(PAGES)


def _menu_sections() -> list[tuple[str, str]]:
    """
    Every (page, section) pair, so each view is still rendered by CI.

    Read from dashboard/page_map.py rather than scraped from app.py: a section
    added to the map is covered here without anyone remembering to add it.
    """
    from dashboard.page_map import all_sections

    pairs = all_sections()
    assert len(pairs) >= len(_sidebar_pages()), "the page map lost its sections"
    return pairs


def _legacy_names() -> list[str]:
    """The old menu names, which bookmarks and open tabs still carry."""
    from dashboard.page_map import LEGACY_PAGES

    return sorted(LEGACY_PAGES)


def _describe(at) -> str:
    """Readable failure text for an uncaught exception in a rendered page."""
    return "\n".join(f"{e.value}\n{e.stack_trace}" for e in at.exception)


# ── Tests ─────────────────────────────────────────────────────────


class TestDashboardStarts:

    def test_the_app_imports_and_renders(self, app, connections):
        """The failure that took the hosted dashboard down: an import error."""
        at = app.run()
        assert not at.exception, _describe(at)
        assert connections == [], f"the dashboard opened a connection: {connections}"

    def test_the_sidebar_is_there(self, app):
        at = app.run()
        labels = [b.label for b in at.sidebar.button]
        assert any("Refresh" in label for label in labels)
        assert len(labels) >= len(_sidebar_pages())

    def test_read_only_banner_without_the_flag(self, app):
        """With actions off, the sidebar says so — #15's gate, end to end."""
        at = app.run()
        text = " ".join(w.value for w in at.sidebar.warning)
        assert "read-only" in text.lower()


class TestEveryPageRenders:

    @pytest.mark.parametrize("page,section", _menu_sections(),
                             ids=[f"{p}-{s}" for p, s in _menu_sections()])
    def test_section_renders_without_an_exception(self, app, connections, page, section):
        from dashboard.page_map import section_key

        app.session_state["page"] = page
        app.session_state[section_key(page)] = section
        at = app.run()
        assert not at.exception, f"{page} › {section} raised:\n{_describe(at)}"
        assert connections == [], f"{page} › {section} opened a connection: {connections}"

    @pytest.mark.parametrize("legacy", _legacy_names())
    def test_an_old_page_name_still_lands_somewhere(self, app, connections, legacy):
        """A browser tab left open across the merge must not render nothing."""
        from dashboard.page_map import LEGACY_PAGES

        app.session_state["page"] = legacy
        at = app.run()
        assert not at.exception, f"{legacy} raised:\n{_describe(at)}"
        assert connections == [], f"{legacy} opened a connection: {connections}"

        # It lands on the section that now holds it, not merely on some page.
        page, section = LEGACY_PAGES[legacy]
        assert at.session_state["page"] == page
        captions = " ".join(c.value for c in at.caption)
        assert f"{page} › {section}" in captions, captions
