"""
tests/test_broker_account.py — Every broker call speaks to the same account.

Why this exists: the hosted dashboard showed a live account value next to a
blank "paid in", and the first theory was that the deposit and history reads
were resolving to a different account from the one get_account() reached — a
second base URL, a second key, a paper endpoint for some calls and the live one
for others. That turned out not to be the cause, but nothing in the code said it
could not be: the endpoint, the keys and the mode are settled in one place and
nothing checked that they stayed that way.

These tests pin it. One client, built once, from one mode and one pair of keys,
used by every call that touches the account. If someone later gives a method its
own client or its own base URL, CI says so here.

No network, no live config file, no S3, no notifications: the config and the
keys are fabricated and the alpaca classes are replaced with recorders.
"""
from __future__ import annotations

import inspect
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


# Every call that reads or writes the account, with arguments that reach the
# trading client without needing real data back. Anything added to AlpacaClient
# that touches the account belongs in this list — the last test in the file
# fails when one is missing.
ACCOUNT_CALLS: dict[str, tuple] = {
    "get_account": (),
    "get_positions": (),
    "get_funding_history": (),
    "get_portfolio_history": (),
    "cancel_all_orders": (),
    "close_all_positions": (),
    "validate_connection": (),
}


class _FakeConfig:
    """Just enough config for the client: the mode, and the data feed."""

    class _Data:
        alpaca_feed = "iex"

    def __init__(self, paper: bool):
        self.is_paper = paper
        self.is_live = not paper
        self.data = self._Data()


class _Recorder:
    """A trading client that answers everything and remembers who was asked."""

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.calls: list[str] = []

    def __getattr__(self, name):
        # Any attribute is a callable that records itself and returns nothing
        # useful; these tests are about which object was asked, not the answer.
        def _call(*_args, **_kwargs):
            self.calls.append(name)
            return []
        return _call


@pytest.fixture
def broker(monkeypatch):
    """
    A factory for AlpacaClient with every outside thing replaced.

    Returns a callable taking paper=True/False and giving back
    (client, built) where `built` is every trading client that was constructed —
    so a second one shows up as a second entry.
    """
    import alpaca.data.historical as data_historical
    import alpaca.data.live as data_live
    import alpaca.trading.client as trading_client_module

    import src.ingestion.alpaca_client as module

    def _make(paper: bool):
        built: list[_Recorder] = []

        def _trading(**kwargs):
            recorder = _Recorder(**kwargs)
            built.append(recorder)
            return recorder

        monkeypatch.setattr(trading_client_module, "TradingClient", _trading)
        monkeypatch.setattr(data_historical, "StockHistoricalDataClient",
                            lambda **kwargs: _Recorder(**kwargs))
        monkeypatch.setattr(data_live, "StockDataStream",
                            lambda **kwargs: _Recorder(**kwargs))
        monkeypatch.setattr(module, "get_config", lambda: _FakeConfig(paper))

        class _Keys:
            @staticmethod
            def alpaca_api_key():
                return "PAPER-KEY" if paper else "LIVE-KEY"

            @staticmethod
            def alpaca_secret_key():
                return "PAPER-SECRET" if paper else "LIVE-SECRET"

        monkeypatch.setattr(module, "Secrets", _Keys)
        return module.AlpacaClient(), built

    return _make


# ── One client, from one set of settings ──────────────────────────


class TestOneClientForTheWholeAccount:

    def test_exactly_one_trading_client_is_built(self, broker):
        _client, built = broker(paper=False)

        assert len(built) == 1, "a second client is a second account waiting to happen"

    def test_the_mode_decides_the_endpoint_and_nothing_else_does(self, broker):
        live, _ = broker(paper=False)
        paper, _ = broker(paper=True)

        assert live.is_paper is False and paper.is_paper is True
        assert live.base_url == live.LIVE_BASE_URL
        assert paper.base_url == paper.PAPER_BASE_URL

    def test_the_recorded_base_url_is_not_passed_to_the_client(self, broker):
        """
        paper= picks the endpoint; base_url is kept for logs. If someone starts
        passing it as well, the two can disagree — which is exactly the kind of
        split this file exists to catch.
        """
        _client, built = broker(paper=False)

        assert "base_url" not in built[0].kwargs
        assert built[0].kwargs["paper"] is False

    def test_live_mode_uses_the_live_keys(self, broker):
        _client, built = broker(paper=False)

        assert built[0].kwargs["api_key"] == "LIVE-KEY"
        assert built[0].kwargs["secret_key"] == "LIVE-SECRET"

    def test_paper_mode_uses_the_paper_keys(self, broker):
        _client, built = broker(paper=True)

        assert built[0].kwargs["api_key"] == "PAPER-KEY"
        assert built[0].kwargs["secret_key"] == "PAPER-SECRET"

    @pytest.mark.parametrize("name", sorted(ACCOUNT_CALLS))
    def test_every_account_call_goes_through_that_one_client(self, broker, name):
        client, built = broker(paper=False)
        before = len(built)

        try:
            getattr(client, name)(*ACCOUNT_CALLS[name])
        except Exception:
            # The recorder answers with empty values, so a call may fail while
            # unpacking them. Where it reached is the point, not what came back.
            pass

        assert len(built) == before, f"{name} built a client of its own"
        assert built[0].calls, f"{name} did not reach the shared client"

    def test_the_class_builds_a_trading_client_in_exactly_one_place(self):
        """
        A source check, deliberately: the tests above can only see the methods
        they know about, and the next method added will not be in that list.
        """
        from src.ingestion.alpaca_client import AlpacaClient

        source = inspect.getsource(AlpacaClient)

        assert source.count("TradingClient(") == 1
        assert source.count("Secrets.alpaca_api_key(") == 1
        assert source.count("Secrets.alpaca_secret_key(") == 1

    def test_no_method_resolves_its_own_endpoint(self):
        """Only __init__ may choose between the paper and live URLs."""
        from src.ingestion.alpaca_client import AlpacaClient

        for name, member in vars(AlpacaClient).items():
            if not callable(member) or name == "__init__":
                continue
            try:
                body = inspect.getsource(member)
            except (OSError, TypeError):  # pragma: no cover — builtins
                continue
            assert "BASE_URL" not in body, f"{name} picks an endpoint of its own"

    def test_the_account_call_list_covers_the_client(self):
        """
        Keeps this file honest as the client grows: a new account-touching read
        has to be listed above, or it is never checked.
        """
        from src.ingestion.alpaca_client import AlpacaClient

        # Market-data reads go to the data client, not the trading client, and
        # are not account-specific; order placement is excluded on purpose, so
        # that nothing in this file can ever submit one.
        not_account_calls = {
            "get_recent_bars", "get_daily_bars_multi", "get_latest_price",
            "stream_bars",
            "submit_market_order", "wait_for_fill", "get_last_filled_sell",
            # The venue's trading calendar: it goes to the trading client but
            # returns no account state — the same answer for every account.
            "get_market_calendar",
        }
        public = {
            name for name, member in vars(AlpacaClient).items()
            if callable(member) and not name.startswith("_")
        }

        missing = public - set(ACCOUNT_CALLS) - not_account_calls
        assert not missing, f"new account calls are unchecked: {sorted(missing)}"


# ── Which keys the mode asks for ──────────────────────────────────


class TestTheModePicksTheKeyNames:
    """
    One rung lower: Secrets decides which environment variables are read from
    the mode. A live-mode process reading the paper keys would reach a real
    client against the wrong account, which is the failure this guards.
    """

    def _secrets(self, monkeypatch, live: bool, env: dict):
        import src.config as config_module
        import src.secrets as secrets_module

        monkeypatch.setattr(config_module, "get_config",
                            lambda *a, **k: _FakeConfig(paper=not live))
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        secrets_module.get_secret.cache_clear()
        return secrets_module.Secrets

    def test_live_mode_reads_the_live_variables(self, monkeypatch):
        secrets = self._secrets(monkeypatch, live=True, env={
            "ALPACA_API_KEY": "paper-value",
            "ALPACA_API_KEY_LIVE": "live-value",
            "ALPACA_SECRET_KEY": "paper-secret",
            "ALPACA_SECRET_KEY_LIVE": "live-secret",
        })

        assert secrets.alpaca_api_key() == "live-value"
        assert secrets.alpaca_secret_key() == "live-secret"

    def test_paper_mode_reads_the_paper_variables(self, monkeypatch):
        secrets = self._secrets(monkeypatch, live=False, env={
            "ALPACA_API_KEY": "paper-value",
            "ALPACA_API_KEY_LIVE": "live-value",
            "ALPACA_SECRET_KEY": "paper-secret",
            "ALPACA_SECRET_KEY_LIVE": "live-secret",
        })

        assert secrets.alpaca_api_key() == "paper-value"
        assert secrets.alpaca_secret_key() == "paper-secret"

    def teardown_method(self):
        # The cache is keyed by variable name, and the values above are
        # fabricated: leaving them cached would hand them to the next test.
        import src.secrets as secrets_module
        secrets_module.get_secret.cache_clear()
