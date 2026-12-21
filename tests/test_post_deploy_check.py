"""
tests/test_post_deploy_check.py — The check that runs after a deploy.

It is the one piece of this work that runs on the server and can reach the
owner's phone, so what it must never do matters as much as what it does:

  * never place, cancel or close anything — it is a read, after a release
  * never estimate a blank figure — the blank is the thing being reported
  * never speak from a test run or a development machine
  * never alert when the account is fine — an alert after every deploy is an
    alert nobody reads

No network, no live config, no S3, and conftest fails the test outright if
anything here reaches a sender.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

_ROOT = Path(__file__).parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if str(_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_ROOT / "scripts"))

import post_deploy_check as check  # noqa: E402


def _account(equity=1000.0, cash=400.0):
    return {"equity": equity, "portfolio_value": equity, "cash": cash,
            "last_equity": equity, "buying_power": cash}


def _positions(value=600.0):
    return pd.DataFrame([{
        "ticker": "AAA", "qty": 10.0, "avg_entry_price": 50.0,
        "current_price": 60.0, "market_value": value, "unrealized_pl": 100.0,
        "unrealized_plpc": 0.2, "side": "long",
    }])


def _funding(status="ok", reason=None):
    if status != "ok":
        frame = pd.DataFrame()
    else:
        frame = pd.DataFrame([{
            "date": "2026-06-15", "activity_type": "CSD",
            "net_amount": 800.0, "description": "",
        }])
    frame.attrs["status"] = status
    frame.attrs["reason"] = reason
    return frame


class _Broker:
    """A broker that answers the three reads and refuses everything else."""

    def __init__(self, account=None, positions=None, funding=None):
        self._account = _account() if account is None else account
        self._positions = _positions() if positions is None else positions
        self._funding = _funding() if funding is None else funding
        self.called: list[str] = []

    def get_account(self):
        self.called.append("get_account")
        return self._account

    def get_positions(self):
        self.called.append("get_positions")
        return self._positions

    def get_funding_history(self):
        self.called.append("get_funding_history")
        return self._funding

    def __getattr__(self, name):
        # Anything else — submit_market_order, close_all_positions, cancel_all
        # — is a mistake, and must fail loudly rather than quietly succeed.
        raise AssertionError(f"the post-deploy check must not call {name}()")


# ── It only reads ─────────────────────────────────────────────────


class TestItOnlyReads:

    def test_it_makes_the_three_reads_and_nothing_else(self):
        broker = _Broker()

        check.collect(broker)

        assert sorted(broker.called) == sorted(check.ALLOWED_BROKER_CALLS)

    def test_the_script_mentions_no_order_or_position_changing_call(self):
        """
        A source check as well as a behavioural one: a new call added down some
        branch the tests do not reach would otherwise go unnoticed.
        """
        source = Path(check.__file__).read_text()
        forbidden = (
            "submit_market_order", "cancel_all_orders", "close_all_positions",
            "submit_order", "_trading_client",
        )

        for name in forbidden:
            # The docstring names two of them to say it does not call them.
            body = source.split('"""', 2)[-1]
            assert name not in body, f"the check reaches for {name}"


# ── It alerts only when something is wrong ────────────────────────


class TestWhatCountsAsWrong:

    def test_a_healthy_account_has_no_problems(self):
        summary = check.collect(_Broker())

        assert check.problems(summary) == []

    def test_refused_deposit_records_are_reported_with_the_reason(self):
        broker = _Broker(funding=_funding("error", "403 forbidden"))

        found = check.problems(check.collect(broker))

        assert any("refused" in line and "403 forbidden" in line
                   for line in found)

    def test_an_account_with_no_deposit_records_is_worded_as_itself(self):
        broker = _Broker(funding=_funding("empty"))

        found = check.problems(check.collect(broker))

        assert any("no deposit records" in line for line in found)
        assert not any("refused" in line for line in found)

    def test_cash_plus_holdings_not_adding_up_is_reported(self):
        broker = _Broker(account=_account(equity=1000.0, cash=400.0),
                         positions=_positions(value=900.0))

        found = check.problems(check.collect(broker))

        assert found, "a gap between the account value and its parts is wrong"

    def test_an_unreadable_account_is_reported(self):
        broker = _Broker(account={})

        found = check.problems(check.collect(broker))

        assert any("could not be read" in line for line in found)

    def test_nothing_is_estimated_to_fill_a_blank(self):
        """The blank is what is being reported; filling it in hides the fault."""
        broker = _Broker(funding=_funding("error", "boom"))

        summary = check.collect(broker)

        assert summary["invested"] is None
        assert summary["pnl"] is None

    def test_the_report_names_the_release_and_no_amounts(self):
        text = check.report(["The account value could not be read at all."],
                            commit="abc1234")

        assert "abc1234" in text
        assert "$" not in text, "alerts carry no amounts"


# ── It cannot speak from here ─────────────────────────────────────


class TestItCannotAlertFromATestRun:

    def test_notifications_are_suppressed_in_this_process(self):
        from src.notifications import suppression_reason

        assert suppression_reason() == "test run"

    def test_a_run_that_is_not_a_deploy_may_not_alert(self, monkeypatch):
        """
        The gate is positive: sending needs the deploy to say so, rather than a
        development machine needing to remember to say no. A hand-run of this
        script on a laptop reports to the console.
        """
        monkeypatch.delenv(check.DEPLOY_ENV_VAR, raising=False)

        assert "not a deploy" in (check.may_alert() or "")

    def test_even_a_deploy_cannot_alert_from_a_test_run(self, monkeypatch):
        monkeypatch.setenv(check.DEPLOY_ENV_VAR, "1")

        assert check.may_alert() == "test run"

    def test_only_the_deploy_script_sets_the_marker(self):
        """
        Mentioning the marker is fine; SETTING it is what grants permission to
        alert, and only the deploy may do that. Anything else setting it would
        make the gate meaningless.
        """
        setters = []
        for folder in ("scripts", "src", "dashboard"):
            for path in (_ROOT / folder).rglob("*"):
                if path.suffix not in (".py", ".sh") or not path.is_file():
                    continue
                if f"{check.DEPLOY_ENV_VAR}=" in path.read_text():
                    setters.append(path.relative_to(_ROOT).as_posix())

        assert setters == ["scripts/auto_deploy.sh"]

    def test_main_reports_a_problem_without_sending_anything(self, monkeypatch):
        """
        The whole path, with a broken account: it must find the problem, return
        1, and send nothing. conftest fails the test if a sender is reached.
        """
        import src.ingestion.alpaca_client as alpaca_module

        monkeypatch.setattr(alpaca_module, "AlpacaClient",
                            lambda *a, **k: _Broker(funding=_funding("empty")))
        sent: list = []
        import src.notifications as notifications
        monkeypatch.setattr(notifications, "notify",
                            lambda *a, **k: sent.append(a))

        assert check.main("abc1234") == 1
        assert sent == [], "suppressed under pytest, so nothing goes out"

    def test_a_healthy_account_returns_zero_and_stays_quiet(self, monkeypatch):
        import src.ingestion.alpaca_client as alpaca_module

        monkeypatch.setattr(alpaca_module, "AlpacaClient",
                            lambda *a, **k: _Broker())

        assert check.main() == 0

    def test_a_broker_that_will_not_answer_is_its_own_outcome(self, monkeypatch):
        """
        Not the same as the account being broken: the check could not be made,
        and the deploy script records that without calling the release bad.
        """
        import src.ingestion.alpaca_client as alpaca_module

        def _explode(*_a, **_k):
            raise RuntimeError("no route to host")

        monkeypatch.setattr(alpaca_module, "AlpacaClient", _explode)

        assert check.main() == 2


# ── It is wired into the deploy, after the restart ────────────────


class TestItIsWiredIntoTheDeploy:

    def _script(self) -> str:
        return (_ROOT / "scripts" / "auto_deploy.sh").read_text()

    def test_the_deploy_script_runs_it(self):
        assert "post_deploy_check.py" in self._script()

    def test_the_deploy_script_is_what_permits_the_alert(self):
        assert f"{check.DEPLOY_ENV_VAR}=1" in self._script()

    def test_it_runs_after_the_restart_not_before(self):
        script = self._script()

        assert script.index("systemctl restart") < script.index(
            "post_deploy_check.py"
        ), "checking before the restart checks the old release"

    def test_a_failed_check_does_not_fail_the_deploy(self):
        """
        The release is already out by then, and a broker that will not answer is
        not a reason to call the deploy broken.
        """
        script = self._script()
        tail = script[script.index("post_deploy_check.py"):]

        assert "exit 1" not in tail
