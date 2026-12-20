"""
tests/test_dashboard.py — Dashboard lock-down and the numbers it displays.

Two things are pinned here:

1. The dashboard is read-only unless a copy is explicitly opted in. It is
   deployed to Streamlit Cloud, where anyone with the link reaches the same
   kill switch, Go Live button, config saves and discovery approvals.
2. Pages that show risk limits read cfg.effective_risk, which is live_risk in
   live mode. Showing the paper numbers while the bot trades on the live ones
   is how a dashboard tells you a stop sits somewhere it does not.

No Streamlit runtime, no live config, no network: the permission helper is
driven through the environment and the display helpers through stub configs.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

_ROOT = Path(__file__).parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

_DASHBOARD = _ROOT / "dashboard"


def _no_env():
    """Environment with the opt-in flag removed."""
    import os
    return {k: v for k, v in os.environ.items()
            if k != "STOCKAI_DASHBOARD_ALLOW_ACTIONS"}


def _source(relative: str) -> str:
    return (_DASHBOARD / relative).read_text()


# ── 1. Read-only by default ───────────────────────────────────────


class TestActionsAllowed:

    def test_unset_flag_is_read_only(self):
        """The default everywhere, including an unconfigured Cloud copy."""
        from dashboard.permissions import actions_allowed

        with patch.dict("os.environ", _no_env(), clear=True):
            with patch("dashboard.permissions._secret_value", return_value=""):
                assert actions_allowed() is False

    @pytest.mark.parametrize("value", ["1", "on", "true", "yes", "TRUE", "On"])
    def test_opt_in_values_enable_actions(self, value):
        from dashboard.permissions import actions_allowed

        with patch.dict("os.environ", {"STOCKAI_DASHBOARD_ALLOW_ACTIONS": value}):
            assert actions_allowed() is True

    @pytest.mark.parametrize("value", ["0", "off", "false", "no", "maybe", " "])
    def test_anything_else_stays_read_only(self, value):
        from dashboard.permissions import actions_allowed

        with patch.dict("os.environ", {"STOCKAI_DASHBOARD_ALLOW_ACTIONS": value}):
            with patch("dashboard.permissions._secret_value", return_value=""):
                assert actions_allowed() is False

    def test_streamlit_secret_can_opt_in(self):
        """Streamlit Cloud has no env vars — the secret is the way in there."""
        from dashboard.permissions import actions_allowed

        with patch.dict("os.environ", _no_env(), clear=True):
            with patch("dashboard.permissions._secret_value", return_value="1"):
                assert actions_allowed() is True

    def test_missing_secrets_file_is_not_an_error(self):
        """st.secrets raises when there is no secrets file — that means read-only."""
        from dashboard.permissions import _secret_value

        with patch.dict(sys.modules, {"streamlit": None}):
            assert _secret_value() == ""

    def test_note_names_the_flag(self):
        from dashboard.permissions import readonly_note

        note = readonly_note("Approving a candidate")
        assert "STOCKAI_DASHBOARD_ALLOW_ACTIONS" in note
        assert "Approving a candidate" in note

    def test_badge_only_shows_when_read_only(self):
        from dashboard.permissions import mode_label

        with patch("dashboard.permissions.actions_allowed", return_value=False):
            assert "read-only" in (mode_label() or "").lower()
        with patch("dashboard.permissions.actions_allowed", return_value=True):
            assert mode_label() is None


class TestActionSitesAreGuarded:
    """Every control that changes something must consult actions_allowed()."""

    @pytest.mark.parametrize("relative, action", [
        ("app.py", "Go Live"),
        ("app.py", "Activate Kill Switch"),
        ("views/config_editor.py", "Save to config.yaml"),
        ("views/config_editor.py", "Save Strategy Toggles"),
        ("views/discovery.py", "Approve"),
        ("views/discovery.py", "Ignore"),
        ("views/discovery.py", "Remove"),
        ("views/discovery.py", "Run Scan Now"),
    ])
    def test_control_is_present_and_the_file_checks_permission(self, relative, action):
        src = _source(relative)
        assert action in src, f"{action} vanished from {relative}"
        assert "actions_allowed" in src, f"{relative} does not check actions_allowed()"

    def test_backtest_is_not_gated(self):
        """Backtest reads data and places no orders — it stays available."""
        src = _source("views/backtest.py")
        assert "Run Backtest" in src
        assert "actions_allowed" not in src

    def test_every_guarded_file_imports_the_helper(self):
        for relative in ("app.py", "views/config_editor.py", "views/discovery.py"):
            src = _source(relative)
            assert "from dashboard.permissions import" in src, relative


# ── 2. Live settings when the bot is live ─────────────────────────


def _stub_config(live: bool):
    """A config stand-in with clearly different paper and live risk sections."""
    paper = SimpleNamespace(
        stop_loss_pct=0.07, trailing_stop_atr_mult=2.0, reward_risk_ratio=2.0,
        min_confidence=0.60,
    )
    live_risk = SimpleNamespace(
        stop_loss_pct=0.06, trailing_stop_atr_mult=3.0, reward_risk_ratio=2.0,
        min_confidence=0.62,
    )
    return SimpleNamespace(
        risk=paper,
        live_risk=live_risk,
        effective_risk=live_risk if live else paper,
        is_live=live,
        trading=SimpleNamespace(mode="live" if live else "paper"),
        schedule=SimpleNamespace(position_check_interval_min=5),
    )


class TestStopsPageUsesEffectiveRisk:

    def test_paper_mode_shows_the_paper_section(self):
        from dashboard.views.stops_tp import risk_settings

        s = risk_settings(_stub_config(live=False))
        assert s["section"] == "risk"
        assert s["stop_loss_pct"] == 0.07
        assert s["trailing_stop_atr_mult"] == 2.0

    def test_live_mode_shows_the_live_section(self):
        """The bug: the stops page showed paper numbers while live was trading."""
        from dashboard.views.stops_tp import risk_settings

        s = risk_settings(_stub_config(live=True))
        assert s["section"] == "live_risk"
        assert s["stop_loss_pct"] == 0.06
        assert s["trailing_stop_atr_mult"] == 3.0

    def test_the_page_reads_no_paper_section_directly(self):
        src = _source("views/stops_tp.py")
        assert "cfg.risk." not in src
        assert "effective_risk" in src


class TestSignalsPageUsesEffectiveRisk:
    """page_signals' "why approved" text quotes the gate the signal cleared."""

    def test_min_confidence_comes_from_effective_risk(self):
        src = _source("app.py")
        assert "effective_risk.min_confidence" in src
        assert "get_config().risk.min_confidence" not in src

    def test_config_editor_edits_the_section_in_force(self):
        src = _source("views/config_editor.py")
        assert "cfg.effective_risk" in src
        assert "cfg.risk." not in src
        # The section being edited is named on the page, not left to guesswork.
        assert "_section" in src and "live_risk" in src


# ── 3. Market badge ───────────────────────────────────────────────


class TestMarketBadge:

    def test_datetime_is_imported_at_module_level(self):
        """
        _is_market_open() calls datetime.now(). The module imported only date and
        timedelta, so every call raised NameError, the bare except swallowed it,
        and the badge always read "Market Closed".
        """
        tree = ast.parse(_source("app.py"))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                imported.update(a.asname or a.name for a in node.names)
            elif isinstance(node, ast.Import):
                imported.update((a.asname or a.name).split(".")[0] for a in node.names)
        assert "datetime" in imported

    def test_badge_helper_still_uses_datetime_now(self):
        src = _source("app.py")
        assert "datetime.now(et)" in src
