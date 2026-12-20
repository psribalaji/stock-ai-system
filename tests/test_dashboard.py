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


# ── 4. Fresh data from S3 ─────────────────────────────────────────
#
# The dashboard runs on Streamlit Cloud and the bot writes on the server. These
# pin the sidebar's "when did the bot last write" indicator and the reader-mode
# switch. No S3 client is built: last_bot_write is driven through a stub.


class TestReaderMode:

    def test_enable_fresh_reads_sets_the_process_flag(self):
        from dashboard.data_access import enable_fresh_reads
        from src.ingestion.storage import _REFRESH_ENV_VAR, _env_refresh_reads

        with patch.dict("os.environ", {k: v for k, v in __import__("os").environ.items()
                                       if k != _REFRESH_ENV_VAR}, clear=True):
            enable_fresh_reads()
            assert _env_refresh_reads() is True

    def test_refresh_button_drops_the_recorded_checks(self):
        """Otherwise Refresh would wait out the 60-second window."""
        from dashboard.data_access import drop_cached_checks
        import src.ingestion.storage as storage

        storage._REMOTE_CHECKS["market-data/signals/x.parquet"] = {
            "checked_at": 1.0, "etag": "abc"}
        drop_cached_checks()
        assert storage._REMOTE_CHECKS == {}

    def test_the_app_turns_reader_mode_on(self):
        src = _source("app.py")
        assert "enable_fresh_reads()" in src
        assert "drop_cached_checks()" in src

    def test_stop_state_is_read_from_s3_not_local_disk(self):
        """Both pages that show stops go through the S3-backed helper."""
        for relative in ("app.py", "views/stops_tp.py"):
            src = _source(relative)
            assert "load_stop_state" in src or "_stop_state" in src, relative
        assert "OrderExecutor(dry_run=True)" not in _source("views/stops_tp.py")


def _utc(hours_ago: float):
    from datetime import datetime, timedelta, timezone
    return datetime.now(timezone.utc) - timedelta(hours=hours_ago)


class TestFreshnessIndicator:

    def test_recent_write_during_market_hours_is_ok(self):
        from dashboard.data_access import freshness

        state = freshness(_utc(0.25), market_open=True)
        assert state["level"] == "ok"
        assert "15 min" in state["text"]

    def test_old_write_during_market_hours_warns(self):
        """Four missed signal runs — the bot is not writing."""
        from dashboard.data_access import freshness

        state = freshness(_utc(3), market_open=True)
        assert state["level"] == "stale"
        assert "⚠️" in state["text"]
        assert "service is running" in state["help"]

    def test_old_write_outside_market_hours_is_normal(self):
        """Overnight and at weekends the bot is meant to be quiet."""
        from dashboard.data_access import freshness

        assert freshness(_utc(14), market_open=False)["level"] == "ok"

    def test_unknown_when_s3_cannot_be_reached(self):
        from dashboard.data_access import freshness

        state = freshness(None, market_open=True)
        assert state["level"] == "unknown"
        assert "unknown" in state["text"].lower()

    def test_naive_timestamp_is_treated_as_utc(self):
        from datetime import datetime, timedelta, timezone
        from dashboard.data_access import freshness

        naive = (datetime.now(timezone.utc) - timedelta(minutes=5)).replace(tzinfo=None)
        assert freshness(naive, market_open=True)["level"] == "ok"

    @pytest.mark.parametrize("hours, expected", [
        (0.01, "s"), (0.5, "min"), (5, "h"), (72, "d"),
    ])
    def test_age_is_short_enough_for_a_sidebar(self, hours, expected):
        from dashboard.data_access import freshness

        text = freshness(_utc(hours), market_open=False)["text"]
        assert text.endswith("old") and expected in text

    def test_the_sidebar_shows_it(self):
        src = _source("app.py")
        assert "freshness(" in src and "last_bot_write" in src


# ── 5. Surviving a half-updated process ───────────────────────────
#
# A hosted release took the dashboard down with an ImportError raised at app
# import: dashboard code imported a private name from src.ingestion.storage
# while Streamlit Cloud still held an older copy of that module in memory. The
# page was correct on main; the import was the only thing that failed. These
# pin the guard, with no network, no S3 and no live config.


class TestStorageImportGuard:

    def test_startup_does_not_import_anything_from_src(self):
        """enable_fresh_reads() runs at app import — a string cannot fail."""
        from dashboard.data_access import enable_fresh_reads, REFRESH_ENV_VAR
        import os

        with patch.dict(sys.modules, {"src.ingestion.storage": None}):
            with patch.dict("os.environ", {k: v for k, v in os.environ.items()
                                           if k != REFRESH_ENV_VAR}, clear=True):
                enable_fresh_reads()                      # must not raise
                assert os.environ[REFRESH_ENV_VAR] == "1"

    def test_the_two_modules_agree_on_the_variable(self):
        """The literal in the dashboard must match the one storage reads."""
        from dashboard.data_access import REFRESH_ENV_VAR
        from src.ingestion.storage import REFRESH_ENV_VAR as storage_name

        assert REFRESH_ENV_VAR == storage_name

    def test_the_old_private_name_still_resolves(self):
        """Kept as an alias so anything importing it does not break."""
        from src.ingestion.storage import _REFRESH_ENV_VAR, REFRESH_ENV_VAR

        assert _REFRESH_ENV_VAR == REFRESH_ENV_VAR

    def test_no_mismatch_in_a_healthy_process(self):
        from dashboard.data_access import storage_module_mismatch

        assert storage_module_mismatch() is None

    def test_an_unimportable_storage_module_is_reported_not_raised(self):
        from dashboard.data_access import storage_module_mismatch

        with patch.dict(sys.modules, {"src.ingestion.storage": None}):
            message = storage_module_mismatch()
        assert message and "Reboot" in message

    def test_an_older_storage_module_is_reported(self):
        """Exactly the hosted failure: the loaded module predates the setting."""
        from dashboard.data_access import storage_module_mismatch

        stale = SimpleNamespace()                 # no REFRESH_ENV_VAR at all
        with patch.dict(sys.modules, {"src.ingestion.storage": stale}):
            message = storage_module_mismatch()
        assert message and "older" in message

    def test_a_renamed_variable_is_reported(self):
        from dashboard.data_access import storage_module_mismatch

        renamed = SimpleNamespace(REFRESH_ENV_VAR="SOMETHING_ELSE")
        with patch.dict(sys.modules, {"src.ingestion.storage": renamed}):
            message = storage_module_mismatch()
        assert message and "disagree" in message

    def test_refresh_button_cannot_break_the_page(self):
        from dashboard.data_access import drop_cached_checks

        with patch.dict(sys.modules, {"src.ingestion.storage": None}):
            drop_cached_checks()                  # must not raise

    def test_the_app_guards_its_startup_step(self):
        src = _source("app.py")
        assert "_STARTUP_WARNING" in src
        assert "storage_module_mismatch()" in src
