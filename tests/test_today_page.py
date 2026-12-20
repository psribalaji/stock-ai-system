"""
tests/test_today_page.py — The Today home screen's shaping.

The page itself is three sections of Streamlit calls; everything worth being
sure about is in the helpers it calls, which know nothing about Streamlit:

  position_rows()   — distance to the stop and the take-profit, nearest first,
                      and the two flags the page warns on.
  approval_summary() — how many discovered names are waiting for a human.
  shadow_headline()  — one line on the shadow run, without scoring it.
  alert_rows()       — the newest activity-feed entries.
  market_open()      — the badge and the staleness rule.

Driven with stub frames and dicts. No Streamlit runtime, no live config, no
network, no S3, no notifications: nothing here constructs a client or a store.
"""
from __future__ import annotations

import ast
import sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

_ROOT = Path(__file__).parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

_DASHBOARD = _ROOT / "dashboard"

ET = ZoneInfo("America/New_York")


def _positions(*rows: dict) -> pd.DataFrame:
    """Positions frame shaped like AlpacaClient.get_positions()."""
    return pd.DataFrame([{
        "ticker": r.get("ticker", "AAA"),
        "qty": r.get("qty", 10.0),
        "avg_entry_price": r.get("avg_entry_price", 100.0),
        "current_price": r.get("current_price", 100.0),
        "market_value": r.get("market_value", 1000.0),
        "unrealized_pl": r.get("unrealized_pl", 0.0),
        "unrealized_plpc": r.get("unrealized_plpc", 0.0),
        "side": "long",
    } for r in rows])


# ── 1. Positions, stops and targets ───────────────────────────────


class TestPositionRows:

    def test_no_positions_gives_no_rows(self):
        from dashboard.views.today import position_rows

        assert position_rows(pd.DataFrame()) == []
        assert position_rows(None) == []

    def test_distance_to_stop_and_target(self):
        """Both gaps are a percentage of the CURRENT price, signed."""
        from dashboard.views.today import position_rows

        rows = position_rows(
            _positions({"ticker": "AAA", "current_price": 100.0,
                        "unrealized_plpc": 0.125}),
            trailing={"AAA": {"stop_price": 93.0, "high_water": 104.0}},
            take_profits={"AAA": 115.0},
        )

        assert len(rows) == 1
        row = rows[0]
        assert row["ticker"] == "AAA"
        assert row["stop"] == pytest.approx(93.0)
        assert row["to_stop_pct"] == pytest.approx(7.0)     # 100 → 93
        assert row["target"] == pytest.approx(115.0)
        assert row["to_target_pct"] == pytest.approx(15.0)  # 100 → 115
        assert row["pnl_pct"] == pytest.approx(12.5)        # Alpaca sends a ratio
        assert row["near_stop"] is False
        assert row["unprotected"] is False

    def test_missing_stop_reads_as_none_not_zero(self):
        """
        "No stop recorded" and "stop at zero" are different things, and the
        difference is the whole point of the column.
        """
        from dashboard.views.today import position_rows

        rows = position_rows(_positions({"ticker": "AAA"}), trailing={}, take_profits={})

        assert rows[0]["stop"] is None
        assert rows[0]["to_stop_pct"] is None
        assert rows[0]["target"] is None
        assert rows[0]["to_target_pct"] is None
        assert rows[0]["unprotected"] is True

    def test_unreadable_price_does_not_raise(self):
        from dashboard.views.today import position_rows

        rows = position_rows(
            _positions({"ticker": "AAA", "current_price": None,
                        "unrealized_plpc": None}),
            trailing={"AAA": {"stop_price": 93.0}},
        )

        assert rows[0]["price"] is None
        assert rows[0]["pnl_pct"] is None
        assert rows[0]["to_stop_pct"] is None

    def test_near_stop_is_flagged(self):
        from dashboard.views.today import position_rows, NEAR_STOP_PCT

        rows = position_rows(
            _positions({"ticker": "AAA", "current_price": 100.0}),
            trailing={"AAA": {"stop_price": 99.0}},
        )

        assert rows[0]["to_stop_pct"] == pytest.approx(1.0)
        assert rows[0]["to_stop_pct"] < NEAR_STOP_PCT
        assert rows[0]["near_stop"] is True

    def test_rows_are_sorted_nearest_stop_first(self):
        """What is about to be sold matters more than what is comfortable."""
        from dashboard.views.today import position_rows

        rows = position_rows(
            _positions(
                {"ticker": "FAR", "current_price": 100.0},
                {"ticker": "NEAR", "current_price": 100.0},
                {"ticker": "NOSTOP", "current_price": 100.0},
            ),
            trailing={
                "FAR": {"stop_price": 80.0},
                "NEAR": {"stop_price": 98.5},
            },
        )

        # Unprotected names have no distance, so they sort last rather than
        # pretending to be the safest or the most urgent.
        assert [r["ticker"] for r in rows] == ["NEAR", "FAR", "NOSTOP"]

    def test_rows_without_a_ticker_are_skipped(self):
        from dashboard.views.today import position_rows

        rows = position_rows(_positions({"ticker": ""}, {"ticker": "AAA"}))

        assert [r["ticker"] for r in rows] == ["AAA"]

    def test_a_trailing_entry_that_is_not_a_dict_is_ignored(self):
        """The JSON comes off S3; it is not this page's job to trust its shape."""
        from dashboard.views.today import position_rows

        rows = position_rows(
            _positions({"ticker": "AAA", "current_price": 100.0}),
            trailing={"AAA": "93.0"},
        )

        assert rows[0]["stop"] is None
        assert rows[0]["unprotected"] is True


# ── 2. The approval queue ─────────────────────────────────────────


class TestApprovalSummary:

    def test_empty_watchlist(self):
        from dashboard.views.today import approval_summary

        assert approval_summary(pd.DataFrame()) == {"count": 0, "top": []}
        assert approval_summary(None) == {"count": 0, "top": []}

    def test_counts_every_candidate_and_ranks_the_strongest(self):
        from dashboard.views.today import approval_summary, CANDIDATE_LIMIT

        df = pd.DataFrame([
            {"ticker": f"T{i}", "discovery_score": float(i)}
            for i in range(CANDIDATE_LIMIT + 3)
        ])

        summary = approval_summary(df)

        assert summary["count"] == CANDIDATE_LIMIT + 3
        assert len(summary["top"]) == CANDIDATE_LIMIT
        assert summary["top"][0][0] == f"T{CANDIDATE_LIMIT + 2}"
        scores = [s for _, s in summary["top"]]
        assert scores == sorted(scores, reverse=True)

    def test_missing_score_sorts_last_and_reads_as_none(self):
        from dashboard.views.today import approval_summary

        df = pd.DataFrame([
            {"ticker": "NOSCORE", "discovery_score": None},
            {"ticker": "SCORED", "discovery_score": 7.5},
        ])

        summary = approval_summary(df)

        assert summary["count"] == 2
        assert summary["top"][0] == ("SCORED", 7.5)
        assert summary["top"][1] == ("NOSCORE", None)

    def test_frame_without_a_score_column_still_counts(self):
        from dashboard.views.today import approval_summary

        summary = approval_summary(pd.DataFrame([{"ticker": "AAA"}]))

        assert summary["count"] == 1
        assert summary["top"] == [("AAA", None)]


# ── 3. The shadow run headline ────────────────────────────────────


class TestShadowHeadline:

    def test_nothing_recorded_gives_no_headline(self):
        from dashboard.views.today import shadow_headline

        assert shadow_headline(pd.DataFrame()) is None
        assert shadow_headline(None) is None

    def test_counts_picks_sources_and_held_back(self):
        from dashboard.views.today import shadow_headline

        df = pd.DataFrame([
            {"ticker": "AAA", "primary_source": "earnings",
             "pick_date": "2026-12-18", "held_back": True},
            {"ticker": "BBB", "primary_source": "strength",
             "pick_date": "2026-12-19", "held_back": True},
            {"ticker": "CCC", "primary_source": "strength",
             "pick_date": "2026-12-19", "held_back": False},
        ])

        line = shadow_headline(df)

        assert "3 picks recorded" in line
        assert "earnings" in line and "strength" in line
        assert "2 held back" in line
        assert "2026-12-19" in line

    def test_single_pick_reads_in_the_singular(self):
        from dashboard.views.today import shadow_headline

        line = shadow_headline(pd.DataFrame([{"ticker": "AAA"}]))

        assert line.startswith("1 pick recorded")

    def test_headline_never_scores_the_picks(self):
        """
        Scoring a pick fetches price history. The home page must not make a
        network call to render a caption, so the helper counts and nothing else.
        """
        src = (_DASHBOARD / "views" / "today.py").read_text()
        tree = ast.parse(src)
        func = next(n for n in ast.walk(tree)
                    if isinstance(n, ast.FunctionDef) and n.name == "shadow_headline")
        called = {
            n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, "id", "")
            for n in ast.walk(func) if isinstance(n, ast.Call)
        }
        assert "build" not in called and "status" not in called
        assert "ShadowReport" not in src


# ── 4. Recent alerts ──────────────────────────────────────────────


class TestAlertRows:

    def test_empty_feed(self):
        from dashboard.views.today import alert_rows

        assert alert_rows(pd.DataFrame()) == []
        assert alert_rows(None) == []

    def test_feed_order_is_preserved_and_capped(self):
        """get_feed() already returns newest first; the page shows the head."""
        from dashboard.views.today import alert_rows

        feed = pd.DataFrame([{
            "timestamp": datetime(2026, 12, 19, 12, i, tzinfo=timezone.utc),
            "level": "info",
            "icon": "📌",
            "message": f"row {i}",
            "ticker": "",
        } for i in range(10)])

        rows = alert_rows(feed, limit=3)

        assert [r["message"] for r in rows] == ["row 0", "row 1", "row 2"]
        assert rows[0]["when"].startswith("Dec 19")

    def test_unparseable_timestamp_leaves_the_when_blank(self):
        from dashboard.views.today import alert_rows

        rows = alert_rows(pd.DataFrame([
            {"timestamp": "not a date", "level": "warning",
             "icon": "⚠️", "message": "hi", "ticker": ""},
        ]))

        assert rows[0]["when"] == ""
        assert rows[0]["message"] == "hi"
        assert rows[0]["level"] == "warning"

    def test_missing_columns_fall_back(self):
        from dashboard.views.today import alert_rows

        rows = alert_rows(pd.DataFrame([{"message": "bare"}]))

        assert rows[0] == {"when": "", "icon": "📌", "message": "bare", "level": "info"}


# ── 5. Market hours and the bot-data label ────────────────────────


class TestMarketOpen:

    @pytest.mark.parametrize("moment,expected", [
        (datetime(2026, 12, 18, 10, 0, tzinfo=ET), True),    # Friday mid-session
        (datetime(2026, 12, 18, 9, 29, tzinfo=ET), False),   # a minute early
        (datetime(2026, 12, 18, 16, 1, tzinfo=ET), False),   # a minute late
        (datetime(2026, 12, 19, 12, 0, tzinfo=ET), False),   # Saturday
        (datetime(2026, 12, 20, 12, 0, tzinfo=ET), False),   # Sunday
    ])
    def test_session_bounds(self, moment, expected):
        from dashboard.data_access import market_open

        assert market_open(moment) is expected

    def test_a_utc_timestamp_is_converted_not_read_as_et(self):
        from dashboard.data_access import market_open

        # 15:00 UTC on a Friday is 10:00 in New York.
        assert market_open(datetime(2026, 12, 18, 15, 0, tzinfo=timezone.utc)) is True
        # 23:00 UTC is 18:00 — after the close.
        assert market_open(datetime(2026, 12, 18, 23, 0, tzinfo=timezone.utc)) is False


class TestBotDataLabel:

    @pytest.mark.parametrize("text,expected", [
        ("Bot data: 4 min old", "4 min old"),
        ("⚠️ Bot data: 3 h old", "3 h old"),
        ("Bot data: unknown", "unknown"),
        ("", "unknown"),
    ])
    def test_prefixes_are_stripped_for_the_metric(self, text, expected):
        from dashboard.views.today import bot_data_label

        assert bot_data_label({"text": text}) == expected


# ── 6. The page is wired in, and takes no actions ─────────────────


class TestPageIsWiredIn:

    def test_today_is_the_home_page_and_comes_first(self):
        from dashboard.page_map import HOME, PAGES

        assert HOME == "Today"
        assert list(PAGES)[0] == "Today"

    def test_the_overview_is_the_section_today_opens_on(self):
        from dashboard.page_map import target_for

        assert target_for("Today") == "dashboard.views.today:render_today_page"
        assert target_for("Today", "Overview") == target_for("Today")

    def test_the_ci_page_load_check_covers_today(self):
        """
        The smoke test discovers pages from the _nav() calls, so a new page is
        covered automatically — this pins that it really is.
        """
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "_today_smoke_probe", Path(__file__).parent / "test_dashboard_smoke.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        assert "Today" in module._sidebar_pages()

    def test_the_page_takes_no_actions(self):
        """
        Today only reads. If a control ever lands here that places an order,
        edits config or changes the universe, it goes behind
        dashboard.permissions.actions_allowed() like every other one.
        """
        src = (_DASHBOARD / "views" / "today.py").read_text()

        for forbidden in ("submit_order", "place_order", "approve(", "ignore(",
                          "save_config", "OrderExecutor"):
            assert forbidden not in src

    def test_every_loader_swallows_its_failures(self):
        """A missing file or an unreachable API renders an empty state."""
        src = (_DASHBOARD / "views" / "today.py").read_text()
        tree = ast.parse(src)

        loaders = [n for n in ast.walk(tree)
                   if isinstance(n, ast.FunctionDef) and n.name.startswith("_load")]
        assert len(loaders) >= 4
        for loader in loaders:
            assert any(isinstance(n, ast.Try) for n in ast.walk(loader)), loader.name
