"""
tests/test_page_map.py — The dashboard's menu, after merging 19 pages into 6.

The risk in a merge like this is a view that quietly stops being reachable: it
still exists, still works, and nobody can get to it. These tests pin that every
view that used to be a menu entry is still a section of exactly one page, that
every target resolves to a function that exists, and that an old menu name still
lands where its view went.

Pure structure: the map imports nothing but the standard library, and the
targets are checked by reading source, not by importing Streamlit views. No live
config, no network, no S3, no notifications.
"""
from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

_APP = _ROOT / "dashboard" / "app.py"

# Every page the sidebar used to list, as it spelled them.
_OLD_MENU = [
    "Today", "Signals Today", "Portfolio", "Activity Feed", "Monitor",
    "Discovery", "Risk", "Strategy Performance", "Sentiment",
    "Watchlist Alerts", "P&L Tracker", "Report Card", "Backtest",
    "Stops & TPs", "Audit Log", "ML Ensemble", "Config Editor",
    "Live Trading", "How It Works",
]


def _defines(path: Path, name: str) -> bool:
    """Whether a module's source defines a function of this name."""
    tree = ast.parse(path.read_text())
    return any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name
        for node in ast.walk(tree)
    )


# ── 1. Six pages, and nothing lost ────────────────────────────────


class TestShape:

    def test_the_menu_is_six_pages(self):
        from dashboard.page_map import PAGES

        assert len(PAGES) == 6, list(PAGES)

    def test_every_page_has_an_icon(self):
        from dashboard.page_map import PAGES, PAGE_ICONS

        assert set(PAGE_ICONS) == set(PAGES)

    def test_today_is_first_and_is_the_home_page(self):
        from dashboard.page_map import HOME, PAGES

        assert list(PAGES)[0] == HOME == "Today"

    def test_section_labels_are_unique_within_a_page(self):
        from dashboard.page_map import PAGES

        for page, entries in PAGES.items():
            labels = [label for label, _ in entries]
            assert len(labels) == len(set(labels)), page

    def test_every_view_appears_exactly_once(self):
        """A view in two places is a view that drifts out of step with itself."""
        from dashboard.page_map import PAGES

        targets = [target for entries in PAGES.values() for _, target in entries]
        assert len(targets) == len(set(targets)), targets


# ── 2. Nothing became unreachable ─────────────────────────────────


class TestNothingWasLost:

    @pytest.mark.parametrize("old", _OLD_MENU)
    def test_every_old_menu_entry_is_still_reachable(self, old):
        """
        Either it is still a page in its own right, or an old name that resolves
        to the page and section now holding it.
        """
        from dashboard.page_map import PAGES, resolve_legacy, sections

        if old in PAGES:
            return
        moved = resolve_legacy(old)
        assert moved is not None, f"{old} is reachable from nowhere"
        page, section = moved
        assert page in PAGES, (old, page)
        assert section in sections(page), (old, section)

    def test_the_old_menu_is_fully_accounted_for(self):
        from dashboard.page_map import LEGACY_PAGES, PAGES, all_sections

        covered = set(PAGES) | set(LEGACY_PAGES)
        assert set(_OLD_MENU) <= covered, set(_OLD_MENU) - covered
        # 19 views went into the merge and all 19 are still reachable — that is
        # what the subset check above pins. Sections added since are expected,
        # so this is a floor, not an equality: a section REMOVED still fails it.
        assert len(all_sections()) >= len(_OLD_MENU)

    def test_no_legacy_name_shadows_a_current_page(self):
        """A name cannot be both a page and a redirect; the page would win."""
        from dashboard.page_map import LEGACY_PAGES, PAGES

        assert not set(LEGACY_PAGES) & set(PAGES)

    def test_every_legacy_target_exists(self):
        from dashboard.page_map import LEGACY_PAGES, sections

        for old, (page, section) in LEGACY_PAGES.items():
            assert section in sections(page), (old, page, section)


# ── 3. Every target resolves ──────────────────────────────────────


class TestTargetsResolve:

    def test_each_target_names_a_function_that_exists(self):
        """
        Checked by reading source: importing every view would pull in Streamlit
        pages, and a typo in a target should fail as a test, not as a blank
        screen on someone's dashboard.
        """
        from dashboard.page_map import PAGES

        for page, entries in PAGES.items():
            for label, target in entries:
                module_path, _, func = target.rpartition(":")
                if not module_path:
                    assert _defines(_APP, func), f"{page} › {label} → app.{func}"
                    continue
                spec = importlib.util.find_spec(module_path)
                assert spec and spec.origin, f"{page} › {label} → {module_path}"
                assert _defines(Path(spec.origin), func), f"{page} › {label} → {target}"

    def test_target_for_handles_unknown_pages_and_sections(self):
        from dashboard.page_map import target_for

        assert target_for("Nowhere") is None
        assert target_for("Today", "Nowhere") is None

    def test_sections_of_an_unknown_page_is_empty(self):
        from dashboard.page_map import sections

        assert sections("Nowhere") == []

    def test_section_keys_are_per_page(self):
        from dashboard.page_map import section_key

        assert section_key("Today") != section_key("Positions")


# ── 4. The app reads the map, rather than listing pages twice ─────


class TestAppUsesTheMap:

    def test_the_dispatch_chain_is_gone(self):
        """
        The old main() was a 19-branch if/elif. A page listed in two places is a
        page that gets added to one of them.
        """
        src = _APP.read_text()

        assert 'page == "Signals Today"' not in src
        assert 'page == "Audit Log"' not in src
        assert "target_for" in src and "_render_section" in src

    def test_only_the_chosen_section_is_rendered(self):
        """
        Not st.tabs: tabs build every tab's contents on each run, so opening
        Performance would fetch the audit history, the drift report, the report
        card and the strategy table at once.
        """
        src = _APP.read_text()

        assert "st.tabs(" not in src
        assert "segmented_control" in src

    def test_the_sidebar_is_built_from_the_map(self):
        src = _APP.read_text()

        assert "for _page in PAGES:" in src
