"""
dashboard/permissions.py — Is this dashboard copy allowed to change anything?

The dashboard is deployed to Streamlit Cloud, where anyone with the link reaches
the same buttons the owner does: the kill switch, Go Live, the config saves and
the discovery approvals. So it is READ-ONLY unless the copy is explicitly opted
in with STOCKAI_DASHBOARD_ALLOW_ACTIONS=1, as an environment variable or as a
Streamlit secret.

Note the direction is the opposite of src.notifications, deliberately: there,
unset means "send", so the live server keeps alerting without an env change.
Here, unset means "look, don't touch", because an unconfigured copy is a public
copy. The owner's own machine or server sets the flag once, in .env or in the
app's secrets.

Usage:
    from dashboard.permissions import actions_allowed, render_readonly_banner

    if actions_allowed():
        if st.button("Approve"):
            ...
    else:
        render_readonly_banner("Approving a candidate")
"""
from __future__ import annotations

import os
from typing import Optional

ENV_VAR = "STOCKAI_DASHBOARD_ALLOW_ACTIONS"

_ON_VALUES = {"1", "on", "true", "yes"}


def _secret_value() -> str:
    """Read the flag from Streamlit secrets, or '' if there are none."""
    try:
        import streamlit as st
        value = st.secrets.get(ENV_VAR, "")  # type: ignore[union-attr]
    except Exception:
        # No secrets file, no Streamlit runtime, or secrets not readable.
        return ""
    return "" if value is None else str(value)


def actions_allowed() -> bool:
    """
    True when this copy of the dashboard may take actions that change something.

    Checked by every control that places orders, edits config or changes the
    trading universe. An unset or unrecognised value means read-only.

    Returns:
        True only when the opt-in flag is explicitly on.
    """
    value = os.environ.get(ENV_VAR, "").strip()
    if not value:
        value = _secret_value().strip()
    return value.lower() in _ON_VALUES


def readonly_note(action: str = "") -> str:
    """
    Short explanation of why a control is unavailable.

    Args:
        action: Optional name of the blocked action, e.g. "Approving a candidate".

    Returns:
        One line of text for a caption or banner.
    """
    prefix = f"{action} is disabled. " if action else ""
    return (
        f"{prefix}This dashboard is read-only. Set "
        f"{ENV_VAR}=1 (environment variable or Streamlit secret) on a trusted "
        "copy to enable actions."
    )


def render_readonly_banner(action: str = "", compact: bool = False) -> None:
    """
    Show the read-only notice. No-op when actions are allowed.

    Args:
        action: Optional name of the blocked action.
        compact: Render as a caption rather than an info box.
    """
    if actions_allowed():
        return
    try:
        import streamlit as st
    except Exception:  # pragma: no cover — Streamlit is always present in the app
        return
    if compact:
        st.caption(f"🔒 {readonly_note(action)}")
    else:
        st.info(f"🔒 {readonly_note(action)}")


def mode_label() -> Optional[str]:
    """Sidebar badge text, or None when actions are allowed."""
    return None if actions_allowed() else "🔒 Read-only — actions disabled"
