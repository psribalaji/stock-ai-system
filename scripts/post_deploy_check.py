"""
scripts/post_deploy_check.py — Does the money still add up after a deploy?

Run by scripts/auto_deploy.sh straight after the service restarts. It asks the
broker the same questions the dashboard's home page asks, checks the answers
make sense together, and sends ONE alert if they do not. When everything is
fine it says nothing: an alert that arrives after every deploy is an alert
nobody reads.

What counts as wrong:
  * a figure the page would show as blank — the account itself, or the deposit
    records "paid in" and the overall result come from
  * cash plus holdings not adding up to the account value, which means a figure
    on the page is describing something other than this account

What it never does:
  * place, cancel or close anything. It calls four read methods and nothing
    else, and tests/test_post_deploy_check.py fails if that changes.
  * estimate a missing figure. A blank is the thing being reported; filling it
    in would hide exactly what this is for.
  * speak from a test run, or from anywhere but the deploy that invoked it.
    Alerting needs STOCKAI_POST_DEPLOY to be set, which only auto_deploy.sh
    does; a hand-run of this script logs instead of sending. That is a positive
    gate on purpose. STOCKAI_NOTIFY=0 is the project's switch for a development
    machine, but it is a setting someone has to remember, and this machine
    turned out not to have it — so the one thing here that can reach a phone
    does not depend on remembering.

Exit status is 0 when the account is healthy and 1 when something is wrong, so
the deploy log carries the answer whether or not an alert went anywhere.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

from loguru import logger

_ROOT = Path(__file__).parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# The only broker calls this script is allowed to make. Read-only, every one of
# them, and the test asserts the script touches nothing else.
ALLOWED_BROKER_CALLS = ("get_account", "get_positions", "get_funding_history")

# Set by scripts/auto_deploy.sh around the call, and by nothing else. Without it
# the check still runs and still reports — it just does not send.
DEPLOY_ENV_VAR = "STOCKAI_POST_DEPLOY"
_ON_VALUES = {"1", "yes", "true", "on"}


def may_alert() -> Optional[str]:
    """
    Why this run must not send, or None when it may.

    Returns:
        A short reason for the log, or None.
    """
    import os

    from src.notifications import suppression_reason

    if os.environ.get(DEPLOY_ENV_VAR, "").strip().lower() not in _ON_VALUES:
        return f"{DEPLOY_ENV_VAR} is not set, so this is not a deploy"
    return suppression_reason()


def collect(client) -> dict:
    """
    Ask the broker the page's questions. Reads only.

    Args:
        client: An AlpacaClient, or anything with the same three reads.

    Returns:
        The money summary, as dashboard.money.summarise() builds it.
    """
    from dashboard.money import summarise

    return summarise(
        client.get_account(),
        client.get_positions(),
        funding=client.get_funding_history(),
        market_open=False,  # the figures checked here do not depend on it
    )


def problems(summary: dict) -> list[str]:
    """
    What is wrong with the account, in words. Empty when nothing is.

    Args:
        summary: A dashboard.money.summarise() result.

    Returns:
        One line per problem, naming the figure and, where the broker gave a
        reason, that reason. No amounts: this text can end up in a channel.
    """
    found: list[str] = []

    if summary.get("value") is None:
        found.append("The account value could not be read at all.")

    if summary.get("invested") is None:
        status = summary.get("funding_status")
        if status == "error":
            reason = summary.get("funding_reason") or "no reason given"
            found.append(
                f"The deposit records were refused ({reason}), so “paid in” "
                "and the overall result are blank on the dashboard."
            )
        else:
            found.append(
                "The broker reports no deposit records, so “paid in” and the "
                "overall result are blank on the dashboard."
            )

    # summarise() already compares cash + holdings against the account value and
    # puts any gap in checks; repeating that arithmetic here would just be a
    # second place for it to be wrong.
    found.extend(summary.get("checks") or [])
    return found


def report(found: list[str], commit: str = "") -> str:
    """The alert text: what is wrong, and which release it followed."""
    where = f" after deploying {commit}" if commit else ""
    lines = [f"Money figures do not add up{where}:"]
    lines.extend(f"• {line}" for line in found)
    lines.append("The dashboard will be showing this too.")
    return "\n".join(lines)


def main(commit: str = "") -> int:
    """
    Check the account and alert only if something is wrong.

    Args:
        commit: The deployed commit, for the message. The caller passes it.

    Returns:
        0 when the account is healthy, 1 when it is not, 2 when the check could
        not be made — which is not the same as the account being broken, and is
        reported as its own thing.
    """
    from src.ingestion.alpaca_client import AlpacaClient

    try:
        summary = collect(AlpacaClient())
    except Exception as exc:
        logger.error(f"[post-deploy] Could not check the money figures: {exc}")
        return 2

    found = problems(summary)
    if not found:
        logger.info("[post-deploy] Money figures add up; saying nothing.")
        return 0

    message = report(found, commit)
    logger.warning(f"[post-deploy] {message}")

    reason = may_alert()
    if reason:
        logger.info(f"[post-deploy] Alert not sent ({reason}).")
    else:
        from src.notifications import notify
        notify(message, level="warning")
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else ""))
