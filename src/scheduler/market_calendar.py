"""
When the market is actually open, from the venue's own calendar.

The scheduler used to answer this from a weekday test and a fixed 9:30–16:00
window, which is wrong on two kinds of day and was wrong on both in the same
week:

- Friday 2026-12-25 was Christmas Day. A weekday with the market shut: the bot
  ran thirteen full scoring cycles and recorded seventy declined picks against
  prices from the previous session.
- Thursday 2026-12-24 closed at 13:00 ET. The bot ran six more cycles after the
  close, to 20:32 UTC, treating them as market hours.

Nothing was approved on either day, so no order went out after a close. That
was luck, not design.

There is no holiday table here and none is guessed. The answer comes from
Alpaca's own calendar — the same venue that would execute the order — and when
it cannot be read the answer is "not known", which the scheduler treats as a
reason to stand down rather than to assume. A guessed trading day is a
fallback, and the fallback rule applies to it as much as to a price: a holiday
assumed to be a session places real orders.

The calendar for a day never changes once published, so one fetch covers a
window of days and answers every question for the rest of the process's day.
A read that fails after a successful one is answered from that cache, so a
mid-session blip at Alpaca does not stop trading; only a cold start with no
successful fetch leaves the question open.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from typing import Callable, Optional

from loguru import logger
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")

# How much of the calendar one fetch covers. The past side feeds the staleness
# audit, which counts trading days back to the last stored bar; the future side
# means a session that starts before the day's first fetch still has an answer.
_LOOKBACK_DAYS = 45
_LOOKAHEAD_DAYS = 10

# A regular session. Used only to label an early close in the log — never to
# decide one.
_REGULAR_CLOSE = time(16, 0)


class CalendarUnavailable(RuntimeError):
    """
    The calendar could not be read, so whether the market is open is unknown.

    Raised rather than returned as False, because "shut" and "not known" lead
    to different log lines and only one of them is a fact.
    """


@dataclass(frozen=True)
class TradingSession:
    """
    One session the venue says it will hold.

    Attributes:
        day: The calendar day, in Eastern terms.
        opens_at: Session open, Eastern.
        closes_at: Session close, Eastern. 13:00 on an early close.
    """

    day: date
    opens_at: time
    closes_at: time

    @property
    def is_early_close(self) -> bool:
        """Whether this session ends before a regular 16:00 close."""
        return self.closes_at < _REGULAR_CLOSE

    def contains(self, moment: datetime) -> bool:
        """
        Whether an Eastern timestamp falls inside this session.

        Args:
            moment: A timezone-aware datetime; converted to Eastern.

        Returns:
            True between open and close, inclusive of both.
        """
        here = moment.astimezone(ET)
        if here.date() != self.day:
            return False
        return self.opens_at <= here.time() <= self.closes_at


def _default_fetch(start: date, end: date) -> list:
    """
    Ask Alpaca for the sessions between two days.

    Args:
        start: First day to ask about.
        end: Last day to ask about.

    Returns:
        The venue's calendar entries, each with date, open and close.
    """
    from src.ingestion.alpaca_client import AlpacaClient

    return AlpacaClient().get_market_calendar(start, end)


class MarketCalendar:
    """
    The venue's trading calendar, fetched once per day and cached.

    Every question is answered from one fetch. A day the venue does not list is
    not a trading day; a day no fetch has covered is unknown, and asking about
    it raises CalendarUnavailable rather than guessing either way.
    """

    def __init__(self, fetch: Optional[Callable[[date, date], list]] = None) -> None:
        """
        Args:
            fetch: Called with (start, end) to read the calendar; defaults to
                Alpaca. Injected by tests so the suite never opens a socket.
        """
        self._fetch = fetch or _default_fetch
        self._sessions: dict[date, TradingSession] = {}
        self._covered_from: Optional[date] = None
        self._covered_to: Optional[date] = None
        self._last_error: Optional[str] = None

    # ── reading ───────────────────────────────────────────────────────────

    def session_on(self, day: date) -> Optional[TradingSession]:
        """
        The session the venue will hold on a day, if any.

        Args:
            day: The day to ask about.

        Returns:
            Its TradingSession, or None when the venue holds no session that
            day (a weekend or a holiday).

        Raises:
            CalendarUnavailable: The calendar could not be read, so neither
                answer is known.
        """
        self._ensure_covers(day)
        if not self._covers(day):
            raise CalendarUnavailable(
                f"no calendar covering {day}"
                + (f" — last read failed: {self._last_error}" if self._last_error else "")
            )
        return self._sessions.get(day)

    def is_open(self, moment: Optional[datetime] = None) -> bool:
        """
        Whether the market is open at a given moment.

        Args:
            moment: A timezone-aware datetime; now by default.

        Returns:
            True only inside a session the venue lists.

        Raises:
            CalendarUnavailable: The calendar could not be read.
        """
        now = (moment or datetime.now(ET)).astimezone(ET)
        session = self.session_on(now.date())
        return session is not None and session.contains(now)

    def trading_days_between(self, start: date, end: date) -> int:
        """
        How many sessions the venue held after `start`, up to and including `end`.

        This is what "how old is this price" means: a Thursday close read on the
        Monday after a holiday Friday is one session old, not four days old.

        Args:
            start: The day already accounted for — not counted itself.
            end: The last day to count.

        Returns:
            The number of sessions in (start, end]. 0 when end is not after
            start.

        Raises:
            CalendarUnavailable: The window is not covered by the calendar.
        """
        if end <= start:
            return 0
        self._ensure_covers(start)
        self._ensure_covers(end)
        if not (self._covers(start) and self._covers(end)):
            raise CalendarUnavailable(
                f"no calendar covering {start}..{end}"
                + (f" — last read failed: {self._last_error}" if self._last_error else "")
            )
        return sum(1 for day in self._sessions if start < day <= end)

    # ── fetching ──────────────────────────────────────────────────────────

    def _covers(self, day: date) -> bool:
        """Whether a successful fetch has already answered for this day."""
        return (
            self._covered_from is not None
            and self._covered_to is not None
            and self._covered_from <= day <= self._covered_to
        )

    def _ensure_covers(self, day: date) -> None:
        """
        Fetch the calendar if this day is not already covered. Never raises.

        A failure leaves the cache as it was, so a day an earlier fetch covered
        is still answered. The reason is kept for the message the caller shows.
        """
        if self._covers(day):
            return

        start = min(day, date.today()) - timedelta(days=_LOOKBACK_DAYS)
        end = max(day, date.today()) + timedelta(days=_LOOKAHEAD_DAYS)
        try:
            entries = self._fetch(start, end)
        except Exception as exc:
            self._last_error = f"{type(exc).__name__}: {exc}"
            logger.warning(f"[MarketCalendar] Could not read the calendar: {self._last_error}")
            return

        sessions: dict[date, TradingSession] = {}
        for entry in entries or []:
            try:
                sessions[_as_date(entry.date)] = TradingSession(
                    day=_as_date(entry.date),
                    opens_at=_as_time(entry.open),
                    closes_at=_as_time(entry.close),
                )
            except Exception as exc:
                logger.warning(f"[MarketCalendar] Skipping an unreadable calendar entry: {exc}")

        if not sessions:
            # An empty window is not an answer: a month of calendar always holds
            # sessions, so nothing back means the read did not work.
            self._last_error = f"calendar for {start}..{end} came back with no sessions"
            logger.warning(f"[MarketCalendar] {self._last_error}")
            return

        self._sessions = sessions
        self._covered_from, self._covered_to = start, end
        self._last_error = None
        early = sorted(s.day for s in sessions.values() if s.is_early_close)
        logger.info(
            f"[MarketCalendar] Read {len(sessions)} sessions for {start}..{end}"
            + (f"; early closes: {', '.join(str(d) for d in early)}" if early else "")
        )


def _as_date(value) -> date:
    """The calendar entry's day as a date, whatever shape it arrived in."""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return datetime.fromisoformat(str(value)[:10]).date()


def _as_time(value) -> time:
    """The calendar entry's open or close as a time of day."""
    if isinstance(value, time):
        return value
    if isinstance(value, datetime):
        return value.time()
    text = str(value)
    hh, mm = text.split(":")[:2]
    return time(int(hh), int(mm[:2]))
