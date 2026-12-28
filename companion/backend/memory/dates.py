"""Pinning dates down, so a memory still makes sense weeks later.

"They have an exam on Thursday" is clear the day you say it and useless a month on. So, when a
memory is saved, words like "Thursday", "tomorrow" or "next week" are turned into calendar dates
("on Thursday, December 31"). This is plain date arithmetic, not the model: small models get it
wrong. When a memory is read back, `passed()` says whether its dates are behind us, so she asks
how the exam went instead of wishing you luck for it.

Weekdays: "Thursday" and "this Thursday" are the coming one (today counts), "next Thursday" the one
a week after that, "last Thursday" the one before. A sentence about the past ("they went hiking on
Saturday") means the Saturday just gone. "Every Thursday" and "on Thursdays" are habits, left alone.
"""

from __future__ import annotations

import re
from datetime import date, timedelta

WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
MONTHS = (
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
)

_WEEKDAY = re.compile(
    r"\b(?P<every>every\s+)?(?:(?P<which>this|next|last|coming)\s+)?(?P<day>"
    + "|".join(WEEKDAYS)
    + r")(?P<plural>s)?\b(?P<dated>,?\s+(?:the\s+)?(?:"
    + "|".join(MONTHS)
    + r"|\d{1,2}(?:st|nd|rd|th)?\b))?",
    re.IGNORECASE,
)
_RELATIVE = re.compile(
    r"\b(?P<on>on\s+)?(?P<word>the day after tomorrow|tomorrow|today|tonight|yesterday|"
    r"this weekend|next weekend|next week|next month)\b(?:\s+(?P<part>morning|afternoon|evening|night))?",
    re.IGNORECASE,
)
# Words that make a sentence about what will happen, or what already did.
_FUTURE = re.compile(r"\b(will|'ll|going to|plan|plans|planning|scheduled|upcoming|have|has|is|are|need|needs)\b", re.IGNORECASE)
_PAST = re.compile(
    r"\b(was|were|went|had|did|got|saw|made|took|came|met|left|began|gave|ate|bought|\w+ed)\b",
    re.IGNORECASE,
)
_PAST_EXCEPTIONS = frozenset({"named", "called", "need", "interested", "excited", "scheduled", "married", "related", "based"})
_CALENDAR = re.compile(
    r"\b(?:(?P<span>week|weekend) of\s+)?(?:(?:" + "|".join(WEEKDAYS) + r"),?\s+)?(?P<month>"
    + "|".join(MONTHS)
    + r")\s+(?P<day>\d{1,2})(?:st|nd|rd|th)?\b(?:,?\s+(?P<year>\d{4}))?",
    re.IGNORECASE,
)


def _long(day: date) -> str:
    return day.strftime("%A, %B ") + str(day.day)


def _short(day: date) -> str:
    return day.strftime("%B ") + str(day.day)


def _about_the_past(text: str) -> bool:
    if _FUTURE.search(text):
        return False
    return any(m.group(0).lower() not in _PAST_EXCEPTIONS for m in _PAST.finditer(text))


def _weekday(today: date, name: str, which: str | None, past: bool) -> date:
    target = WEEKDAYS.index(name.lower())
    ahead = (target - today.weekday()) % 7
    which = (which or "").lower()
    if which == "last" or (past and which not in ("next", "this", "coming")):
        back = (today.weekday() - target) % 7 or 7
        return today - timedelta(days=back)
    if which == "next":
        return today + timedelta(days=ahead + 7)
    return today + timedelta(days=ahead)


def pin_dates(text: str, today: date) -> str:
    """'They have an exam on Thursday.' -> 'They have an exam on Thursday, December 31.'"""
    past = _about_the_past(text)

    def weekday(match: re.Match[str]) -> str:
        if match.group("every") or match.group("plural") or match.group("dated"):
            return match.group(0)  # a habit, or already dated
        day = _weekday(today, match.group("day"), match.group("which"), past)
        return _long(day)

    def relative(match: re.Match[str]) -> str:
        word = match.group("word").lower()
        on = "on "
        if word == "today":
            text_ = _long(today)
        elif word == "tonight":
            on, text_ = "on the night of ", _long(today)
        elif word == "tomorrow":
            text_ = _long(today + timedelta(days=1))
        elif word == "the day after tomorrow":
            text_ = _long(today + timedelta(days=2))
        elif word == "yesterday":
            text_ = _long(today - timedelta(days=1))
        elif word in ("this weekend", "next weekend"):
            saturday = today + timedelta(days=(5 - today.weekday()) % 7)
            if word == "next weekend":
                saturday += timedelta(days=7)
            on, text_ = "the weekend of ", _short(saturday)
        elif word == "next week":
            monday = today + timedelta(days=7 - today.weekday())
            on, text_ = "the week of ", _short(monday)
        else:  # next month
            first = (today.replace(day=1) + timedelta(days=32)).replace(day=1)
            on, text_ = "in ", first.strftime("%B %Y")
        part = match.group("part")
        if part and on == "on ":
            on = f"on the {part.lower()} of "
        elif part:
            text_ += f" {part}"
        if match.group("on") and on == "on ":
            return match.group("on") + text_
        return on + text_

    return _RELATIVE.sub(relative, _WEEKDAY.sub(weekday, text))


def dates_in(text: str, learned: date) -> list[date]:
    """The last day each calendar date in the text covers. Without a year, the one nearest `learned`."""
    found: list[date] = []
    for match in _CALENDAR.finditer(text):
        month = MONTHS.index(match.group("month").lower()) + 1
        day = int(match.group("day"))
        years = [int(match.group("year"))] if match.group("year") else [learned.year - 1, learned.year, learned.year + 1]
        candidates = []
        for year in years:
            try:
                candidates.append(date(year, month, day))
            except ValueError:
                continue
        if not candidates:
            continue
        when = min(candidates, key=lambda d: abs((d - learned).days))
        span = (match.group("span") or "").lower()
        found.append(when + timedelta(days=6 if span == "week" else 1 if span == "weekend" else 0))
    return found


def passed(text: str, learned: date, today: date) -> bool:
    """True if the text names dates and all of them are behind us."""
    days = dates_in(text, learned)
    return bool(days) and max(days) < today
