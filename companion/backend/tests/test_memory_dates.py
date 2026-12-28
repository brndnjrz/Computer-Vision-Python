"""Dates in memories: pinned to the calendar when saved, and marked once they have passed."""

from __future__ import annotations

from datetime import date, datetime

import pytest

from memory.dates import dates_in, passed, pin_dates
from memory.recall import recall
from memory.review import review_facts, summarize
from tests.test_memory import Clock, ScriptedBrain, conversation, store

SUNDAY = date(2026, 12, 27)


@pytest.mark.parametrize(
    "text, pinned",
    [
        ("They have a chemistry exam on Thursday.", "They have a chemistry exam on Thursday, December 31."),
        ("They have a job interview this Tuesday.", "They have a job interview Tuesday, December 29."),
        ("They have a job interview next Tuesday.", "They have a job interview Tuesday, January 5."),
        ("Their mom visited last Friday.", "Their mom visited Friday, December 25."),
        ("They went hiking on Saturday.", "They went hiking on Saturday, December 26."),
        ("They started a new job on Monday.", "They started a new job on Monday, December 21."),
        ("They have an exam tomorrow.", "They have an exam on Monday, December 28."),
        ("They have an exam tomorrow morning.", "They have an exam on the morning of Monday, December 28."),
        ("They have a dentist appointment the day after tomorrow.", "They have a dentist appointment on Tuesday, December 29."),
        ("They had a rough day today.", "They had a rough day on Sunday, December 27."),
        ("They are going out tonight.", "They are going out on the night of Sunday, December 27."),
        ("They are visiting their mom this weekend.", "They are visiting their mom the weekend of January 2."),
        ("They start a new job next week.", "They start a new job the week of December 28."),
        ("They are going to Japan next month.", "They are going to Japan in January 2027."),
    ],
)
def test_pin_dates(text: str, pinned: str) -> None:
    assert pin_dates(text, SUNDAY) == pinned


@pytest.mark.parametrize(
    "text",
    ["They play tennis every Thursday.", "They go to the gym on Mondays.", "Their exam is on Thursday, December 31.",
     "Their sister is called Ana."],
)
def test_habits_and_dated_facts_stay_as_they_are(text: str) -> None:
    assert pin_dates(text, SUNDAY) == text


def test_today_counts_as_this_weekday() -> None:
    assert pin_dates("They have yoga on Sunday.", SUNDAY) == "They have yoga on Sunday, December 27."


def test_dates_without_a_year_are_the_ones_nearest_when_it_was_learned() -> None:
    assert dates_in("Their exam is on Thursday, January 7.", SUNDAY) == [date(2027, 1, 7)]
    assert dates_in("They moved on December 20, 2025.", SUNDAY) == [date(2025, 12, 20)]


def test_passed() -> None:
    exam = "They have an exam on Thursday, December 31."
    assert not passed(exam, SUNDAY, date(2026, 12, 31))  # the day itself is not over
    assert passed(exam, SUNDAY, date(2027, 1, 1))
    assert not passed("Their sister is called Ana.", SUNDAY, date(2027, 6, 1))  # no date at all
    week = "They start a new job the week of January 4."
    assert not passed(week, SUNDAY, date(2027, 1, 10)) and passed(week, SUNDAY, date(2027, 1, 11))


def _clock_on(day: date) -> Clock:
    return Clock(datetime(day.year, day.month, day.day, 12).timestamp())


async def test_saved_facts_and_summaries_get_real_dates() -> None:
    notebook = store(_clock_on(SUNDAY))
    brain = ScriptedBrain(chunks=[], facts="NEW: They have a chemistry exam on Thursday.",
                          summary="You talked about their chemistry exam on Thursday and how nervous they are.")
    talk = conversation(("I have a chemistry exam on Thursday and honestly I'm pretty nervous about it", "You'll do great."))
    result = await review_facts(brain, notebook, "NOVA", talk, SUNDAY)
    assert [m.text for m in result.added] == ["They have a chemistry exam on Thursday, December 31."]
    assert await summarize(brain, "NOVA", talk, SUNDAY) == (
        "You talked about their chemistry exam on Thursday, December 31 and how nervous they are."
    )


def test_recall_says_when_a_date_has_passed() -> None:
    clock = _clock_on(SUNDAY)
    notebook = store(clock)
    notebook.add("fact", "They have a chemistry exam on Thursday, December 31.", "noticed")
    soon = recall(notebook, "exam", first=False).text or ""
    assert "(learned December 27)" in soon and "that date has passed" not in soon
    assert "Today is Sunday, December 27." in soon
    clock.t = _clock_on(date(2027, 1, 3)).t
    later = recall(notebook, "exam", first=False).text or ""
    assert "(learned December 27; that date has passed)" in later
    assert "Today is Sunday, January 3." in later
