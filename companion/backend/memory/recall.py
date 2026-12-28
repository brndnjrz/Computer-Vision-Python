"""What she has in mind when she answers: a handful of memories that fit the moment.

Not the whole notebook. The default model is small and fast, and a long list slows it down and
muddles it. Each fact gets a score:
    + a lot for sharing meaningful words with your message ("how's my sister?" finds Ana)
    + for being something you asked her to keep, or your name
    + a little for being recent
and the best few go with the reply. On the first message of a conversation (and in a welcome back)
she also gets the summary of the last conversation, so she can pick up where you left off.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime

from memory.dates import passed
from memory.store import Memory, MemoryStore
from memory.words import content_words

MAX_RECALLED = 6
MATCH_WEIGHT = 3.0
PINNED_WEIGHT = 1.5
NAME_WEIGHT = 5.0
_NAME = re.compile(r"^(their name\b|they('re| are) called\b|they go by\b)", re.IGNORECASE)

MEMORY_RULE = (
    "\n\nWhat you remember about the user from earlier conversations (in brackets: when you learned it, "
    "and whether its date has passed):\n"
    "{facts}\nUse it the way a friend would: naturally, one thing at a time, only when it fits. Never "
    "list it, and don't pretend to remember anything that isn't here."
)
LAST_TIME = (
    "\n\nThe last time you talked ({when}): {summary} If it fits, you may bring up one thing from it, "
    "like asking how something went."
)
# Today, so she can tell what is coming up and what is over.
TODAY = "\n\nToday is {today}."
SAVED_NOTE = "\n\n[Memory note: you just saved this to your long-term memory, as they asked: {fact}]"
NOT_SAVED_NOTE = "\n\n[Memory note: they asked you to remember something, but your memory is switched off.]"


@dataclass(frozen=True)
class Recall:
    text: str | None  # added to her instructions for this reply
    used: list[int]  # ids of the facts in it


def day_name(when: datetime, today: date) -> str:
    days = (today - when.date()).days
    if days <= 0:
        return "earlier today"
    if days == 1:
        return "yesterday"
    if days < 7:
        return f"{days} days ago, {when.strftime('%A')}"
    return when.strftime("%B %-d")


def _score(memory: Memory, words: set[str], now: datetime) -> float:
    score = MATCH_WEIGHT * len(content_words(memory.text) & words)
    if memory.pinned:
        score += PINNED_WEIGHT
    if _NAME.match(memory.text):
        score += NAME_WEIGHT
    age_days = max(0.0, (now - memory.updated_at).total_seconds() / 86400)
    return score + 1 / (1 + age_days)


def recall(store: MemoryStore, message: str, first: bool, limit: int = MAX_RECALLED) -> Recall:
    """The memories for one reply. `first`: the start of a conversation, so the last one is included."""
    now = datetime.fromtimestamp(store.now()).astimezone()
    words = content_words(message)
    facts = sorted(store.all("fact"), key=lambda m: -_score(m, words, now))[:limit]
    parts: list[str] = []
    if facts:
        lines = "\n".join(f"- {m.text} ({_when(m, now.date())})" for m in facts)
        parts.append(MEMORY_RULE.format(facts=lines))
    if first:
        last = store.latest_conversation()
        if last is not None:
            parts.append(LAST_TIME.format(when=day_name(last.updated_at, now.date()), summary=last.text))
    if parts:
        parts.append(TODAY.format(today=now.strftime("%A, %B ") + str(now.day)))
    return Recall(text="".join(parts) or None, used=[m.id for m in facts])


def _when(memory: Memory, today: date) -> str:
    """'learned December 27' or 'learned December 27; that date has passed'."""
    learned = memory.created_at.date()
    note = f"learned {memory.created_at.strftime('%B ')}{memory.created_at.day}"
    return note + "; that date has passed" if passed(memory.text, learned, today) else note
