"""Her own review of a conversation: the facts worth keeping, and a one-line summary.

It runs in the background when the conversation goes quiet or you close the app, never while she
is replying. The model is asked for new facts in a fixed line format, then each one is checked:
    grounded   its meaningful words must appear in what YOU said (small models "remember" things
               that were never said; this drops most of them)
    new        nearly the same fact already in the notebook is skipped
    REPLACE n  a fact that changes an old one rewrites it ("I moved to Austin")
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import date

from chat.brain import BrainError, ChatBrain, ChatMessage
from memory.dates import pin_dates
from memory.store import Memory, MemoryStore
from memory.words import content_words, similar

logger = logging.getLogger("companion.memory")

FACTS_PROMPT = """You keep {name}'s notebook about the user. Read the conversation and write down new facts
about the user worth remembering for weeks: their name, people and pets in their life, likes and
dislikes, plans with dates, work, studies, health, and things that matter to them.
Rules:
- Only what the user said about themselves. Nothing {name} said, guessed or suggested.
- One short sentence per fact, about the user, like "Their sister is called Ana." or "They have an exam on Friday, January 8."
- Today is {today}. Write dates as dates, not "tomorrow" or "next week".
- Skip small talk, questions, moods of the moment, and anything already in the notebook.
- If a fact changes one in the notebook, replace it using its number.
Reply with lines only, in this form:
NEW: <fact>
REPLACE 12: <fact>
If there is nothing new, reply NONE."""

SUMMARY_PROMPT = """Write one sentence for {name}'s diary about this conversation with the user. Start with
"You talked about". Call the user "they" ("their new job", "their exam"), never "you" or "your". Name the
main topics and anything the user shared about themselves. Only what the user said; leave out
{name}'s own questions and suggestions. At most 30 words. Reply with the sentence only."""

# A fact is kept only if at least this share of its meaningful words were said by the user.
GROUNDED_SHARE = 0.5
MAX_NOTEBOOK_IN_PROMPT = 40
MAX_FACTS_PER_REVIEW = 8
# Not worth a diary line: fewer user words than this.
MIN_SUMMARY_WORDS = 12

_LINE = re.compile(r"^\s*[-*]?\s*(?:(NEW)|REPLACE\s*#?(\d+))\s*:\s*(.+?)\s*$", re.IGNORECASE)
_TAGS = re.compile(r"\[[^\[\]\n]{1,24}\]\s*")
# Notes the app writes on your behalf (a welcome back), not your words.
_APP_NOTE = re.compile(r"^\(No message", re.IGNORECASE)
_YOUR = re.compile(r"\b(your|yours|yourself|you're|you've|you are|you were|you have)\b", re.IGNORECASE)
_THEIR = {
    "your": "their",
    "yours": "theirs",
    "yourself": "themselves",
    "you're": "they're",
    "you've": "they've",
    "you are": "they are",
    "you were": "they were",
    "you have": "they have",
}


@dataclass
class ReviewResult:
    added: list[Memory] = field(default_factory=list)
    replaced: list[Memory] = field(default_factory=list)
    dropped: list[str] = field(default_factory=list)  # not grounded in what you said, or repeats


def parse_facts(reply: str) -> list[tuple[int | None, str]]:
    """'NEW: x' -> (None, x); 'REPLACE 3: x' -> (3, x). Anything else is ignored."""
    found: list[tuple[int | None, str]] = []
    for line in reply.splitlines():
        match = _LINE.match(line)
        if not match:
            continue
        text = match.group(3).strip().strip('"').strip()
        if text and text.upper() != "NONE":
            found.append((None if match.group(1) else int(match.group(2)), text))
    return found


def grounded(fact: str, user_words: set[str]) -> bool:
    words = content_words(fact)
    if not words:
        return False
    return len(words & user_words) / len(words) >= GROUNDED_SHARE


def user_lines(messages: list[ChatMessage]) -> list[str]:
    return [m.content.strip() for m in messages if m.role == "user" and not _APP_NOTE.match(m.content.strip())]


def transcript(messages: list[ChatMessage], name: str) -> str:
    lines = []
    for m in messages:
        if m.role == "user" and _APP_NOTE.match(m.content.strip()):
            continue
        who = "User" if m.role == "user" else name
        lines.append(f"{who}: {_TAGS.sub('', m.content).strip()}")
    return "\n".join(lines)


async def _ask(brain: ChatBrain, system: str, user: str) -> str:
    request = [ChatMessage(role="system", content=system), ChatMessage(role="user", content=user)]
    return "".join([chunk async for chunk in brain.stream_reply(request)]).strip()


async def review_facts(
    brain: ChatBrain, store: MemoryStore, name: str, messages: list[ChatMessage], today: date
) -> ReviewResult:
    """Adds and updates facts from these messages. Raises BrainError if the model fails."""
    result = ReviewResult()
    said = user_lines(messages)
    if not said:
        return result
    notebook = store.all("fact")[:MAX_NOTEBOOK_IN_PROMPT]
    listed = "\n".join(f"#{m.id} {m.text}" for m in notebook) or "(empty)"
    reply = await _ask(
        brain,
        FACTS_PROMPT.format(name=name, today=today.strftime("%A, %B %-d, %Y")),
        f"Notebook:\n{listed}\n\nConversation:\n{transcript(messages, name)}",
    )
    user_words = content_words(" ".join(said))
    known = {m.id: m for m in notebook}
    for replaces, fact in parse_facts(reply)[:MAX_FACTS_PER_REVIEW]:
        if not grounded(fact, user_words):
            logger.info("Dropped a fact the user never said: %s", fact)
            result.dropped.append(fact)
            continue
        # Checked in your words first; then "on Thursday" becomes "on Thursday, December 31".
        fact = pin_dates(fact, today)
        if replaces is not None and replaces in known:
            updated = store.replace(replaces, fact)
            if updated:
                result.replaced.append(updated)
                known[replaces] = updated
            continue
        if any(similar(fact, m.text) for m in known.values()) or any(similar(fact, m.text) for m in result.added):
            result.dropped.append(fact)
            continue
        result.added.append(store.add("fact", fact, "noticed"))
    return result


async def summarize(
    brain: ChatBrain, name: str, messages: list[ChatMessage], today: date | None = None
) -> str | None:
    """One diary line for the conversation, or None if there wasn't much to it."""
    said = user_lines(messages)
    if sum(len(line.split()) for line in said) < MIN_SUMMARY_WORDS:
        return None
    line = _TAGS.sub("", await _ask(brain, SUMMARY_PROMPT.format(name=name), transcript(messages, name)))
    line = " ".join(line.split()).strip().strip('"')
    if not line:
        return None
    if not line.lower().startswith("you talked"):
        line = "You talked about " + line[0].lower() + line[1:]
    # "You" is her, reading her own diary; the model often says "your exam" for the user's.
    head, rest = line[:16], line[16:]
    rest = _YOUR.sub(lambda m: _THEIR[m.group(0).lower()], rest)
    line = head + rest
    if today is not None:
        line = pin_dates(line, today)
    return line if line.endswith(".") else line + "."


__all__ = ["BrainError", "ReviewResult", "parse_facts", "grounded", "review_facts", "summarize"]
