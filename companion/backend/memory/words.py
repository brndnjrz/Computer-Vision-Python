"""Plain word matching for memories: no extra model, good enough for one person's notebook."""

from __future__ import annotations

import re

_WORDS = re.compile(r"[a-z0-9']+")
STOPWORDS = frozenset(
    """a an the and or but if so of to in on at by for from with about as into than then that this
    these those there here is are was were be been being am do does did have has had having will would
    can could should may might must not no yes it its it's i i'm me my mine you your yours we our us
    they they're their theirs them themselves he she his her him user user's users nova named called
    name names really very just also too some any all much many more most own one get got like likes
    liked thing things something someone lot lots going go goes went want wants wanted now currently still recently lately""".split()
)
PREFIX = 4  # "named" and "name", "studies" and "studying" match on their first letters


def content_words(text: str) -> set[str]:
    """Words that carry meaning, cut to their first few letters."""
    return {w[:PREFIX] for w in _WORDS.findall(text.lower().replace("\u2019", "'")) if len(w) >= 3 and w not in STOPWORDS}


def overlap(a: set[str], b: set[str]) -> int:
    return len(a & b)


def similar(a: str, b: str, threshold: float = 0.7) -> bool:
    """Nearly the same fact in other words (share of meaningful words in common)."""
    wa, wb = content_words(a), content_words(b)
    if not wa or not wb:
        return a.strip().lower() == b.strip().lower()
    return len(wa & wb) / len(wa | wb) >= threshold
