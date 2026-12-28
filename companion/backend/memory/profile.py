"""Who you are, in your own words: a short profile she always has in mind.

Kept in `backend/data/profile.md` (git ignores that folder, so it never leaves this Mac). Write it in
plain sentences about yourself; headings and `<!-- comments -->` are skipped. Keep it short, a few
hundred words: it goes with every message, and a long one slows a small model down. Edits apply on
the next message, no restart needed. `profile.example.md` next to this backend shows the idea.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

logger = logging.getLogger("companion.memory")

MAX_PROFILE_CHARS = 3500
_COMMENTS = re.compile(r"<!--.*?-->", re.DOTALL)

PROFILE_RULE = (
    "\n\nWho the user is (they wrote this so you would know them). Let it shape how you talk with them. "
    "Don't recite it, and bring up their work, projects or private details only when it is relevant. "
    "If something here may be out of date and it matters, ask.\n{profile}"
)


class Profile:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._stamp: tuple[float, int] | None = None
        self._text: str | None = None

    def text(self) -> str | None:
        """The profile as plain text, or None if there is no file. Re-read when the file changes."""
        try:
            stat = self.path.stat()
        except FileNotFoundError:
            self._stamp, self._text = None, None
            return None
        stamp = (stat.st_mtime, stat.st_size)
        if stamp != self._stamp:
            self._stamp = stamp
            self._text = _clean(self.path.read_text(encoding="utf-8"))
            if self._text:
                logger.info("Loaded your profile (%d characters)", len(self._text))
        return self._text


def _clean(raw: str) -> str | None:
    lines = [line.rstrip() for line in _COMMENTS.sub("", raw).splitlines()]
    kept = [line for line in lines if not line.lstrip().startswith("#")]
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()
    if len(text) > MAX_PROFILE_CHARS:
        logger.warning("Your profile is long; only the first %d characters are used", MAX_PROFILE_CHARS)
        text = text[:MAX_PROFILE_CHARS].rsplit(" ", 1)[0]
    return text or None
