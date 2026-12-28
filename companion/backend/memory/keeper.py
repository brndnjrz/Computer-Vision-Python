"""When she goes through a conversation for her long-term memory, and what she does with it.

After a quiet spell (MEMORY_REVIEW_AFTER_S) and when you close the app, she reads what is new since
her last review, saves new facts (memory/review.py), and writes or rewrites this conversation's
one-line summary. All of it runs in the background; a new message from you cancels a review in
progress, and it is simply tried again at the next quiet spell.
"""

from __future__ import annotations

import logging
from datetime import date

from chat.brain import BrainError, ChatBrain
from chat.session import ChatSession
from memory.review import review_facts, summarize
from memory.store import MemoryStore

logger = logging.getLogger("companion.memory")


class MemoryKeeper:
    def __init__(self, store: MemoryStore, brain: ChatBrain, name: str) -> None:
        self.store = store
        self.brain = brain
        self.name = name

    async def review(self, session: ChatSession) -> bool:
        """Go through what is new in this conversation. True if anything was reviewed."""
        end = len(session.log)
        if end <= session.reviewed:
            return False
        new = session.log[session.reviewed : end]
        today = date.fromtimestamp(self.store.now())
        try:
            result = await review_facts(self.brain, self.store, self.name, new, today)
            session.reviewed = max(session.reviewed, end)
            if result.added or result.replaced:
                logger.info("Review: %d new, %d updated, %d dropped", len(result.added), len(result.replaced), len(result.dropped))
            line = await summarize(self.brain, self.name, session.log[:end], today)
        except BrainError as exc:
            logger.warning("Couldn't review the conversation for her memory: %s", exc)
            return False
        if line:
            existing = self.store.get(session.summary_id) if session.summary_id else None
            if existing is not None:
                self.store.replace(existing.id, line)
            else:
                session.summary_id = self.store.add("conversation", line, "noticed").id
        return True
