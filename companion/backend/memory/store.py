"""Her notebook: what she remembers about you, kept in one SQLite file on this Mac.

Two kinds of entries:
    fact          one short sentence about you ("Their sister is called Ana.")
    conversation  a one-line summary of a past conversation ("You talked about her new job.")

Facts come from you ("remember that...", source "asked", pinned) or from her own review of a
conversation (source "noticed"). Everything can be listed and deleted through /api/memories.
Camera images are never stored here, only words.

SQLite ships with Python, so there is nothing to install. Calls are quick (a few rows, one local
file), so they run directly; a lock keeps the background review and the API from overlapping.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

logger = logging.getLogger("companion.memory")

MemoryKind = Literal["fact", "conversation"]
MemorySource = Literal["asked", "noticed"]

MAX_TEXT_CHARS = 300
_SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,
    text TEXT NOT NULL,
    source TEXT NOT NULL,
    pinned INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    last_used_at REAL
);
CREATE INDEX IF NOT EXISTS memories_kind ON memories (kind, updated_at);
"""


class Memory(BaseModel):
    id: int
    kind: MemoryKind
    text: str
    source: MemorySource
    pinned: bool
    created_at: datetime
    updated_at: datetime
    last_used_at: datetime | None = None


class MemoriesResponse(BaseModel):
    """GET /api/memories: everything she remembers, newest first."""

    enabled: bool
    memories: list[Memory]
    # Your profile (backend/data/profile.md) as she reads it, if there is one.
    profile: str | None = None


class ForgetResponse(BaseModel):
    """DELETE /api/memories[/{id}]: how many memories were forgotten."""

    deleted: int


class MemoryStore:
    def __init__(self, path: Path, clock: Callable[[], float] = time.time) -> None:
        self.path = path
        self._clock = clock
        self._lock = threading.Lock()
        if str(path) != ":memory:":
            path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        with self._lock, self._db:
            self._db.executescript(_SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def now(self) -> float:
        return self._clock()

    def add(self, kind: MemoryKind, text: str, source: MemorySource, pinned: bool = False) -> Memory:
        text = " ".join(text.split())[:MAX_TEXT_CHARS]
        now = self._clock()
        with self._lock, self._db:
            cursor = self._db.execute(
                "INSERT INTO memories (kind, text, source, pinned, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
                (kind, text, source, int(pinned), now, now),
            )
            row_id = cursor.lastrowid
        logger.info("Remembered (%s, %s): %s", kind, source, text)
        memory = self.get(int(row_id or 0))
        assert memory is not None
        return memory

    def replace(self, memory_id: int, text: str) -> Memory | None:
        """A fact changed ("I moved to Austin"): the old wording goes, the entry stays."""
        text = " ".join(text.split())[:MAX_TEXT_CHARS]
        with self._lock, self._db:
            cursor = self._db.execute(
                "UPDATE memories SET text = ?, updated_at = ? WHERE id = ?", (text, self._clock(), memory_id)
            )
        if cursor.rowcount:
            logger.info("Memory %d updated: %s", memory_id, text)
        return self.get(memory_id)

    def touch(self, memory_ids: list[int]) -> None:
        """These were just recalled for a reply."""
        if not memory_ids:
            return
        now = self._clock()
        with self._lock, self._db:
            self._db.executemany("UPDATE memories SET last_used_at = ? WHERE id = ?", [(now, i) for i in memory_ids])

    def get(self, memory_id: int) -> Memory | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
        return _memory(row) if row else None

    def all(self, kind: MemoryKind | None = None) -> list[Memory]:
        """Newest first."""
        query = "SELECT * FROM memories"
        args: tuple[object, ...] = ()
        if kind:
            query += " WHERE kind = ?"
            args = (kind,)
        with self._lock:
            rows = self._db.execute(query + " ORDER BY updated_at DESC, id DESC", args).fetchall()
        return [_memory(row) for row in rows]

    def latest_conversation(self) -> Memory | None:
        conversations = self.all("conversation")
        return conversations[0] if conversations else None

    def delete(self, memory_id: int) -> bool:
        with self._lock, self._db:
            cursor = self._db.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
        if cursor.rowcount:
            logger.info("Forgot memory %d", memory_id)
        return bool(cursor.rowcount)

    def clear(self) -> int:
        with self._lock, self._db:
            cursor = self._db.execute("DELETE FROM memories")
        logger.info("Forgot everything (%d memories)", cursor.rowcount)
        return cursor.rowcount


def _memory(row: sqlite3.Row) -> Memory:
    def when(value: float | None) -> datetime | None:
        return datetime.fromtimestamp(value).astimezone() if value is not None else None

    return Memory(
        id=row["id"],
        kind=row["kind"],
        text=row["text"],
        source=row["source"],
        pinned=bool(row["pinned"]),
        created_at=when(row["created_at"]),  # type: ignore[arg-type]
        updated_at=when(row["updated_at"]),  # type: ignore[arg-type]
        last_used_at=when(row["last_used_at"]),
    )
