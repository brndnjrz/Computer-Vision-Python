"""Fans vision updates out from the camera thread to every connected WebSocket.

Each browser gets a queue that holds only the newest update, so a slow browser never builds
up a backlog of stale frames. Gesture events and cues are never dropped, though: when an old
update is replaced, its events and cues are carried over into the new one.

Observers (such as the scene state) see every update, on the event loop.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable

from protocol import VisionUpdate

logger = logging.getLogger(__name__)


class Broadcaster:
    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        self._queues: set[asyncio.Queue[VisionUpdate]] = set()
        self._latest: VisionUpdate | None = None
        self._observers: list[Callable[[VisionUpdate], None]] = []

    def observe(self, observer: Callable[[VisionUpdate], None]) -> None:
        """Call `observer` with every update, on the event loop. It must be quick."""
        self._observers.append(observer)

    def publish_threadsafe(self, update: VisionUpdate) -> None:
        """Safe to call from any thread, including the camera thread."""
        try:
            self._loop.call_soon_threadsafe(self._publish, update)
        except RuntimeError:
            # The event loop has shut down (app is stopping). Nothing to deliver to.
            logger.debug("Dropped vision update after event loop closed")

    def subscribe(self) -> asyncio.Queue[VisionUpdate]:
        queue: asyncio.Queue[VisionUpdate] = asyncio.Queue(maxsize=1)
        if self._latest is not None:
            queue.put_nowait(self._latest)
        self._queues.add(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue[VisionUpdate]) -> None:
        self._queues.discard(queue)

    @property
    def subscriber_count(self) -> int:
        return len(self._queues)

    def _publish(self, update: VisionUpdate) -> None:
        # New subscribers get the latest snapshot, but not events that already happened.
        self._latest = update.model_copy(update={"events": [], "cues": []})
        for observer in self._observers:
            try:
                observer(update)
            except Exception as exc:
                logger.error("Vision observer failed: %s", exc, exc_info=True)
        for queue in list(self._queues):
            self._offer(queue, update)

    @staticmethod
    def _offer(queue: asyncio.Queue[VisionUpdate], update: VisionUpdate) -> None:
        if queue.full():
            stale = queue.get_nowait()
            if stale.events or stale.cues:
                update = update.model_copy(
                    update={"events": [*stale.events, *update.events], "cues": [*stale.cues, *update.cues]}
                )
        queue.put_nowait(update)
