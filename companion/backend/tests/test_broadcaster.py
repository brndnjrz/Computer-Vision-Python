from __future__ import annotations

import asyncio

from broadcaster import Broadcaster
from protocol import GestureEvent, VisionStatus, VisionUpdate

RUNNING = VisionStatus(state="running")


def update(fps: float, *event_names: str) -> VisionUpdate:
    events = [GestureEvent(id=i, name=n, handedness="Right") for i, n in enumerate(event_names)]  # type: ignore[arg-type]
    return VisionUpdate(status=RUNNING, fps=fps, events=events)


async def test_slow_client_keeps_latest_frame_and_all_events() -> None:
    broadcaster = Broadcaster(asyncio.get_running_loop())
    queue = broadcaster.subscribe()

    broadcaster._publish(update(10, "wave"))
    broadcaster._publish(update(20))
    broadcaster._publish(update(30, "fist"))

    received = queue.get_nowait()
    assert received.fps == 30
    assert [e.name for e in received.events] == ["wave", "fist"]
    assert queue.empty()


async def test_new_subscriber_gets_snapshot_without_old_events() -> None:
    broadcaster = Broadcaster(asyncio.get_running_loop())
    broadcaster._publish(update(15, "peace"))
    snapshot = broadcaster.subscribe().get_nowait()
    assert snapshot.fps == 15
    assert snapshot.events == []


async def test_publish_threadsafe_delivers_on_loop() -> None:
    broadcaster = Broadcaster(asyncio.get_running_loop())
    queue = broadcaster.subscribe()
    await asyncio.to_thread(broadcaster.publish_threadsafe, update(12, "love"))
    received = await asyncio.wait_for(queue.get(), timeout=1)
    assert [e.name for e in received.events] == ["love"]


async def test_unsubscribe_stops_delivery() -> None:
    broadcaster = Broadcaster(asyncio.get_running_loop())
    queue = broadcaster.subscribe()
    broadcaster.unsubscribe(queue)
    broadcaster._publish(update(1))
    assert queue.empty()
    assert broadcaster.subscriber_count == 0


async def test_slow_client_keeps_every_cue_too() -> None:
    from protocol import CueEvent

    broadcaster = Broadcaster(asyncio.get_running_loop())
    queue = broadcaster.subscribe()
    broadcaster._publish(VisionUpdate(status=RUNNING, cues=[CueEvent(id=1, name="smile")]))
    broadcaster._publish(VisionUpdate(status=RUNNING, cues=[CueEvent(id=2, name="nod")]))
    received = queue.get_nowait()
    assert [c.name for c in received.cues] == ["smile", "nod"]
    assert broadcaster.subscribe().get_nowait().cues == []


async def test_observers_see_every_update_and_failures_are_contained() -> None:
    broadcaster = Broadcaster(asyncio.get_running_loop())
    seen: list[float] = []

    def broken(_: VisionUpdate) -> None:
        raise RuntimeError("observer bug")

    broadcaster.observe(broken)
    broadcaster.observe(lambda u: seen.append(u.fps))
    queue = broadcaster.subscribe()
    broadcaster._publish(update(1))
    broadcaster._publish(update(2))
    assert seen == [1, 2]
    assert queue.get_nowait().fps == 2
