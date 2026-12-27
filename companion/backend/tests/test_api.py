"""API tests. A fake vision source stands in for the camera so no hardware is needed."""

from __future__ import annotations

from collections.abc import Callable

import httpx
import pytest
from fastapi.testclient import TestClient

from main import create_app
from protocol import GestureEvent, VisionStatus, VisionUpdate
from settings import Settings


class FakeVision:
    instances: list[FakeVision] = []

    def __init__(self, settings: Settings, publish: Callable[[VisionUpdate], None]) -> None:
        self.publish = publish
        self._status = VisionStatus(state="running")
        self.started = False
        self.stopped = False
        self.focused = []
        FakeVision.instances.append(self)

    @property
    def status(self) -> VisionStatus:
        return self._status

    def latest_jpeg(self) -> tuple[int, bytes | None]:
        return 0, None

    snapshot: bytes | None = b"\xff\xd8fake-jpeg"
    focused: list[int | None] = []

    def snapshot_jpeg(self) -> bytes | None:
        return self.snapshot

    def focus(self, object_id: int | None, seconds: float) -> None:
        self.focused.append(object_id)

    def start(self) -> None:
        self.started = True
        self.publish(VisionUpdate(status=self._status))

    def stop(self) -> None:
        self.stopped = True


class BrokenVision(FakeVision):
    @property
    def status(self) -> VisionStatus:
        raise RuntimeError("boom")


@pytest.fixture(autouse=True)
def clear_instances() -> None:
    FakeVision.instances.clear()


async def test_health_reports_vision_status() -> None:
    app = create_app(Settings(), vision_factory=FakeVision)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "vision": {"state": "running", "detail": None}}
    assert FakeVision.instances[0].started
    assert FakeVision.instances[0].stopped


async def test_health_returns_500_when_vision_fails() -> None:
    app = create_app(Settings(), vision_factory=BrokenVision)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.get("/api/health")
    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error"}


def test_websocket_streams_updates_and_events() -> None:
    app = create_app(Settings(), vision_factory=FakeVision)
    with TestClient(app) as client, client.websocket_connect("/ws/vision") as ws:
        first = ws.receive_json()
        assert first["type"] == "vision"
        assert first["status"]["state"] == "running"

        event = GestureEvent(id=1, name="wave", handedness="Right")
        FakeVision.instances[0].publish(VisionUpdate(status=VisionStatus(state="running"), events=[event]))
        second = ws.receive_json()
        assert second["events"] == [{"id": 1, "name": "wave", "handedness": "Right"}]
