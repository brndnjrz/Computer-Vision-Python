"""Messages sent from the backend to the browser over the /ws/vision WebSocket.

The frontend mirrors these shapes in frontend/src/vision/types.ts. Keep them in sync.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Handedness = Literal["Left", "Right"]

GestureName = Literal[
    "wave",
    "thumbs_up",
    "thumbs_down",
    "peace",
    "fist",
    "point_up",
    "love",
    "open_palm",
]

VisionState = Literal["starting", "running", "camera_unavailable", "model_missing", "error"]


class Point2D(BaseModel):
    """A point in normalized image coordinates (0..1), already mirrored like a selfie view."""

    x: float
    y: float


class HandState(BaseModel):
    """What the camera sees for one hand in the current frame."""

    handedness: Handedness
    gesture: GestureName | None = None
    gesture_score: float = 0.0
    fingers_up: int = Field(ge=0, le=5)
    palm: Point2D


class GestureEvent(BaseModel):
    """A gesture that was held long enough to count. The character reacts to these."""

    id: int
    name: GestureName
    handedness: Handedness


class VisionStatus(BaseModel):
    state: VisionState
    detail: str | None = None


class VisionUpdate(BaseModel):
    """One message on the WebSocket: the current snapshot plus any new gesture events."""

    type: Literal["vision"] = "vision"
    status: VisionStatus
    fps: float = 0.0
    hands: list[HandState] = Field(default_factory=list)
    events: list[GestureEvent] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: Literal["ok"]
    vision: VisionStatus
