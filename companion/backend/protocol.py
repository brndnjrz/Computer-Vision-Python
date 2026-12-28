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

# Which way a pointing finger points, in screen terms as you see the mirrored preview.
# "forward" means at the camera (at her).
PointingDirection = Literal["up", "down", "left", "right", "forward"]

# Things she noticed about you (Phase 4). Each fires once when it happens.
CueName = Literal[
    "arrived",  # someone sat down in front of the camera
    "left",  # nobody there any more
    "looked_away",
    "looked_back",
    "smile",
    "brows_raised",
    "head_tilt",  # value: +1 tilted toward screen-right, -1 toward screen-left
    "nod",
    "shake",
    "lean_in",
    "lean_back",
    "shrug",
    "arms_crossed",
]

# off: switched off in settings. missing: model file not downloaded. error: failed to load.
FeatureState = Literal["off", "missing", "ready", "error"]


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
    pointing: PointingDirection | None = None


class GestureEvent(BaseModel):
    """A gesture that was held long enough to count. The character reacts to these."""

    id: int
    name: GestureName
    handedness: Handedness


class FaceState(BaseModel):
    """Your face this frame. Angles are degrees from your own calibrated neutral, not the camera's."""

    detected: bool  # the face model sees your face this frame
    facing: bool = False  # looking roughly at her
    calibrated: bool = False  # neutral face and normal distance learned
    yaw: float = 0.0  # + turned toward screen-right
    pitch: float = 0.0  # + looking up
    roll: float = 0.0  # + tilted toward screen-right
    smile: float = 0.0  # 0..1 above your neutral face
    brows: float = 0.0  # 0..1 above your neutral face
    distance: float = 1.0  # face size against your normal: above 1 is closer
    position: Point2D = Field(default_factory=lambda: Point2D(x=0.5, y=0.5))  # between the eyes
    # A few raw expression scores (0..1) for mirror mode, named like ARKit blendshapes.
    # Left/Right are as seen in the mirrored preview, so they map straight onto her face as a mirror.
    expressions: dict[str, float] = Field(default_factory=dict)


class BodyState(BaseModel):
    """Your upper body this frame."""

    visible: bool
    shrugging: bool = False
    arms_crossed: bool = False


class Box(BaseModel):
    """A rectangle in normalized image coordinates (0..1), mirrored like a selfie view."""

    x: float
    y: float
    w: float
    h: float


class ObjectState(BaseModel):
    """An object in view (Phase 6), steady across frames. `id` stays the same while it is in view."""

    id: int
    label: str  # one of the detector's everyday labels: cup, bottle, cell phone, book...
    score: float
    box: Box
    held_by: Handedness | None = None
    pointed: bool = False  # you are pointing at it


class CueEvent(BaseModel):
    """Something she noticed about you, sent once when it happens."""

    id: int
    name: CueName
    value: float = 0.0


class PerceptionStatus(BaseModel):
    face: FeatureState = "off"
    body: FeatureState = "off"
    objects: FeatureState = "off"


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
    face: FaceState | None = None  # None when face tracking is not running
    body: BodyState | None = None  # None when body tracking is not running
    cues: list[CueEvent] = Field(default_factory=list)
    present: bool = False  # someone is sitting there (face or body seen, with a little patience)
    objects: list[ObjectState] = Field(default_factory=list)
    # The object her current reply is about (highlighted in the preview, she looks at it), if any.
    focus_id: int | None = None
    perception: PerceptionStatus = Field(default_factory=PerceptionStatus)


class HealthResponse(BaseModel):
    status: Literal["ok"]
    vision: VisionStatus
