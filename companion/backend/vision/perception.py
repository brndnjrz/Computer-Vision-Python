"""Combines face, body and presence into one picture per frame, plus the cues she noticed.

Presence uses the face and the body together: turning your head far enough that the face model
loses you is not leaving, as long as your shoulders are still there.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import count

from protocol import BodyState, CueEvent, CueName, FaceState
from vision.body import BodyTracker, RawPose
from vision.face import FaceTracker, RawFace

# Someone counts as there after being seen this long, and as gone after being missing this long.
ARRIVE_S = 0.5
LEAVE_S = 2.5


class PresenceTracker:
    def __init__(self) -> None:
        self.present = False
        self._seen_since: float | None = None
        self._missing_since: float | None = None

    def update(self, seen: bool, now: float) -> CueName | None:
        if seen:
            self._missing_since = None
            if self.present:
                return None
            if self._seen_since is None:
                self._seen_since = now
            if now - self._seen_since >= ARRIVE_S:
                self.present = True
                return "arrived"
            return None

        self._seen_since = None
        if not self.present:
            return None
        if self._missing_since is None:
            self._missing_since = now
        if now - self._missing_since >= LEAVE_S:
            self.present = False
            return "left"
        return None


@dataclass
class Perception:
    face: FaceState | None = None
    body: BodyState | None = None
    cues: list[CueEvent] = field(default_factory=list)
    present: bool = False


class PerceptionTracker:
    """Call update() once per camera frame with whatever the face and pose models found."""

    def __init__(self) -> None:
        self.face = FaceTracker()
        self.body = BodyTracker()
        self.presence = PresenceTracker()
        self._ids = count(1)

    def update(
        self,
        now: float,
        face: RawFace | None,
        pose: RawPose | None,
        face_on: bool,
        body_on: bool,
        aspect: float = 0.75,
    ) -> Perception:
        if not face_on and not body_on:
            return Perception()

        found: list[tuple[CueName, float]] = []
        body_state: BodyState | None = None
        if body_on:
            body_state, body_cues = self.body.update(pose, now, aspect, head_pitch=self.face.pitch)
            found.extend(body_cues)

        face_state: FaceState | None = None
        if face_on:
            body_visible = body_state is not None and body_state.visible
            face_state, face_cues = self.face.update(face, now, aspect, body_visible=body_visible)
            found.extend(face_cues)

        seen = (face_state is not None and face_state.detected) or (body_state is not None and body_state.visible)
        presence = self.presence.update(seen, now)
        if presence == "arrived":
            self.face.start_calibration(now)
            self.body.start_calibration(now)

        cues: list[CueEvent] = []
        if presence is not None:
            cues.append(self._cue(presence, 0.0))
        if self.presence.present:
            # Cues only count once someone has actually sat down, and not on the frame they arrive.
            if presence is None:
                cues.extend(self._cue(name, value) for name, value in found)
        return Perception(face=face_state, body=body_state, cues=cues, present=self.presence.present)

    def _cue(self, name: CueName, value: float) -> CueEvent:
        return CueEvent(id=next(self._ids), name=name, value=value)
