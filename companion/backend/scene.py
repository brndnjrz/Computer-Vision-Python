"""The scene: one short-lived picture of the moment, kept up to date from the vision stream.

Who is there and for how long, where they are looking, their expression and posture, what their
hands are doing, what they hold or point at and what else is in view, what she is doing, and a list of recent events with times and confidence. It is
what lets her talk about what she sees: `describe()` turns it into a few plain sentences that go to
the chat model with each message. The browser can read it at /api/scene.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field

from protocol import CueName, GestureName, ObjectState, VisionUpdate
from vision.objects import where

Activity = Literal["idle", "thinking", "speaking"]

# Events older than this are forgotten; the description only mentions the last minute.
EVENT_MEMORY_S = 120.0
DESCRIBE_EVENTS_S = 60.0
MAX_EVENTS = 30
MAX_DESCRIBED_EVENTS = 5

# Ongoing states read from the latest face and body (see vision/face.py for the scales).
SMILING = 0.35
BROWS_UP = 0.3
TILTED_DEG = 12.0
LEANING_IN = 1.2
SITTING_BACK = 0.83
# Besides what they hold or point at, at most this many other objects are mentioned.
MAX_OTHER_OBJECTS = 3

# Short-term memory (Phase 7): what happened in the last half hour, in plain words, kept in RAM only.
# It goes to the chat model when you ask about the recent past ("did I just wave?").
TIMELINE_S = 1800.0
MAX_TIMELINE = 200
MAX_TOLD_MOMENTS = 12
SAME_MOMENT_S = 20.0  # the same thing again this soon is one moment, not two
MAX_SAID_CHARS = 140
# Too frequent to be worth remembering.
NOT_MOMENTS = frozenset({"looked_away", "looked_back"})

GESTURE_DONE: dict[GestureName, str] = {
    "wave": "waved at you",
    "thumbs_up": "gave you a thumbs up",
    "thumbs_down": "gave a thumbs down",
    "peace": "made a peace sign",
    "fist": "made a fist",
    "point_up": "pointed up",
    "love": "made the 'I love you' sign",
    "open_palm": "held up a palm for a high five",
}
GESTURE_HELD: dict[GestureName, str] = {
    "wave": "waving",
    "thumbs_up": "a thumbs up",
    "thumbs_down": "a thumbs down",
    "peace": "a peace sign",
    "fist": "a fist",
    "point_up": "pointing up",
    "love": "the 'I love you' sign",
    "open_palm": "an open palm",
}
CUE_DONE: dict[CueName, str] = {
    "arrived": "sat down in front of you",
    "left": "left",
    "looked_away": "looked away",
    "looked_back": "looked back at you",
    "smile": "smiled",
    "brows_raised": "raised their eyebrows",
    "head_tilt": "tilted their head",
    "nod": "nodded",
    "shake": "shook their head",
    "lean_in": "leaned in",
    "lean_back": "leaned back",
    "shrug": "shrugged",
    "arms_crossed": "crossed their arms",
}
# Cues whose value is a 0..1 strength; the rest are confident yes/no detections.
STRENGTH_CUES = frozenset({"smile", "brows_raised"})


class SceneEvent(BaseModel):
    kind: Literal["gesture", "cue"]
    name: str
    ago_s: float
    confidence: float = Field(ge=0, le=1)


class Scene(BaseModel):
    """The moment as she sees it. Fields are None when the camera or that kind of tracking is off."""

    camera: bool
    face_tracking: bool = False
    body_tracking: bool = False
    present: bool | None = None
    present_for_s: float | None = None
    away_for_s: float | None = None
    facing: bool | None = None
    looking_away_for_s: float | None = None
    expression: list[str] = Field(default_factory=list)
    posture: list[str] = Field(default_factory=list)
    hands: list[str] = Field(default_factory=list)
    objects: list[ObjectState] = Field(default_factory=list)
    activity: Activity = "idle"
    events: list[SceneEvent] = Field(default_factory=list)


class SceneResponse(BaseModel):
    """GET /api/scene: the scene and the words the chat model gets for it."""

    scene: Scene
    description: str | None


@dataclass
class _Moment:
    at: float
    text: str
    times: int = 1


@dataclass
class _Event:
    at: float
    kind: Literal["gesture", "cue"]
    name: str
    confidence: float


class SceneState:
    """Fed every vision update (see Broadcaster.observe). Cheap: it only keeps the latest state."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._latest: VisionUpdate | None = None
        self._events: deque[_Event] = deque(maxlen=MAX_EVENTS)
        self._present: bool | None = None
        self._since: float | None = None  # when presence last changed
        self._looking_away_since: float | None = None
        self.activity: Activity = "idle"
        self._timeline: deque[_Moment] = deque(maxlen=MAX_TIMELINE)
        self._held: set[int] = set()

    def observe(self, update: VisionUpdate) -> None:
        now = self._clock()
        self._latest = update
        scores = {hand.handedness: hand.gesture_score for hand in update.hands}
        for event in update.events:
            self._events.append(_Event(now, "gesture", event.name, round(scores.get(event.handedness, 0.8), 2)))
        for cue in update.cues:
            confidence = min(1.0, max(0.0, cue.value)) if cue.name in STRENGTH_CUES else 1.0
            self._events.append(_Event(now, "cue", cue.name, round(confidence, 2)))
        for event in update.events:
            self._moment(now, GESTURE_DONE[event.name])
        for cue in update.cues:
            if cue.name not in NOT_MOMENTS:
                self._moment(now, CUE_DONE[cue.name])
        held = {o.id for o in update.objects if o.held_by is not None}
        for obj in update.objects:
            if obj.id in held and obj.id not in self._held:
                self._moment(now, f"picked up {_article(obj.label)}")
        self._held = held

        tracking = update.perception.face == "ready" or update.perception.body == "ready"
        if not tracking or update.status.state != "running":
            self._present = None
            self._since = None
            self._looking_away_since = None
            return
        if update.present != self._present:
            self._present = update.present
            self._since = now
        face = update.face
        looking = update.present and face is not None and face.detected and face.facing
        if update.present and update.perception.face == "ready" and not looking:
            self._looking_away_since = self._looking_away_since or now
        else:
            self._looking_away_since = None

    def set_activity(self, activity: Activity) -> None:
        self.activity = activity

    def remember(self, text: str) -> None:
        """Add something to the last half hour ("showed you a cup up close, and you said: ...")."""
        self._moment(self._clock(), text)

    def showed(self, label: str | None, said: str | None) -> None:
        """You showed her something up close and she answered."""
        thing = _article(label) if label else "something"
        if said and len(said) > MAX_SAID_CHARS:
            said = said[:MAX_SAID_CHARS].rsplit(" ", 1)[0] + "..."
        self.remember(f'showed you {thing} up close, and you said: "{said}"' if said else f"showed you {thing} up close")

    def recent_past(self) -> str | None:
        """What happened in the last half hour, oldest first, for a question about it. None if nothing."""
        now = self._clock()
        self._forget_old(now)
        moments = list(self._timeline)[-MAX_TOLD_MOMENTS:]
        if not moments:
            return None
        told = []
        for m in moments:
            times = f" ({m.times} times)" if m.times > 1 else ""
            told.append(f"{_duration(now - m.at).replace('about ', '')} ago they {m.text}{times}")
        return f"In the last half hour, oldest first: {'; '.join(told)}."

    def _moment(self, now: float, text: str) -> None:
        self._forget_old(now)
        last = self._timeline[-1] if self._timeline else None
        if last is not None and last.text == text and now - last.at <= SAME_MOMENT_S:
            last.times += 1
            last.at = now
            return
        self._timeline.append(_Moment(now, text))

    def _forget_old(self, now: float) -> None:
        while self._timeline and now - self._timeline[0].at > TIMELINE_S:
            self._timeline.popleft()

    def snapshot(self) -> Scene:
        now = self._clock()
        while self._events and now - self._events[0].at > EVENT_MEMORY_S:
            self._events.popleft()
        events = [
            SceneEvent(kind=e.kind, name=e.name, ago_s=round(now - e.at, 1), confidence=e.confidence)
            for e in reversed(self._events)
        ]
        update = self._latest
        if update is None or update.status.state != "running":
            return Scene(camera=False, activity=self.activity, events=events)

        scene = Scene(
            camera=True,
            face_tracking=update.perception.face == "ready",
            body_tracking=update.perception.body == "ready",
            activity=self.activity,
            events=events,
            hands=[_hand(h.handedness, h.gesture, h.pointing) for h in update.hands],
            objects=list(update.objects),
        )
        if self._present is None:
            return scene

        scene.present = self._present
        since = round(now - self._since, 1) if self._since is not None else None
        if self._present:
            scene.present_for_s = since
        else:
            scene.away_for_s = since
            scene.hands = []
            scene.objects = []
            return scene

        face = update.face
        if scene.face_tracking and face is not None:
            scene.facing = face.detected and face.facing
            if self._looking_away_since is not None:
                scene.looking_away_for_s = round(now - self._looking_away_since, 1)
            if face.detected and face.calibrated:
                if face.smile >= SMILING:
                    scene.expression.append("smiling")
                if face.brows >= BROWS_UP:
                    scene.expression.append("eyebrows raised")
                if abs(face.roll) >= TILTED_DEG:
                    scene.expression.append("head tilted")
                if face.distance >= LEANING_IN:
                    scene.posture.append("leaning in close")
                elif face.distance <= SITTING_BACK:
                    scene.posture.append("sitting back")
        body = update.body
        if scene.body_tracking and body is not None and body.visible:
            if body.arms_crossed:
                scene.posture.append("arms crossed")
            if body.shrugging:
                scene.posture.append("shrugging")
        return scene


def _hand(handedness: str, gesture: GestureName | None, pointing: str | None) -> str:
    side = handedness.lower()
    if pointing == "forward":
        return f"{side} hand pointing at you"
    if pointing:
        return f"{side} hand pointing {pointing}"
    if gesture:
        return f"{side} hand showing {GESTURE_HELD[gesture]}"
    return f"{side} hand raised"


def _article(label: str) -> str:
    return f"an {label}" if label[:1] in "aeiou" else f"a {label}"


def object_phrase(obj: ObjectState) -> str:
    """"a cup in their right hand", "a bottle they are pointing at (on their left)", "a laptop (in front of them)"."""
    if obj.held_by is not None:
        return f"{_article(obj.label)} in their {obj.held_by.lower()} hand"
    if obj.pointed:
        return f"{_article(obj.label)} they are pointing at ({where(obj.box)})"
    return f"{_article(obj.label)} ({where(obj.box)})"


def _objects_line(objects: list[ObjectState]) -> str | None:
    active = [o for o in objects if o.held_by is not None or o.pointed]
    others = [o for o in objects if o.held_by is None and not o.pointed][:MAX_OTHER_OBJECTS]
    if not active and not others:
        return None
    return f"Objects you can make out (a quick guess, not a close look): {_join([object_phrase(o) for o in active + others])}."


def _duration(seconds: float) -> str:
    if seconds < 10:
        return "a few seconds"
    if seconds < 60:
        return f"about {int(round(seconds, -1))} seconds"
    minutes = round(seconds / 60)
    if minutes < 60:
        return "about a minute" if minutes == 1 else f"about {minutes} minutes"
    hours = round(minutes / 60)
    return "about an hour" if hours == 1 else f"about {hours} hours"


def _join(items: list[str]) -> str:
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def describe(scene: Scene, events_within_s: float = DESCRIBE_EVENTS_S) -> str | None:
    """A few plain sentences about what she can see, for the chat model. None without a camera.

    Only events from the last `events_within_s` seconds are mentioned (at most a minute). The chat
    passes the time since its last message, so each wave or nod is told to the model once, and she
    doesn't bring it up again on every reply.
    """
    if not scene.camera:
        return None
    lines: list[str] = []
    if scene.present is None:
        pass  # hands only: there is something to say only when a hand or gesture shows up
    elif not scene.present:
        away = f" (for {_duration(scene.away_for_s)})" if scene.away_for_s is not None else ""
        lines.append(f"Nobody is in front of the camera right now{away}.")
    else:
        here = f" (for {_duration(scene.present_for_s)})" if scene.present_for_s is not None else ""
        lines.append(f"The user is in front of you{here}.")
        state: list[str] = []
        if scene.facing is True:
            state.append("looking at you")
        elif scene.facing is False:
            away = scene.looking_away_for_s
            state.append(f"looking away (for {_duration(away)})" if away and away >= 10 else "looking away")
        state += scene.expression + scene.posture
        if state:
            lines.append(f"They are {_join(state)}.")
    if scene.hands:
        lines.append(f"You see their {_join(scene.hands)}.")
    if scene.present is not False:
        objects = _objects_line(scene.objects)
        if objects:
            lines.append(objects)

    within = min(events_within_s, DESCRIBE_EVENTS_S)
    recent = [e for e in scene.events if e.ago_s <= within][:MAX_DESCRIBED_EVENTS]
    if recent:
        done = []
        for e in reversed(recent):  # oldest first reads naturally
            table: dict[str, str] = dict(GESTURE_DONE) if e.kind == "gesture" else dict(CUE_DONE)
            words = table.get(e.name)
            if words:
                done.append(f"{words} ({_duration(e.ago_s).replace('about ', '')} ago)")
        if done:
            lines.append(f"Recently they {_join(done)}.")
    return " ".join(lines) or None
