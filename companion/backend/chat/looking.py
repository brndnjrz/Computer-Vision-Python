"""Taking a close look (Phase 6): when your message is about something in front of the camera, she
sends one camera frame with it to a model that can read images, and she looks at the object.

`wants_look` reads your message with simple word patterns ("what am I holding?", "read this",
"what colour is it?"). The camera button in the chat panel asks for a look outright. `pick_focus`
chooses the object the message is about: the one you point at, then the one you hold, then one you
name ("the cup", "the one on the left").
"""

from __future__ import annotations

import re

from protocol import ObjectState

_LOOK = re.compile(
    r"\b(what('?s| is| are) (this|these)|what am i (holding|showing you|pointing at|wearing)|"
    r"what('?s| is) in my hands?|what('?s| is) (this|that) i'?m (holding|pointing at)|"
    r"(can|could) you (see|read) (this|these|it|my|what)|can you see me|"
    r"read (this|that|it|the label|what)|what does (it|this|that) say|what('?s| is) written|"
    r"what colou?r (is|are) (this|these|it|my)|how many (fingers|am i|do you see|can you see)|"
    r"look at (this|these|that|my)|take a (close )?look|have a look|"
    r"what do you see|what can you see|describe (this|these|what you see)|recogni[sz]e (this|it)|"
    r"the one on the (left|right)|(this|that) one)\b",
    re.IGNORECASE,
)
_LEFT = re.compile(r"\b(on|to) the left\b|\bleft(-hand)? one\b|\bthe left\b", re.IGNORECASE)
_RIGHT = re.compile(r"\b(on|to) the right\b|\bright(-hand)? one\b|\bthe right\b", re.IGNORECASE)


def wants_look(text: str) -> bool:
    """True when the message is about something the camera can see."""
    return bool(_LOOK.search(text))


def _names(label: str) -> tuple[str, ...]:
    """'cell phone' is also 'phone'; 'tv' is also 'television'."""
    extra = {"cell phone": ("phone",), "tv": ("television", "tv"), "dining table": ("table",)}
    return (label, *extra.get(label, ()))


def _mentioned(obj: ObjectState, text: str) -> bool:
    lowered = text.lower()
    return any(re.search(rf"\b{re.escape(name)}s?\b", lowered) for name in _names(obj.label))


def _center_x(obj: ObjectState) -> float:
    return obj.box.x + obj.box.w / 2


def pick_focus(objects: list[ObjectState], text: str, looking: bool) -> ObjectState | None:
    """The object the message is about, or None.

    Pointing and holding only count when the message asks for a look (talking while holding a cup
    is not about the cup). "Left" and "right" are the user's, which is the mirrored frame's.
    """
    if not objects:
        return None
    if looking:
        for obj in objects:
            if obj.pointed:
                return obj
        for obj in objects:
            if obj.held_by is not None:
                return obj
    named = [o for o in objects if _mentioned(o, text)]
    pool = named or (objects if looking else [])
    if not pool:
        return None
    if _LEFT.search(text):
        return min(pool, key=_center_x)
    if _RIGHT.search(text):
        return max(pool, key=_center_x)
    return max(pool, key=lambda o: o.score) if named else None
