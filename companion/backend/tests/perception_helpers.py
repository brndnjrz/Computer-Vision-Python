"""Synthetic faces and bodies for the perception tests, so they never need a camera.

The face is a tiny 3D model (two eye corners and a nose tip) rotated by a known head pose and
projected onto the image, so tests can check the angles come back out.
"""

from __future__ import annotations

import math

from vision.body import RawPose
from vision.face import EYE_CORNERS, NOSE_TIP, RawFace

ASPECT = 0.75  # 640 x 480
FACE_POINTS = 478
EYE_HALF = 4.5  # cm from the middle of the face to an outer eye corner
NOSE_DROP = 4.5  # cm below the eye line
NOSE_DEPTH = 3.5  # cm in front of the eye corners


def _pose(point: tuple[float, float, float], yaw: float, pitch: float, roll: float) -> tuple[float, float, float]:
    """Rotate a face point (x right, y down, z toward the camera) by a head pose in degrees."""
    x, y, z = point
    a = math.radians(yaw)
    x, z = x * math.cos(a) + z * math.sin(a), -x * math.sin(a) + z * math.cos(a)
    b = math.radians(pitch)
    y, z = y * math.cos(b) - z * math.sin(b), y * math.sin(b) + z * math.cos(b)
    c = math.radians(roll)
    x, y = x * math.cos(c) - y * math.sin(c), x * math.sin(c) + y * math.cos(c)
    return x, y, z


def make_face(
    yaw: float = 0.0,
    pitch: float = 0.0,
    roll: float = 0.0,
    cx: float = 0.5,
    cy: float = 0.45,
    scale: float = 0.01,  # frame widths per cm: eye corners about 0.09 apart
    smile: float = 0.0,
    brows: float = 0.0,
    extra: dict[str, float] | None = None,
) -> RawFace:
    landmarks = [(cx, cy, 0.0)] * FACE_POINTS
    model = {
        EYE_CORNERS[0]: (-EYE_HALF, 0.0, 0.0),
        EYE_CORNERS[1]: (EYE_HALF, 0.0, 0.0),
        NOSE_TIP: (0.0, NOSE_DROP, NOSE_DEPTH),
    }
    for index, point in model.items():
        x, y, z = _pose(point, yaw, pitch, roll)
        landmarks[index] = (cx + x * scale, cy + y * scale / ASPECT, -z * scale)
    blendshapes = {
        "mouthSmileLeft": smile,
        "mouthSmileRight": smile,
        "browInnerUp": brows,
        "browOuterUpLeft": brows,
        "browOuterUpRight": brows,
        **(extra or {}),
    }
    return RawFace(landmarks=landmarks, blendshapes=blendshapes)


def make_pose(
    shoulder_y: float = 0.75,
    nose_y: float = 0.45,
    width: float = 0.3,
    cx: float = 0.5,
    wrists: tuple[float, float] | None = None,  # x of wrist 15 and 16
    wrist_y: float = 0.9,
    visibility: float = 0.95,
) -> RawPose:
    """Shoulder 11 on screen-left, 12 on screen-right (as on the mirrored frame)."""
    points = [(cx, 0.5, 0.0, 0.1)] * 33
    points[0] = (cx, nose_y, 0.0, visibility)
    points[11] = (cx - width / 2, shoulder_y, 0.0, visibility)
    points[12] = (cx + width / 2, shoulder_y, 0.0, visibility)
    if wrists is not None:
        points[15] = (wrists[0], wrist_y, 0.0, visibility)
        points[16] = (wrists[1], wrist_y, 0.0, visibility)
    return RawPose(landmarks=points)
