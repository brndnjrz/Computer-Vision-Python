"""Compare two VRM summaries (from inspect_vrm_file.py) and list what changed.

Used after every export to prove that only the intended things changed.

Usage:
    python3 -I scripts/compare_vrm.py docs/vrm_file_summary.json docs/vrm_v1_summary.json
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

logger = logging.getLogger("compare_vrm")

SECTIONS = (
    "vrm_spec",
    "meta",
    "counts",
    "meshes",
    "materials",
    "vrm_material_properties",
    "images",
    "humanoid_bones",
    "blend_shape_groups",
    "look_at",
    "spring_bone_groups",
    "collider_groups",
)


def normalize(value: Any) -> Any:
    """Round floats so 0.4 and 0.4000000059604645 (float32 storage) compare equal."""
    if isinstance(value, float):
        return round(value, 4)
    if isinstance(value, int) and not isinstance(value, bool):
        return round(float(value), 4)
    if isinstance(value, list):
        return [normalize(v) for v in value]
    if isinstance(value, dict):
        return {k: normalize(v) for k, v in value.items()}
    return value


def diff(section: str, before: Any, after: Any) -> list[str]:
    """Return human-readable differences for one section."""
    before, after = normalize(before), normalize(after)
    if before == after:
        return []
    if isinstance(before, dict) and isinstance(after, dict):
        lines = []
        for key in sorted(set(before) | set(after)):
            if before.get(key) != after.get(key):
                lines.append(f"{section}.{key}: {before.get(key)!r} -> {after.get(key)!r}")
        return lines
    named = all(isinstance(x, dict) and "name" in x for x in (before or []) + (after or []))
    if isinstance(before, list) and isinstance(after, list) and named:
        old = {item["name"]: item for item in before}
        new = {item["name"]: item for item in after}
        lines = []
        for name in sorted(set(old) | set(new)):
            a, b = old.get(name), new.get(name)
            if a == b:
                continue
            if a is None or b is None:
                lines.append(f"{section}[{name}]: {a!r} -> {b!r}")
                continue
            for key in sorted(set(a) | set(b)):
                if a.get(key) != b.get(key):
                    lines.append(f"{section}[{name}].{key}: {a.get(key)!r} -> {b.get(key)!r}")
        return lines
    return [f"{section}: {before!r} -> {after!r}"]


def main(argv: list[str]) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if len(argv) != 3:
        logger.error("Usage: compare_vrm.py <before.json> <after.json>")
        return 2
    before = json.loads(Path(argv[1]).read_text())
    after = json.loads(Path(argv[2]).read_text())
    changes = [line for section in SECTIONS for line in diff(section, before.get(section), after.get(section))]
    if not changes:
        logger.info("No differences")
    for line in changes:
        logger.info("%s", line)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
