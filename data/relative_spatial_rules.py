"""Offline relative-spatial rules extracted from the frozen data builder.

The original development script also submitted prompts to a local language
service. This submission keeps the deterministic relation selection and prompt
schema, while deliberately omitting transport, endpoints, and API payloads.
"""

from __future__ import annotations

import random

import numpy as np


DIRECTION_PHRASES = {
    "left": "to the left of",
    "right": "to the right of",
    "above": "above",
    "below": "below",
    "front": "in front of",
    "back": "behind",
}


def compute_relative_position(part_idx, part_centers, part_names, rng=None):
    """Select one grounded relation using the frozen canonical-axis rules.

    Raw coordinates are interpreted as follows: +z is above, -z is below,
    -y is right, +y is left, -x is front, and +x is back. Opposing-axis
    ``between`` candidates receive weight 3; one-sided relations receive 2.
    """
    if len(part_centers) < 2:
        return None
    rng = rng or random
    target = np.asarray(part_centers[part_idx])
    directions = {name: [] for name in DIRECTION_PHRASES}
    for index, (center, name) in enumerate(zip(part_centers, part_names)):
        if index == part_idx:
            continue
        dx, dy, dz = np.asarray(center) - target
        if dz > 0.05:
            directions["above"].append((dz, name))
        if dz < -0.05:
            directions["below"].append((-dz, name))
        if dy < -0.05:
            directions["right"].append((-dy, name))
        if dy > 0.05:
            directions["left"].append((dy, name))
        if dx < -0.05:
            directions["front"].append((-dx, name))
        if dx > 0.05:
            directions["back"].append((dx, name))

    nearest = {
        direction: min(values, key=lambda item: item[0])[1]
        for direction, values in directions.items()
        if values
    }
    if not nearest:
        return None

    candidates = []
    for first, second in (("left", "right"), ("below", "above"), ("back", "front")):
        if first in nearest and second in nearest:
            candidates.append((f"between the {nearest[first]} and the {nearest[second]}", 3.0))
    for direction, name in nearest.items():
        candidates.append((f"{DIRECTION_PHRASES[direction]} the {name}", 2.0))

    descriptions, weights = zip(*candidates)
    return rng.choices(descriptions, weights=weights, k=1)[0]


def make_generation_prompt(category, part, relation, color=None, instruction_style=True):
    """Return the frozen grounded-generation prompt without sending it."""
    properties = f"object={category}, part={part}, position={relation}"
    if color:
        properties += f", color={color}"
    if instruction_style:
        return (
            "Generate 1 natural language instruction (max 15 words) that a user "
            "would type to locate a specific part of a 3D object. Part properties: "
            f"{properties}. Start with an action verb like segment, find, select, "
            "highlight, or locate. Do not include information that contradicts the "
            "given properties. Output only the instruction."
        )
    return (
        "Generate 1 noun phrase description (max 15 words) for a specific part of "
        f"a 3D object. Part properties: {properties}. Use a noun phrase, not a full "
        "sentence. Do not include information that contradicts the given properties. "
        "Output only the description."
    )
