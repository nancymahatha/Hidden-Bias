"""The data-collection protocol, in one place.

Changing the protocol - which angles are in scope, how many images each person
contributes - must not mean editing five scripts and hoping they agree. Every
stage that filters images imports the constants here, so there is exactly one
definition of "in scope".

Current protocol (2026-10-25)
-----------------------------
Three *required* angles per participant: Front, 3-4 Left, 3-4 Right.
One *optional* angle: From Top.

From Top is kept because it is the only condition that produces genuinely hard
genuine pairs. With the three required angles alone every model separates the
pilot data perfectly (AUC 1.000, EER 0.00%), and a fairness audit with no errors
to measure has nothing to say. So the angle is collected when it can be captured
cleanly, and its absence is not a data-quality failure.

That distinction matters downstream: ``missing_angles()`` reports only required
gaps, so a participant without a From Top shot is complete, not incomplete.

What "in scope" does and does not mean
-------------------------------------
In scope = eligible for the analysis. It is not a statement about image
quality; a blurry Front image is still in scope and will be rejected later by
the quality check, with its own reason code. Keeping the two decisions
separate means a dropped angle and a failed detection never look alike in the
reports.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

#: Angles every participant must contribute, in capture order.
REQUIRED_ANGLES: tuple[str, ...] = ("Front", "3-4 Left", "3-4 Right")

#: Angles collected when possible. Absence is not a defect.
OPTIONAL_ANGLES: tuple[str, ...] = ("From Top",)

#: Everything that enters the pipeline.
ANGLES_IN_SCOPE: tuple[str, ...] = REQUIRED_ANGLES + OPTIONAL_ANGLES

#: Angles collected but deliberately excluded from the current analysis.
EXCLUDED_ANGLES: tuple[str, ...] = ("From Top",)

#: Images a participant must contribute.
TARGET_IMAGES_PER_PARTICIPANT: int = len(REQUIRED_ANGLES)

#: Below this, a participant cannot form a single genuine pair and is dropped.
MIN_IMAGES_PER_PARTICIPANT: int = 2

#: Study target from the requirement document.
TARGET_PARTICIPANTS: int = 50


def normalise_angle(angle: str) -> str:
    """Fold an angle label to a comparable key.

    The label arrives from a Google Drive folder name, so it can carry stray
    whitespace, different casing, or an en dash instead of a hyphen.
    """
    text = str(angle or "").strip().casefold()
    for dash in ("\u2013", "\u2014", "\u2212"):
        text = text.replace(dash, "-")
    return " ".join(text.replace("_", " ").split())


_SCOPE_KEYS = {normalise_angle(angle) for angle in ANGLES_IN_SCOPE}
_EXCLUDED_KEYS = {normalise_angle(angle) for angle in EXCLUDED_ANGLES}


def angle_in_scope(angle: str) -> bool:
    """True if this angle is part of the current analysis."""
    return normalise_angle(angle) in _SCOPE_KEYS


def angle_is_excluded(angle: str) -> bool:
    """True if this angle was deliberately dropped from the analysis."""
    return normalise_angle(angle) in _EXCLUDED_KEYS


def angle_is_unknown(angle: str) -> bool:
    """True if the label matches neither list.

    An unknown angle is a collection error, not a scope decision - typically a
    renamed Drive folder or a stray file dropped in the wrong place. It is
    reported rather than silently kept or silently dropped.
    """
    key = normalise_angle(angle)
    return key not in _SCOPE_KEYS and key not in _EXCLUDED_KEYS


def split_by_scope(rows):
    """Split inventory rows into (in_scope, excluded, unknown)."""
    in_scope, excluded, unknown = [], [], []
    for row in rows:
        angle = row.get("angle", "")
        if angle_is_excluded(angle):
            excluded.append(row)
        elif angle_in_scope(angle):
            in_scope.append(row)
        else:
            unknown.append(row)
    return in_scope, excluded, unknown


def angle_counts(rows) -> Counter:
    """Count rows per angle label, preserving the protocol order first."""
    counts = Counter(row.get("angle", "") for row in rows)
    ordered = Counter()
    for angle in ANGLES_IN_SCOPE + EXCLUDED_ANGLES:
        if angle in counts:
            ordered[angle] = counts.pop(angle)
    ordered.update(counts)
    return ordered


def missing_angles(angles) -> list[str]:
    """Which *required* angles a participant is missing.

    Optional angles are deliberately not reported here - a participant without
    a From Top shot is complete.
    """
    present = {normalise_angle(angle) for angle in angles}
    return [
        angle for angle in REQUIRED_ANGLES if normalise_angle(angle) not in present
    ]


def has_optional_angles(angles) -> bool:
    """True if the participant contributed at least one optional angle."""
    present = {normalise_angle(angle) for angle in angles}
    return any(normalise_angle(angle) in present for angle in OPTIONAL_ANGLES)


def describe() -> str:
    """One-line human summary of the protocol."""
    text = (
        f"{len(REQUIRED_ANGLES)} required angles "
        f"({', '.join(REQUIRED_ANGLES)})"
    )
    if OPTIONAL_ANGLES:
        text += f", optional: {', '.join(OPTIONAL_ANGLES)}"
    if EXCLUDED_ANGLES:
        text += f", excluded: {', '.join(EXCLUDED_ANGLES)}"
    return text


#: A filename that starts with a participant ID: P012, P012_front, P012-front.
ID_PREFIX = re.compile(r"^[Pp]\s*0*(\d{1,3})(?![0-9])")

#: Angle words understood in a filename, mapped to the canonical label.
ANGLE_TOKENS: dict[str, str] = {
    "front": "Front",
    "left": "3-4 Left",
    "right": "3-4 Right",
    "top": "From Top",
}


def angle_from_filename(filename: str) -> str | None:
    """Read the angle from a filename like ``P010_left.jpg``.

    The token must be the first word after the participant ID, so a name that
    happens to contain "top" or "right" is not mistaken for an angle. Returns
    None when the filename carries no angle, which is the normal case for
    Google Form uploads - the caller then falls back to the folder name.
    """
    stem = Path(str(filename).replace("\\", "/")).stem
    text = ID_PREFIX.sub("", stem.strip())
    key = re.sub(r"[^a-z0-9]+", "", text.casefold())
    if not key:
        return None
    # "3-4left" folds to "34left"; drop the side marker so "left" leads.
    if key.startswith("34") and len(key) > 2:
        key = key[2:]
    for token, angle in ANGLE_TOKENS.items():
        if key.startswith(token):
            return angle
    return None


def participant_from_filename(filename: str) -> str | None:
    """Read the participant ID from a filename, if it carries one.

    The preferred naming convention is ``P012_front.jpg``: the ID is explicit,
    survives renaming, and needs no guessing. Falls back to None so the caller
    can try the older "name after the last ' - '" convention used by Google Form
    uploads.
    """
    stem = Path(str(filename).replace("\\", "/")).stem
    match = ID_PREFIX.match(stem.strip())
    if not match:
        return None
    number = int(match.group(1))
    if number < 1:
        return None
    return f"P{number:03d}"


def name_from_filename(filename: str) -> str:
    """The human name embedded in a Google Form upload filename, folded."""
    stem = Path(str(filename).replace("\\", "/")).stem
    if " - " in stem:
        stem = stem.split(" - ", 1)[1]
    return " ".join(stem.strip().casefold().split())


def identity_key(filename: str) -> tuple[str, str]:
    """How two images are decided to belong to the same person.

    Returns ("id", "P012") when the filename carries an explicit ID, otherwise
    ("name", "sita sharma"). The ID path is exact; the name path is a heuristic
    and is what ``check_collection.py`` warns about.
    """
    participant = participant_from_filename(filename)
    if participant:
        return ("id", participant)
    return ("name", name_from_filename(filename))
