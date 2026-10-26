"""Build one ordered roster: every person, all their images together.

Three pools feed this:

1. ``data/raw/extracted/``  already imported, identity from ``image_inventory.csv``
2. ``data/raw/*.jpeg``      new loose batch, identity parsed from the filename
3. ``data/*.jpeg``          stray files that never entered a batch

Filenames in the loose pools look like ``<person> <angle>.jpeg``, but not
consistently:

    chetri adult male left.jpeg      person = "chetri adult male",  angle = left
    brahmin adult front male.jpeg    person = "brahmin adult male", angle = front
    chetri girl 2 ledt 3.jpeg        person = "chetri girl 2",      angle = left
    mausi straight.jpeg              person = "mausi",              angle = front

So a number means two different things depending on what precedes it:

* number after an angle word  -> variant index of that angle ("left 2")
* number anywhere else        -> part of the person's label ("girl 2")

Parsing therefore walks the tokens once: angle words are consumed together
with any digits that follow them, everything else is the label.

Run:
    python src/build_roster.py
    python src/build_roster.py --csv metadata/person_roster.csv
"""

from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INVENTORY = PROJECT_ROOT / "metadata" / "image_inventory.csv"
EXTRACTED = PROJECT_ROOT / "data" / "raw" / "extracted"
RAW = PROJECT_ROOT / "data" / "raw"
DATA = PROJECT_ROOT / "data"

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

#: spelling -> canonical angle. Typos in the source data are common.
ANGLE_ALIASES = {
    "front": "Front",
    "frontal": "Front",
    "straight": "Front",
    "sfront": "Front",
    "fron": "Front",
    "left": "3-4 Left",
    "ledt": "3-4 Left",
    "lft": "3-4 Left",
    "right": "3-4 Right",
    "rigth": "3-4 Right",
    "top": "From Top",
    "fromtop": "From Top",
}

#: Angles the protocol requires for a complete participant. Extra shots at an
#: angle that is already covered are fine - more images means more genuine
#: pairs, which is only ever good for the analysis.
REQUIRED = ("Front", "3-4 Left", "3-4 Right")


def parse_filename(stem: str) -> tuple[str, list[str]]:
    """Split a loose filename into (person label, list of angles found)."""
    text = re.sub(r"\s+", " ", stem.strip().casefold())
    tokens = text.split(" ")
    label: list[str] = []
    angles: list[str] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token in ANGLE_ALIASES:
            angles.append(ANGLE_ALIASES[token])
            index += 1
            # swallow a variant index: "left 2", "ledt 3"
            while index < len(tokens) and tokens[index].isdigit():
                index += 1
        else:
            label.append(token)
            index += 1
    return " ".join(label).strip(), angles


def person_key(label: str) -> str:
    """Fold a label for grouping: collapse whitespace, drop punctuation."""
    return re.sub(r"[^a-z0-9 ]+", "", label.casefold()).strip()


def imported_people() -> list[dict]:
    """The participants already in the pipeline, from the inventory."""
    if not INVENTORY.exists():
        return []
    with INVENTORY.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    by_id: dict[str, dict] = {}
    for row in rows:
        pid = row["participant_id"].strip()
        record = by_id.setdefault(
            pid,
            {"person_key": pid, "label": "", "pool": "imported", "files": []},
        )
        record["files"].append(
            {"path": row["source_file"], "angle": row["angle"].strip(), "variant": ""}
        )
        if not record["label"]:
            record["label"] = display_name(row["source_file"])
    return [by_id[key] for key in sorted(by_id)]


def display_name(source_file: str) -> str:
    """The human part of a Google Form upload name, or the stem if none."""
    stem = Path(str(source_file).replace("\\", "/")).stem
    if " - " in stem:
        return stem.split(" - ", 1)[1].strip()
    return stem.strip()


def loose_people(folder: Path, pool: str) -> list[dict]:
    """Group loose image files in ``folder`` by parsed person label."""
    if not folder.is_dir():
        return []
    grouped: dict[str, dict] = {}
    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        label, angles = parse_filename(path.stem)
        if not label:
            label = path.stem.strip()
        key = person_key(label)
        record = grouped.setdefault(
            key,
            {"person_key": key, "label": label, "pool": pool, "files": []},
        )
        # a filename with two angle words ("left right 2") is malformed
        angle = angles[0] if len(angles) == 1 else ""
        record["files"].append(
            {
                "path": str(path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "angle": angle,
                "variant": "ambiguous angles: " + "+".join(angles) if len(angles) > 1 else "",
            }
        )
    return list(grouped.values())


def issues_for(record: dict) -> list[str]:
    """Everything a human should look at before this person is imported.

    Only two things are genuinely a problem now:

    * a filename with two angle words in it, which cannot be interpreted
    * a required angle (Front / 3-4 Left / 3-4 Right) that is absent

    Two or three shots at the same angle are accepted: they are extra genuine
    pairs for that person, not an error.
    """
    notes: list[str] = []
    counts: dict[str, int] = defaultdict(int)
    for item in record["files"]:
        if item["variant"]:
            notes.append(item["variant"])
        if item["angle"]:
            counts[item["angle"]] += 1

    missing = [angle for angle in REQUIRED if angle not in counts]
    if not counts:
        notes.append("no angle in the filename")
    elif len(counts) < 2:
        notes.append("only one angle - cannot form a genuine pair")
    elif missing:
        notes.append("missing " + ", ".join(missing))
    return notes


def extras_for(record: dict) -> str:
    """Compact note of repeated angles, e.g. '3-4 Left x2'. Not an error."""
    counts: dict[str, int] = defaultdict(int)
    for item in record["files"]:
        if item["angle"]:
            counts[item["angle"]] += 1
    repeated = [f"{angle} x{count}" for angle, count in sorted(counts.items()) if count > 1]
    return "; ".join(repeated)


def build() -> list[dict]:
    people = imported_people()
    people += loose_people(RAW, "new")
    people += loose_people(DATA, "stray")

    # An imported participant's ID is already written into their filenames
    # (P017_left.jpg), so it is permanent. Assigning by roster position instead
    # would renumber everyone after a deleted participant, silently desyncing
    # every ID from the file it names - which is how a stale export once paired
    # one person's labels with another's face. Positional numbering is only used
    # to mint IDs for people who do not have one yet, and it continues after the
    # highest ID in use so a gap is never reused.
    used = {
        record["person_key"]
        for record in people
        if record["pool"] == "imported" and record["person_key"]
    }
    next_number = max((int(pid[1:]) for pid in used if pid[1:].isdigit()), default=0)

    for record in people:
        if record["pool"] == "imported" and record["person_key"]:
            record["id"] = record["person_key"]
        else:
            next_number += 1
            record["id"] = f"P{next_number:03d}"
        record["issues"] = issues_for(record)
        record["angles"] = sorted(
            {item["angle"] for item in record["files"] if item["angle"]}
        )
    return people


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=None,
                        help="write the roster to this CSV (contains names - keep private)")
    args = parser.parse_args()

    people = build()
    width = max((len(p["label"]) for p in people), default=10)
    width = min(max(width, 12), 34)

    print(f"{len(people)} people, {sum(len(p['files']) for p in people)} images")
    print("=" * (width + 48))
    print(f"{'#':>3}  {'person':<{width}}  {'imgs':>4}  {'angles':<28} status")
    print("-" * (width + 48))

    for order, record in enumerate(people, start=1):
        label = record["label"][:width]
        angles = ", ".join(record["angles"]) if record["angles"] else "-"
        if record["pool"] == "imported":
            flag = "imported"
        elif record["issues"]:
            flag = "CHECK"
        else:
            flag = "ready"
        print(f"{order:>3}  {label:<{width}}  {len(record['files']):>4}  {angles:<28} {flag}")

    print("-" * (width + 48))

    imported = sum(1 for p in people if p["pool"] == "imported")
    new = sum(1 for p in people if p["pool"] == "new")
    stray = sum(1 for p in people if p["pool"] == "stray")
    print(f"imported {imported} | new {new} | stray {stray} | total {len(people)}")

    complete = [
        p for p in people if all(a in p["angles"] for a in REQUIRED)
    ]
    print(f"complete (Front + 3-4 Left + 3-4 Right): {len(complete)} / {len(people)}")

    needing = [p for p in people if p["issues"]]
    if needing:
        print(f"\n{len(needing)} person(s) need a decision:")
        for record in needing:
            print(f"  {record['label']:<{width}}  " + "; ".join(record["issues"]))

    with_extras = [p for p in people if extras_for(p)]
    if with_extras:
        print(f"\n{len(with_extras)} person(s) have more than one shot at an angle (fine):")
        for record in with_extras:
            print(f"  {record['label']:<{width}}  {extras_for(record)}")

    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                ["order", "person_label", "pool", "images", "angles", "extra_shots", "files", "issues"]
            )
            for order, record in enumerate(people, start=1):
                writer.writerow(
                    [
                        order,
                        record["label"],
                        record["pool"],
                        len(record["files"]),
                        ";".join(record["angles"]),
                        extras_for(record),
                        ";".join(item["path"] for item in record["files"]),
                        "; ".join(record["issues"]),
                    ]
                )
        print(f"\nroster written to {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
