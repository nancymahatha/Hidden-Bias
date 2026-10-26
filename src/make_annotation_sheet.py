"""Build a dropdown-validated Excel sheet for hand-annotating demographics.

The demographic labels are self-reported and must be entered by a human. This
script produces the sheet to do that in: one row per participant, real Excel
dropdowns on every categorical field, and a "How to fill" sheet that states the
collection rules so the annotation is defensible later.

Why dropdowns rather than a bare CSV: a single typo ("Madhesi " or "madhesi"
or "Chhetri") makes a row fail validation, and the fix costs a round trip. The
dropdowns constrain the input to the documented categories at the point of
entry.

Output
------
metadata/participants_annotation.xlsx
    sheet "Participants"   one row per participant, P001..P050 by default
    sheet "How to fill"    the rules, including the skin-tone procedure
    sheet "Allowed values" the canonical category lists

Fill it in, then convert it to the pipeline's CSV with:

    python src/merge_demographics.py --form metadata/participants_annotation.xlsx

Usage
-----
    python src/make_annotation_sheet.py
    python src/make_annotation_sheet.py --ids P001-P050
    python src/make_annotation_sheet.py --from-data      # only IDs with images
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

from demographics import (
    AGE_BANDS,
    ETHNIC_GROUPS,
    FITZPATRICK_SCALE,
    GENDERS,
    METADATA_DIR,
    MONK_SCALE,
    SKIN_TONE_CATEGORIES,
)
from protocol import OPTIONAL_ANGLES, REQUIRED_ANGLES, TARGET_IMAGES_PER_PARTICIPANT

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
OUTPUT_FILE = METADATA_DIR / "participants_annotation.xlsx"

HEADER_FILL = PatternFill("solid", fgColor="1F3B57")
INFO_FILL = PatternFill("solid", fgColor="EFF3F7")
PRESENT_FILL = PatternFill("solid", fgColor="F7FBF3")
HEADER_FONT = Font(color="FFFFFF", bold=True, size=10)
BODY_FONT = Font(size=10)
THIN = Side(style="thin", color="C9D3DD")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)

#: (header, width, kind) - kind drives the dropdown or the number format.
COLUMNS = (
    ("participant_id", 15, "id"),
    ("images_in_dataset", 12, "info"),
    ("photo_front", 26, "info"),
    ("photo_34left", 26, "info"),
    ("photo_34right", 26, "info"),
    ("photo_top", 26, "info"),
    ("ethnicity", 16, "list:ethnicity"),
    ("gender", 20, "list:gender"),
    ("age", 8, "age"),
    ("age_category", 14, "list:age"),
    ("skin_tone_fitzpatrick", 20, "list:fitzpatrick"),
    ("skin_tone_monk", 17, "list:monk"),
    ("skin_tone_category", 19, "list:skintone"),
    ("consent", 11, "list:yesno"),
    ("self_reported", 15, "list:yesno"),
    ("session_date", 14, "date"),
    ("notes", 34, "text"),
)

LIST_SOURCES = {
    "ethnicity": ETHNIC_GROUPS,
    "gender": GENDERS,
    "age": AGE_BANDS,
    "fitzpatrick": FITZPATRICK_SCALE,
    "monk": MONK_SCALE,
    "skintone": SKIN_TONE_CATEGORIES,
    "yesno": ("yes", "no"),
}

PROMPTS = {
    "ethnicity": "Self-identified ethnicity. Must match one of the five study groups.",
    "gender": "As self-reported on the form.",
    "age": "Age in years. Leave blank if only a band was collected.",
    "age_category": "Leave blank to derive from age automatically.",
    "skin_tone_fitzpatrick": "Fitzpatrick I-VI, if this was the instrument used.",
    "skin_tone_monk": "Monk Skin Tone 1-10, if this was the instrument used.",
    "skin_tone_category": "Leave blank to derive from the instrument column.",
    "consent": "Written consent recorded? Must be yes to be analysed.",
    "self_reported": "Was this reported by the participant? Never infer.",
}


def existing_participants():
    """Participant IDs and image counts from the current embeddings."""
    images = {}
    for model in ("arcface", "adaface", "edgeface"):
        path = RESULTS_DIR / f"{model}_embeddings.npz"
        if not path.exists():
            continue
        data = np.load(path)
        names = data["participant_ids"].astype(str)
        angles = data["angles"].astype(str) if "angles" in data else None
        for index, participant in enumerate(names):
            record = images.setdefault(participant, {"count": 0, "angles": set()})
            record["count"] += 1
            if angles is not None:
                record["angles"].add(angles[index])
        break
    return images


def photos_by_participant():
    """Which photo sits at each angle for each participant.

    Reads the detection report rather than the inventory, so a photo that was
    collected but rejected shows up as rejected instead of looking usable. That
    distinction is the whole reason the report exists.
    """
    path = METADATA_DIR / "face_preprocessing_report.csv"
    photos: dict[str, dict[str, str]] = {}
    if not path.exists():
        return photos
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            participant = (row.get("participant_id") or "").strip()
            angle = (row.get("angle") or "").strip()
            if not participant or not angle:
                continue
            source = row.get("source_file") or ""
            stem = Path(str(source).replace("\\", "/")).stem
            label = stem.split(" - ", 1)[1] if " - " in stem else stem
            label = label.strip()[:24]
            if (row.get("status") or "") == "aligned":
                value = label
            else:
                reason = (row.get("reason") or "rejected").replace("_", " ")
                value = f"{label} (rejected: {reason})"
            photos.setdefault(participant, {})[angle] = value
    return photos


def ethnicity_from_inventory():
    """Ethnicity already recorded against each participant, if the folders carry it.

    Read from the inventory, which got it from a folder the collector named.
    It is pre-filled so nobody retypes it, but it is not taken on trust - the
    sheet says so, because the label has to be the participant's own answer.
    """
    path = METADATA_DIR / "image_inventory.csv"
    if not path.exists():
        return {}
    found = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            participant = (row.get("participant_id") or "").strip()
            ethnicity = (row.get("ethnicity") or "").strip()
            if participant and ethnicity and participant not in found:
                found[participant] = ethnicity
    return found


def parse_ids(spec):
    import re

    if "," in spec:
        return [part.strip().upper() for part in spec.split(",") if part.strip()]
    match = re.match(r"^(P?)(\d+)\s*-\s*(P?)(\d+)$", spec.strip(), re.IGNORECASE)
    if not match:
        raise SystemExit(f"Could not parse --ids '{spec}'. Try P001-P050.")
    prefix = match.group(1) or "P"
    start, end = int(match.group(2)), int(match.group(4))
    width = max(len(match.group(2)), 3)
    return [f"{prefix}{number:0{width}d}" for number in range(start, end + 1)]


def add_list_validation(sheet, column_letter, source, prompt, last_row):
    validation = DataValidation(
        type="list",
        formula1='"' + ",".join(source) + '"',
        allow_blank=True,
        showDropDown=False,  # openpyxl quirk: False actually SHOWS the dropdown
    )
    validation.errorTitle = "Not an allowed value"
    validation.error = (
        "Use one of: " + ", ".join(source) + ". See the 'Allowed values' sheet."
    )
    validation.promptTitle = "Allowed values"
    validation.prompt = prompt
    validation.showErrorMessage = True
    validation.showInputMessage = True
    sheet.add_data_validation(validation)
    validation.add(f"{column_letter}2:{column_letter}{last_row}")


def build_participants_sheet(workbook, ids, images, ethnicity=None, photos=None):
    ethnicity = ethnicity or {}
    photos = photos or {}
    sheet = workbook.active
    sheet.title = "Participants"

    angle_column = {
        "Front": "photo_front",
        "3-4 Left": "photo_34left",
        "3-4 Right": "photo_34right",
        "From Top": "photo_top",
    }

    for position, (header, width, _) in enumerate(COLUMNS, start=1):
        cell = sheet.cell(row=1, column=position, value=header)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(vertical="center", horizontal="center", wrap_text=True)
        sheet.column_dimensions[get_column_letter(position)].width = width
    sheet.row_dimensions[1].height = 30
    sheet.freeze_panes = "B2"

    last_row = len(ids) + 1
    for offset, participant in enumerate(ids):
        row = offset + 2
        record = images.get(participant, {"count": 0, "angles": set()})
        present = record["count"] > 0

        values = {
            "participant_id": participant,
            "images_in_dataset": record["count"],
            "ethnicity": ethnicity.get(participant, ""),
            "consent": "yes",
            "self_reported": "yes",
        }
        for angle, column in angle_column.items():
            values[column] = photos.get(participant, {}).get(angle, "\u2014")

        for position, (header, _, kind) in enumerate(COLUMNS, start=1):
            cell = sheet.cell(row=row, column=position, value=values.get(header, ""))
            cell.font = BODY_FONT
            cell.border = BORDER
            if present:
                cell.fill = PRESENT_FILL
            if kind in {"info", "id"}:
                cell.fill = INFO_FILL if not present else PRESENT_FILL
                cell.font = Font(size=10, italic=True, color="5B6B7B")

    for position, (header, _, kind) in enumerate(COLUMNS, start=1):
        letter = get_column_letter(position)
        if kind.startswith("list:"):
            add_list_validation(
                sheet,
                letter,
                LIST_SOURCES[kind.split(":", 1)[1]],
                PROMPTS.get(header, "Choose from the list."),
                last_row,
            )
        elif kind == "age":
            validation = DataValidation(
                type="whole", operator="between", formula1="16", formula2="100",
                allow_blank=True,
            )
            validation.errorTitle = "Implausible age"
            validation.error = "Age must be a whole number between 16 and 100."
            validation.showErrorMessage = True
            sheet.add_data_validation(validation)
            validation.add(f"{letter}2:{letter}{last_row}")
        elif kind == "date":
            sheet.column_dimensions[letter].width = 14

    sheet.auto_filter.ref = f"A1:{get_column_letter(len(COLUMNS))}{last_row}"
    return sheet


def build_instructions_sheet(workbook):
    sheet = workbook.create_sheet("How to fill")
    sheet.column_dimensions["A"].width = 4
    sheet.column_dimensions["B"].width = 108

    lines = [
        ("h", "How to fill the participants sheet"),
        ("", ""),
        ("p", "One row per participant. Only rows with images_in_dataset > 0 are needed "
              "for the current dataset; the rest are reserved for later collection."),
        ("", ""),
        ("p", f"Each participant contributes {TARGET_IMAGES_PER_PARTICIPANT} required images: "
              + ", ".join(REQUIRED_ANGLES) + "."),
        ("p", "The " + ", ".join(OPTIONAL_ANGLES) + " angle is optional. Collect it when it "
              "can be captured cleanly - it is the only condition that produces genuinely "
              "hard matches, so without it every model scores close to perfect and the "
              "fairness comparison has nothing to measure. A participant without it is "
              "still complete."),
        ("p", "The images_in_dataset and photo_* columns are filled in "
              "automatically from the pipeline. Do not type in them; they show which "
              "photo sits at each angle, or that it was rejected and why."),
        ("p", "A dash means no photo was collected at that angle. A name in brackets "
              "means a photo exists but the detector rejected it - check that shot "
              "before deciding the participant is complete."),
        ("", ""),
        ("h2", "1. Ethnicity must be self-reported"),
        ("p", "Record what the participant said. Never infer ethnicity from a surname, "
              "from appearance, or from any other indirect cue - the project requirement "
              "forbids it, and an inferred label invalidates the fairness comparison."),
        ("p", "Only these five groups are in scope: " + ", ".join(ETHNIC_GROUPS) + "."),
        ("p", "If the ethnicity column is already filled in, it came from the folder the "
              "photos were collected into. Check that it matches what the participant "
              "actually said - the folder records a person's answer, it is not a guess "
              "from their name or their face."),
        ("p", "If a participant identifies with a group outside these five, they are "
              "outside the study scope - do not force them into the nearest category."),
        ("", ""),
        ("h2", "2. Skin tone needs one documented instrument"),
        ("p", "Use ONE instrument consistently for the whole dataset, and record it in the "
              "matching column:"),
        ("p", "    skin_tone_fitzpatrick  - Fitzpatrick I to VI"),
        ("p", "    skin_tone_monk         - Monk Skin Tone 1 to 10"),
        ("p", "Fitzpatrick was designed to describe sunburn response, not skin colour, and "
              "compresses darker tones. The Monk Skin Tone scale (Ellis Monk, 2021) is the "
              "better choice for a fairness audit because it spreads the darker end. If you "
              "are still choosing, prefer Monk."),
        ("p", "Leave skin_tone_category blank. It is derived from the instrument column by a "
              "fixed rule (Fitzpatrick I-II / III-IV / V-VI and Monk 1-3 / 4-6 / 7-10 "
              "map to light / medium / dark), so the grouping is reproducible."),
        ("", ""),
        ("h2", "3. Age"),
        ("p", "Enter age in years if you collected it. age_category is derived "
              "automatically. If you only collected a band, put it directly in "
              "age_category and leave age blank."),
        ("", ""),
        ("h2", "4. Consent and self-report"),
        ("p", "Both are pre-filled with 'yes'. Change them only if that is the truth: a row "
              "with consent = no is excluded from analysis, and self_reported = no means the "
              "label was not given by the participant."),
        ("", ""),
        ("h2", "5. Turning the sheet into pipeline metadata"),
        ("p", "Save the workbook, then run:"),
        ("p", "    python src/merge_demographics.py --form metadata/participants_annotation.xlsx"),
        ("p", "It validates every row, writes metadata/participants.csv, and prints the "
              "group-balance table. Fix anything it flags and re-run; it never guesses."),
        ("", ""),
        ("h2", "6. Why the group balance matters"),
        ("p", "The audit compares groups, so each group needs enough participants and enough "
              "genuine pairs to estimate anything. With 5 images per person a group of 10 "
              "gives 100 genuine pairs; a group of 4 gives 40 and the interval will be wide. "
              "Aim for roughly equal groups and note any imbalance in the report."),
    ]

    row = 1
    for kind, text in lines:
        cell = sheet.cell(row=row, column=2, value=text)
        if kind == "h":
            cell.font = Font(size=15, bold=True, color="1F3B57")
        elif kind == "h2":
            cell.font = Font(size=11, bold=True, color="1F3B57")
        else:
            cell.font = Font(size=10, color="24313D")
            cell.alignment = Alignment(wrap_text=True, vertical="top")
        row += 1

    return sheet


def build_values_sheet(workbook):
    sheet = workbook.create_sheet("Allowed values")
    sheet.column_dimensions["A"].width = 26
    sheet.column_dimensions["B"].width = 62

    header = ("column", "allowed values")
    for position, value in enumerate(header, start=1):
        cell = sheet.cell(row=1, column=position, value=value)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT

    rows = [
        ("ethnicity", ", ".join(ETHNIC_GROUPS)),
        ("gender", ", ".join(GENDERS)),
        ("age", "whole number 16-100, or blank"),
        ("age_category", ", ".join(AGE_BANDS) + "  (derived if blank)"),
        ("skin_tone_fitzpatrick", ", ".join(FITZPATRICK_SCALE)),
        ("skin_tone_monk", ", ".join(MONK_SCALE)),
        ("skin_tone_category", ", ".join(SKIN_TONE_CATEGORIES) + "  (derived if blank)"),
        ("consent", "yes, no"),
        ("self_reported", "yes, no"),
        ("session_date", "YYYY-MM-DD"),
        ("notes", "free text"),
    ]
    for offset, (column, values) in enumerate(rows, start=2):
        sheet.cell(row=offset, column=1, value=column).font = Font(size=10, bold=True)
        cell = sheet.cell(row=offset, column=2, value=values)
        cell.font = Font(size=10)
        cell.alignment = Alignment(wrap_text=True)
    return sheet


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--ids", default="P001-P050")
    parser.add_argument(
        "--from-data",
        action="store_true",
        help="only include participant IDs that already have embeddings",
    )
    parser.add_argument("--out", type=Path, default=OUTPUT_FILE)
    args = parser.parse_args()

    images = existing_participants()
    ethnicity = ethnicity_from_inventory()
    photos = photos_by_participant()

    if args.from_data:
        ids = sorted(images)
        if not ids:
            raise SystemExit("No embeddings found - run extract_embeddings.py first.")
    else:
        ids = parse_ids(args.ids)
        # Never drop a participant that exists in the data but falls outside --ids.
        extra = sorted(set(images) - set(ids))
        if extra:
            ids.extend(extra)
            print(f"Added {len(extra)} participant(s) found in the data: {', '.join(extra)}")

    workbook = Workbook()
    build_participants_sheet(workbook, ids, images, ethnicity, photos)
    build_instructions_sheet(workbook)
    build_values_sheet(workbook)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(args.out)

    present = sum(1 for participant in ids if images.get(participant, {}).get("count", 0))
    prefilled = sum(1 for participant in ids if ethnicity.get(participant))
    print(f"Annotation sheet: {args.out}")
    print(f"  rows                : {len(ids)}")
    print(f"  with images in data : {present}")
    print(f"  ethnicity pre-filled: {prefilled} (from the collection folders)")
    print(f"  sheets              : Participants, How to fill, Allowed values")
    print()
    print("Fill the Participants sheet, save, then run:")
    print(f"  python src/merge_demographics.py --form {args.out}")


if __name__ == "__main__":
    main()
