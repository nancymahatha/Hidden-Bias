"""Merge a Google Form demographic export into ``metadata/participants.csv``.

The collection was form-based, so the raw demographic answers live in a Google
Sheets/CSV export rather than on disk next to the images. This script is the
bridge: it maps messy form headers onto the canonical schema in
``src/demographics.py``, validates every row, and writes the single metadata
file that the whole fairness layer reads.

Typical use
-----------
    # 1. See what the form columns look like (no writes):
    python src/merge_demographics.py --form responses.csv --dry-run

    # 2. Do the merge:
    python src/merge_demographics.py --form responses.csv

    # 3. Re-validate at any time:
    python src/merge_demographics.py --check

    # 4. Get a blank sheet to fill by hand instead:
    python src/merge_demographics.py --template --ids P001-P050

Column matching is fuzzy, so "What is your ethnicity?" and "ethnicity" both
land on the same field. Unmatched columns are reported, never guessed.

Ethnicity is *never* inferred. If the form has no ethnicity column the merge
fails rather than deriving it from a surname.
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

from demographics import (
    FIELDNAMES,
    METADATA_DIR,
    PARTICIPANTS_FILE,
    DemographicsError,
    balance_table,
    load_participants,
    normalise_key,
    read_participants,
    validate_participants,
    write_participants,
)

#: Header keyword -> canonical field, checked in order (most specific first).
#: Keywords shorter than 4 characters only match a whole normalised header, so
#: "age" cannot accidentally swallow "language" or "average".
COLUMN_RULES = (
    ("participant_id", ("participantid", "participantno", "pid", "subjectid",
                        "testid", "respondentid", "code", "participant")),
    ("age_category", ("agecategory", "agegroup", "ageband", "agerange")),
    ("skin_tone_fitzpatrick", ("fitzpatrick", "skintypefitz", "skintonefitz")),
    ("skin_tone_monk", ("monk", "monkskintone", "skintonemonk")),
    ("skin_tone_category", ("skintone", "skincolour", "skincolor", "complexion")),
    ("self_reported", ("selfreport", "selfdeclared", "selfidentified")),
    ("session_date", ("sessiondate", "collectiondate", "dateofcollection", "date")),
    ("consent", ("consent", "agreetoparticipate", "informedconsent")),
    ("ethnicity", ("ethnicity", "ethnicgroup", "ethnic", "caste", "jaat")),
    ("gender", ("gender", "sex")),
    ("age", ("age", "ageyears", "yourage", "howold", "old", "yearsold")),
    ("notes", ("anythingelse", "othercomments", "notes", "comment", "remarks",
               "additional")),
)

MIN_PARTICIPANTS_PER_GROUP = 3


def map_columns(headers):
    """Map canonical field -> actual header string, using keyword rules."""
    mapping = {}
    used_headers = set()

    for field, keywords in COLUMN_RULES:
        for header in headers:
            if header in used_headers:
                continue
            key = normalise_key(header)
            if not key:
                continue
            # Exact keyword match first, then "contains" - both guarded so that
            # "age" does not swallow "age category" (handled by rule order).
            if key in keywords or any(
                keyword in key for keyword in keywords if len(keyword) > 3
            ):
                mapping[field] = header
                used_headers.add(header)
                break

    return mapping, [header for header in headers if header not in used_headers]


def parse_id_range(spec: str):
    """Parse 'P001-P050' (or a comma list) into participant IDs."""
    if "," in spec:
        return [part.strip().upper() for part in spec.split(",") if part.strip()]
    match = re.match(r"^(P?)(\d+)\s*-\s*(P?)(\d+)$", spec.strip(), re.IGNORECASE)
    if not match:
        raise SystemExit(f"Could not parse --ids '{spec}'. Try P001-P050.")
    prefix = match.group(1) or "P"
    start, end = int(match.group(2)), int(match.group(4))
    if end < start:
        raise SystemExit("--ids end must be >= start")
    width = max(len(match.group(2)), 3)
    return [f"{prefix}{number:0{width}d}" for number in range(start, end + 1)]


def write_template(ids):
    path = METADATA_DIR / "participants_template.csv"
    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDNAMES)
        writer.writeheader()
        for pid in ids:
            row = {key: "" for key in FIELDNAMES}
            row["participant_id"] = pid
            row["consent"] = "yes"
            row["self_reported"] = "yes"
            row["data_source"] = "collected"
            writer.writerow(row)
    print(f"Template written: {path}  ({len(ids)} rows)")
    print("Fill ethnicity / gender / age / skin tone, then copy it to")
    print(f"  {PARTICIPANTS_FILE.name}  (or pass it with --form).")
    return path


def read_form(path: Path):
    """Read a CSV export or a hand-filled .xlsx annotation sheet."""
    if path.suffix.lower() in {".xlsx", ".xlsm"}:
        try:
            from openpyxl import load_workbook
        except ImportError as error:
            raise SystemExit(
                "Reading .xlsx needs openpyxl: python -m pip install openpyxl"
            ) from error

        workbook = load_workbook(path, data_only=True, read_only=True)
        sheet = (
            workbook["Participants"]
            if "Participants" in workbook.sheetnames
            else workbook.worksheets[0]
        )
        rows = list(sheet.iter_rows(values_only=True))
        if not rows:
            return [], []
        headers = [str(value).strip() if value is not None else "" for value in rows[0]]
        records = []
        for values in rows[1:]:
            record = {}
            for index, header in enumerate(headers):
                if not header:
                    continue
                value = values[index] if index < len(values) else None
                record[header] = "" if value is None else str(value).strip()
            records.append(record)
        return headers, records

    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        return reader.fieldnames or [], list(reader)


def is_blank_row(row):
    """True when a row carries an ID but no demographic content at all.

    Reserved rows in the annotation sheet (P010..P050 before those participants
    are recruited) must not be treated as invalid records. The fields that the
    sheet pre-fills - consent, self_reported, data_source - are ignored here,
    because they say nothing about whether a row has actually been annotated.
    """
    return not any(
        str(row.get(field, "")).strip()
        for field in FIELDNAMES
        if field not in {"participant_id", "data_source", "consent", "self_reported"}
    )


def build_rows(form_rows, mapping, unmatched, accept_row_order, assume_consent):
    """Convert form rows into canonical participant rows."""
    rows = []
    warnings = []
    blank_rows = 0

    has_id = "participant_id" in mapping
    if not has_id and not accept_row_order:
        raise SystemExit(
            "The form export has no participant-ID column, and matching rows to\n"
            "P001.. by order alone is unsafe. Either add the ID column, or pass\n"
            "--accept-row-order if you have verified the row order against the\n"
            "collection sheet."
        )

    for position, raw in enumerate(form_rows, start=1):
        row = {key: "" for key in FIELDNAMES}

        if has_id:
            row["participant_id"] = (raw.get(mapping["participant_id"]) or "").strip()
        else:
            row["participant_id"] = f"P{position:03d}"
            warnings.append(
                {
                    "participant_id": row["participant_id"],
                    "field": "participant_id",
                    "severity": "warning",
                    "message": "assigned from row order - verify against collection sheet",
                }
            )

        for field, header in mapping.items():
            if field == "participant_id":
                continue
            row[field] = (raw.get(header) or "").strip()

        row["data_source"] = "collected"
        # A Google Form response is by construction the participant's own
        # answer, so self-report is asserted when no such column exists. A
        # hand-filled annotation sheet carries its own column and that wins.
        if "self_reported" not in mapping:
            row["self_reported"] = "yes"
        if "consent" not in mapping:
            if not assume_consent:
                raise SystemExit(
                    "No consent column found in the form export. Consent must be\n"
                    "recorded before analysis. Add the column, or pass\n"
                    "--assume-consent if consent was captured on the paper/online\n"
                    "consent form (the report will note this)."
                )
            row["consent"] = "yes"
            warnings.append(
                {
                    "participant_id": row["participant_id"],
                    "field": "consent",
                    "severity": "warning",
                    "message": "consent assumed from separate consent form",
                }
            )

        if is_blank_row(row):
            blank_rows += 1
            continue

        rows.append(row)

    if blank_rows:
        warnings.append(
            {
                "participant_id": "<form>",
                "field": "<blank>",
                "severity": "info",
                "message": f"{blank_rows} reserved row(s) had no demographic content and "
                           "were skipped (not treated as errors)",
            }
        )

    if unmatched:
        warnings.append(
            {
                "participant_id": "<form>",
                "field": "<unmatched>",
                "severity": "info",
                "message": "ignored columns: " + ", ".join(unmatched),
            }
        )

    return rows, warnings


def deduplicate(rows):
    """Keep the last submission per participant, reporting the duplicates."""
    by_id = {}
    duplicates = []
    for row in rows:
        pid = row["participant_id"].upper()
        if pid in by_id:
            duplicates.append(pid)
        by_id[pid] = row
    return list(by_id.values()), sorted(set(duplicates))


def write_report(issues, path):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=["participant_id", "field", "severity", "message"]
        )
        writer.writeheader()
        writer.writerows(issues)


def print_balance(rows):
    print()
    print("Group balance")
    print("-" * 58)
    for item in balance_table(rows):
        flag = "" if item["participants"] >= MIN_PARTICIPANTS_PER_GROUP else "  <- too small"
        print(
            f"  {item['attribute']:<20} {item['value']:<20} "
            f"{item['participants']:>3}{flag}"
        )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--form", type=Path, help="Google Form CSV export")
    parser.add_argument(
        "--out", type=Path, default=PARTICIPANTS_FILE, help="output participants.csv"
    )
    parser.add_argument("--dry-run", action="store_true", help="validate without writing")
    parser.add_argument("--check", action="store_true", help="validate existing file")
    parser.add_argument("--template", action="store_true", help="write a blank template")
    parser.add_argument("--ids", default="P001-P050", help="IDs for --template")
    parser.add_argument("--accept-row-order", action="store_true")
    parser.add_argument("--assume-consent", action="store_true")
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="write the usable rows even if some participants fail validation",
    )
    parser.add_argument(
        "--min-participants-per-group",
        type=int,
        default=MIN_PARTICIPANTS_PER_GROUP,
    )
    args = parser.parse_args()

    if args.template:
        write_template(parse_id_range(args.ids))
        return

    if args.check or not args.form:
        rows = read_participants(args.out)
        if not rows:
            raise SystemExit(f"No rows found in {args.out}")
        clean, issues = validate_participants(rows, strict=False)
        report_path = METADATA_DIR / "demographics_validation_report.csv"
        write_report(issues, report_path)
        fatal = [issue for issue in issues if issue["severity"] == "fatal"]
        print(f"Checked {len(rows)} row(s) in {args.out}")
        print(f"  usable rows : {len(clean)}")
        print(f"  fatal       : {len(fatal)}")
        print(f"  warnings    : {len(issues) - len(fatal)}")
        print(f"  report      : {report_path}")
        if clean:
            print_balance(clean)
        if fatal:
            raise SystemExit(1)
        return

    headers, form_rows = read_form(args.form)

    if not form_rows:
        raise SystemExit(f"{args.form} has no data rows")

    mapping, unmatched = map_columns(headers)
    print(f"Form: {args.form}")
    print(f"  rows           : {len(form_rows)}")
    print(f"  matched columns: {len(mapping)}")
    for field, header in mapping.items():
        print(f"    {field:<24} <- '{header}'")
    if unmatched:
        print(f"  ignored columns: {', '.join(unmatched)}")

    if "ethnicity" not in mapping:
        raise SystemExit(
            "No ethnicity column matched. Ethnicity must be self-reported and is\n"
            "never inferred from a name - add the column to the export."
        )

    rows, warnings = build_rows(
        form_rows, mapping, unmatched, args.accept_row_order, args.assume_consent
    )
    rows, duplicates = deduplicate(rows)
    if duplicates:
        print(f"  duplicate submissions kept-last: {', '.join(duplicates)}")

    clean, issues = validate_participants(rows, strict=False)
    issues = warnings + issues
    report_path = METADATA_DIR / "demographics_validation_report.csv"
    write_report(issues, report_path)

    fatal = [issue for issue in issues if issue["severity"] == "fatal"]
    print()
    print(f"Validated: {len(clean)} usable / {len(rows)} rows, "
          f"{len(fatal)} fatal, {len(issues) - len(fatal)} other")
    if fatal:
        for issue in fatal[:15]:
            print(f"  FATAL {issue['participant_id']}.{issue['field']}: {issue['message']}")

    if clean:
        print_balance(clean)

    if args.dry_run:
        print()
        print("Dry run - nothing written.")
        return

    if fatal and not args.allow_partial:
        raise SystemExit(
            f"Refusing to write {args.out.name} while {len(fatal)} participant(s) "
            "fail validation.\n"
            f"See {report_path}\n"
            "Fix the source rows, or pass --allow-partial to write the "
            f"{len(clean)} valid rows and exclude the rest."
        )

    if fatal:
        print()
        print(
            f"--allow-partial: writing {len(clean)} valid rows; "
            f"{len(fatal)} issue(s) excluded - these participants will have no "
            "demographics and must not enter the fairness analysis."
        )

    write_participants(clean, args.out)
    print()
    print(f"Wrote {len(clean)} participants -> {args.out}")
    print(f"Validation report -> {report_path}")


if __name__ == "__main__":
    try:
        main()
    except DemographicsError as error:
        raise SystemExit(f"Demographics error: {error}")
