"""Canonical demographic schema, validation and join helpers.

This module is the single source of truth for participant metadata. Every
fairness stage imports from here so that the set of allowed category values,
the age-banding rule and the skin-tone grouping rule are defined exactly once.

Design rules that come straight from the project requirement:

1. Ethnicity is **self-reported only**. It must never be inferred from surname,
   facial appearance or any other indirect characteristic. ``self_reported`` is
   therefore a required field and ``validate_participants`` rejects any row that
   does not assert it.
2. Skin tone uses a *documented, consistent* categorisation. Two documented
   instruments are supported (Fitzpatrick I-VI and Monk 1-10); either one is
   mapped onto the analysis grouping ``light / medium / dark`` by a fixed,
   published rule - never by eyeballing.
3. Personal identity information stays separate from research identifiers: the
   schema holds only an anonymised ``participant_id`` (P001...), never a name.

Schema (``metadata/participants.csv``)
-------------------------------------
participant_id        P001, P002, ...                       required
ethnicity             Newar|Madheshi|Brahmin|Chettri|Tamang_Rai   required
gender                Female|Male|Other|Prefer not to say      required
age                   integer years, or blank                  one of age / age_category
age_category          young|adult|old                           derived from age if blank
skin_tone_fitzpatrick I|II|III|IV|V|VI                      one of fitzpatrick / monk
skin_tone_monk        1..10                                 one of fitzpatrick / monk
skin_tone_category    light|medium|dark                     derived if blank
consent               yes|no                                required, must be yes
self_reported         yes|no                                required, must be yes
session_date          YYYY-MM-DD                            optional
data_source           collected|DEMO_SYNTHETIC              required (guards demo labels)
notes                 free text                             optional
"""

from __future__ import annotations

import csv
import re
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
METADATA_DIR = PROJECT_ROOT / "metadata"
PARTICIPANTS_FILE = METADATA_DIR / "participants.csv"

ETHNIC_GROUPS = ("Newar", "Madheshi", "Brahmin", "Chettri", "Tamang_Rai")
GENDERS = ("Female", "Male", "Other", "Prefer not to say")
AGE_BANDS = ("young", "adult", "old")
FITZPATRICK_SCALE = ("I", "II", "III", "IV", "V", "VI")
MONK_SCALE = tuple(str(value) for value in range(1, 11))
SKIN_TONE_CATEGORIES = ("light", "medium", "dark")

#: Analysis attributes exposed to the fairness layer, in reporting order.
ATTRIBUTES = ("ethnicity", "gender", "age_category", "skin_tone_category")

#: Human-readable labels used in reports and figure titles.
ATTRIBUTE_LABELS = {
    "ethnicity": "Ethnicity",
    "gender": "Gender",
    "age_category": "Age band",
    "skin_tone_category": "Skin tone",
}

FIELDNAMES = (
    "participant_id",
    "ethnicity",
    "gender",
    "age",
    "age_category",
    "skin_tone_fitzpatrick",
    "skin_tone_monk",
    "skin_tone_category",
    "consent",
    "self_reported",
    "session_date",
    "data_source",
    "notes",
)

REQUIRED_FIELDS = ("participant_id", "ethnicity", "gender", "consent",
                   "self_reported", "data_source")

PARTICIPANT_ID_PATTERN = re.compile(r"^P\d{3,}$")

#: Fitzpatrick -> analysis grouping. I-II = light, III-IV = medium, V-VI = dark.
FITZPATRICK_TO_CATEGORY = {
    "I": "light",
    "II": "light",
    "III": "medium",
    "IV": "medium",
    "V": "dark",
    "VI": "dark",
}

#: Monk Skin Tone -> analysis grouping. 1-3 = light, 4-6 = medium, 7-10 = dark.
def monk_to_category(value: str) -> str:
    number = int(value)
    if 1 <= number <= 3:
        return "light"
    if 4 <= number <= 6:
        return "medium"
    return "dark"


class DemographicsError(RuntimeError):
    """Raised when demographic metadata is missing or unusable."""


def normalise_key(text: str) -> str:
    """Lower-case a column name and strip everything but letters/digits.

    Used for fuzzy matching of Google Form headers, which are usually full
    questions ("What is your ethnicity?").
    """
    return re.sub(r"[^a-z0-9]+", "", (text or "").lower())


def canonical_ethnicity(value: str) -> str:
    """Map a free-text ethnicity answer onto a canonical group, or return ''."""
    key = normalise_key(value)
    for group in ETHNIC_GROUPS:
        if normalise_key(group) == key:
            return group
    # Self-report variants, plus the spellings used in the collection filenames.
    aliases = {
        "newari": "Newar",
        "madhesi": "Madheshi",
        "madheshiya": "Madheshi",
        "madhesiya": "Madheshi",
        "brahmin": "Brahmin",
        "bahun": "Brahmin",
        "braman": "Brahmin",
        "khasarya": "Brahmin",
        "chhetri": "Chettri",
        "chetri": "Chettri",
        "kchettri": "Chettri",
        "tamang": "Tamang_Rai",
        "tamangrai": "Tamang_Rai",
        "rai": "Tamang_Rai",
    }
    return aliases.get(key, "")


def canonical_gender(value: str) -> str:
    key = normalise_key(value)
    mapping = {
        "female": "Female",
        "f": "Female",
        "woman": "Female",
        "male": "Male",
        "m": "Male",
        "man": "Male",
        "other": "Other",
        "nonbinary": "Other",
        "prefernottosay": "Prefer not to say",
        "prefernotsay": "Prefer not to say",
        "nottosay": "Prefer not to say",
    }
    return mapping.get(key, "")


def age_band(age: int) -> str:
    """Map a numeric age onto the documented age bands.

    The study now records three broad bands (young / adult / old) rather than
    five-year brackets, because the annotator assigns the band directly. The
    cutoffs below are only used when a numeric age is supplied instead; they
    are an assumption to confirm, not a published standard.
    """
    if age < 25:
        return "young"
    if age < 55:
        return "adult"
    return "old"


def skin_tone_category(fitzpatrick: str = "", monk: str = "") -> str:
    """Derive the analysis grouping from whichever instrument was recorded.

    Monk wins when both are present. It has ten levels against Fitzpatrick's
    six, and its extra resolution sits exactly where Fitzpatrick compresses -
    the darker end - so it is the better measurement of the same thing. Letting
    Fitzpatrick override it would throw that resolution away.
    """
    monk_value = (monk or "").strip()
    if monk_value.isdigit() and 1 <= int(monk_value) <= 10:
        return monk_to_category(monk_value)
    fitz = (fitzpatrick or "").strip().upper().replace("TYPE", "").strip()
    if fitz in FITZPATRICK_TO_CATEGORY:
        return FITZPATRICK_TO_CATEGORY[fitz]
    return ""


def skin_tone_conflict(fitzpatrick: str = "", monk: str = "") -> str:
    """Describe a disagreement between the two instruments, or return ''.

    Both being present is fine; both being present and pointing at different
    groupings means one of the two is wrong, and which one decides the analysis
    matters. Worth surfacing rather than silently resolving.
    """
    fitz = (fitzpatrick or "").strip().upper().replace("TYPE", "").strip()
    monk_value = (monk or "").strip()
    if fitz not in FITZPATRICK_TO_CATEGORY:
        return ""
    if not (monk_value.isdigit() and 1 <= int(monk_value) <= 10):
        return ""
    from_fitz = FITZPATRICK_TO_CATEGORY[fitz]
    from_monk = monk_to_category(monk_value)
    if from_fitz == from_monk:
        return ""
    return (
        f"Monk {monk_value} implies '{from_monk}' but Fitzpatrick {fitz} "
        f"implies '{from_fitz}'; using Monk"
    )


def is_demo(rows) -> bool:
    """True if any row is flagged as synthetic demo data."""
    return any(
        str(row.get("data_source", "")).strip().upper().startswith("DEMO")
        for row in rows
    )


def read_participants(path: Path = PARTICIPANTS_FILE):
    """Read participants.csv as a list of dicts (no validation)."""
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8-sig") as file:
        return [dict(row) for row in csv.DictReader(file)]


def validate_participants(rows, strict: bool = True):
    """Validate and normalise participant rows.

    Returns ``(clean_rows, issues)`` where ``issues`` is a list of dicts with
    ``participant_id``, ``field``, ``severity`` and ``message``. A row is
    dropped from ``clean_rows`` only for *fatal* issues; warnings keep the row.

    Raises ``DemographicsError`` when ``strict`` and any fatal issue exists.
    """
    clean_rows = []
    issues = []

    def add(pid, field, severity, message):
        issues.append(
            {
                "participant_id": pid,
                "field": field,
                "severity": severity,
                "message": message,
            }
        )

    seen_ids = Counter()

    for raw in rows:
        row = {key: (raw.get(key) or "").strip() for key in FIELDNAMES}
        pid = row["participant_id"].upper()
        row["participant_id"] = pid

        fatal = False

        for field in REQUIRED_FIELDS:
            if not row[field]:
                add(pid or "<blank>", field, "fatal", "required field is empty")
                fatal = True

        if pid and not PARTICIPANT_ID_PATTERN.match(pid):
            add(pid, "participant_id", "fatal", "must look like P001")
            fatal = True

        seen_ids[pid] += 1

        ethnicity = canonical_ethnicity(row["ethnicity"])
        if row["ethnicity"] and not ethnicity:
            add(
                pid,
                "ethnicity",
                "fatal",
                f"'{row['ethnicity']}' is not one of {', '.join(ETHNIC_GROUPS)}",
            )
            fatal = True
        row["ethnicity"] = ethnicity

        gender = canonical_gender(row["gender"])
        if row["gender"] and not gender:
            add(pid, "gender", "fatal", f"'{row['gender']}' is not an allowed category")
            fatal = True
        row["gender"] = gender

        age_text = row["age"]
        age_value = ""
        if age_text:
            digits = re.sub(r"[^0-9]", "", age_text)
            if digits:
                age_value = int(digits)
                if not 16 <= age_value <= 100:
                    add(pid, "age", "warning", f"implausible age {age_value}")
                elif age_value < 18:
                    add(
                        pid,
                        "age",
                        "warning",
                        "under 18: below the study's adult range, confirm consent covers it",
                    )
                row["age"] = str(age_value)
            else:
                add(pid, "age", "warning", f"could not parse age '{age_text}'")

        band = row["age_category"]
        if band and band not in AGE_BANDS:
            add(pid, "age_category", "warning", f"'{band}' is not a documented band")
            band = ""
        if not band and age_value:
            band = age_band(age_value)
        if not band and not age_value:
            add(pid, "age_category", "warning", "neither age nor age band recorded")
        row["age_category"] = band

        tone = skin_tone_category(
            row["skin_tone_fitzpatrick"], row["skin_tone_monk"]
        )
        conflict = skin_tone_conflict(
            row["skin_tone_fitzpatrick"], row["skin_tone_monk"]
        )
        if conflict:
            add(pid, "skin_tone_category", "warning", conflict)
        declared = row["skin_tone_category"].lower()
        if declared and declared not in SKIN_TONE_CATEGORIES:
            add(
                pid,
                "skin_tone_category",
                "warning",
                f"'{declared}' is not one of {', '.join(SKIN_TONE_CATEGORIES)}",
            )
            declared = ""
        if tone and declared and tone != declared:
            add(
                pid,
                "skin_tone_category",
                "warning",
                f"declared '{declared}' disagrees with instrument-derived '{tone}'",
            )
        row["skin_tone_category"] = tone or declared
        if not row["skin_tone_category"]:
            add(pid, "skin_tone_category", "warning", "skin tone not recorded")

        if row["consent"].lower() not in {"yes", "y", "true", "1"}:
            add(pid, "consent", "fatal", "consent is not recorded as given")
            fatal = True
        if row["self_reported"].lower() not in {"yes", "y", "true", "1"}:
            add(
                pid,
                "self_reported",
                "fatal",
                "demographics must be self-reported, not inferred",
            )
            fatal = True

        source = row["data_source"].upper()
        if source.startswith("DEMO"):
            row["data_source"] = "DEMO_SYNTHETIC"
        elif source:
            row["data_source"] = "collected"
        else:
            fatal = True

        if not fatal:
            clean_rows.append(row)

    for pid, count in seen_ids.items():
        if pid and count > 1:
            add(pid, "participant_id", "fatal", f"duplicate id ({count} rows)")

    if strict:
        fatal_issues = [issue for issue in issues if issue["severity"] == "fatal"]
        if fatal_issues:
            summary = "; ".join(
                f"{issue['participant_id']}.{issue['field']}: {issue['message']}"
                for issue in fatal_issues[:8]
            )
            raise DemographicsError(
                f"{len(fatal_issues)} fatal demographic issue(s): {summary}"
            )

    return clean_rows, issues


def load_participants(path: Path = PARTICIPANTS_FILE, strict: bool = True):
    """Read + validate participants.csv. Raises a helpful error if absent."""
    rows = read_participants(path)
    if not rows:
        raise DemographicsError(
            f"No demographic metadata found at {path}.\n"
            "Recover the Google Form export and run:\n"
            "  python src/merge_demographics.py --form <export.csv>\n"
            "Until then the demographic analyses (FR15-FR18) cannot run."
        )
    return validate_participants(rows, strict=strict)


def participant_index(rows) -> dict:
    """Map participant_id -> demographic row."""
    return {row["participant_id"]: row for row in rows}


def group_of(row, attribute: str) -> str:
    """Attribute value for a participant row, '' when unavailable."""
    if attribute not in ATTRIBUTES:
        raise ValueError(f"Unknown attribute '{attribute}'. Choose from {ATTRIBUTES}")
    return (row.get(attribute) or "").strip()


def group_counts(rows, attribute: str) -> Counter:
    return Counter(group_of(row, attribute) for row in rows if group_of(row, attribute))


def eligible_groups(rows, attribute: str, min_participants: int = 3):
    """Groups with at least ``min_participants`` participants.

    Returns ``(eligible, excluded)`` where ``excluded`` maps group -> reason.
    Small cells are never silently reported: they are excluded with a reason so
    the report can state exactly what was dropped and why.
    """
    counts = group_counts(rows, attribute)
    eligible, excluded = [], {}
    for group, count in sorted(counts.items()):
        if count >= min_participants:
            eligible.append(group)
        else:
            excluded[group] = f"only {count} participant(s) < {min_participants}"
    return eligible, excluded


def balance_table(rows):
    """Participants per attribute value - the FR2 group-balance report."""
    table = []
    for attribute in ATTRIBUTES:
        counts = group_counts(rows, attribute)
        total = sum(counts.values())
        for value, count in sorted(counts.items()):
            table.append(
                {
                    "attribute": attribute,
                    "value": value,
                    "participants": count,
                    "share": round(count / total, 4) if total else 0.0,
                }
            )
    return table


def attach_to_images(image_rows, participants, id_field="participant_id"):
    """Join demographics onto image-level rows (manifest or embeddings).

    Returns a new list of dicts with the demographic columns added, and raises
    if an image references a participant with no demographic record - that is a
    data integrity failure, not something to paper over.
    """
    index = participant_index(participants)
    missing = sorted(
        {row[id_field] for row in image_rows if row[id_field] not in index}
    )
    if missing:
        raise DemographicsError(
            "Images exist for participants with no demographic record: "
            + ", ".join(missing)
            + ". Populate participants.csv for every participant ID."
        )

    joined = []
    for row in image_rows:
        demographic = index[row[id_field]]
        enriched = dict(row)
        for attribute in ATTRIBUTES:
            enriched[attribute] = group_of(demographic, attribute)
        joined.append(enriched)
    return joined


def write_participants(rows, path: Path = PARTICIPANTS_FILE):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDNAMES, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in FIELDNAMES})
    return path
