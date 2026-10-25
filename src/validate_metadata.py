import csv
import re
from collections import Counter
from pathlib import Path


METADATA_FILE = Path("metadata/image_inventory.csv")
ID_PATTERN = re.compile(r"^P\d{3}$")

with METADATA_FILE.open(newline="", encoding="utf-8") as file:
    rows = list(csv.DictReader(file))

missing_ids = [
    row_number
    for row_number, row in enumerate(rows, start=2)
    if not row["participant_id"].strip()
]

invalid_ids = [
    row_number
    for row_number, row in enumerate(rows, start=2)
    if row["participant_id"].strip()
    and not ID_PATTERN.fullmatch(row["participant_id"].strip())
]

participant_counts = Counter(
    row["participant_id"].strip()
    for row in rows
    if row["participant_id"].strip()
)

print(f"Metadata rows: {len(rows)}")
print(f"Rows missing participant IDs: {len(missing_ids)}")
print(f"Rows with invalid participant IDs: {len(invalid_ids)}")
print(f"Unique participants: {len(participant_counts)}")
print()

if missing_ids:
    print("Fill participant IDs before continuing.")

if invalid_ids:
    print("Use the format P001, P002, P003, and so on.")

if not missing_ids and not invalid_ids:
    print("Metadata is ready for pair generation.")
    print("Images per participant:")

    for participant_id, count in sorted(participant_counts.items()):
        print(f"- {participant_id}: {count}")