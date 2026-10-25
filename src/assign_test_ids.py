import csv
from pathlib import Path


METADATA_FILE = Path("metadata/image_inventory.csv")

with METADATA_FILE.open(newline="", encoding="utf-8") as file:
    rows = list(csv.DictReader(file))

fieldnames = rows[0].keys()
name_to_id = {}

for row in rows:
    source_file = Path(row["source_file"])
    filename_stem = source_file.stem

    if " - " in filename_stem:
        person_name = filename_stem.split(" - ", 1)[1].strip().casefold()
    else:
        person_name = filename_stem.casefold()

    if person_name not in name_to_id:
        name_to_id[person_name] = f"P{len(name_to_id) + 1:03d}"

    row["participant_id"] = name_to_id[person_name]

with METADATA_FILE.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

print(f"Assigned IDs to {len(name_to_id)} filename groups.")