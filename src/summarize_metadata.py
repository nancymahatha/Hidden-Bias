import csv
from collections import Counter, defaultdict
from pathlib import Path


METADATA_FILE = Path("metadata/image_inventory.csv")

with METADATA_FILE.open(newline="", encoding="utf-8") as file:
    rows = list(csv.DictReader(file))

images_by_participant = defaultdict(Counter)

for row in rows:
    participant_id = row["participant_id"].strip()
    angle = row["angle"].strip()

    if participant_id:
        images_by_participant[participant_id][angle] += 1

for participant_id in sorted(images_by_participant):
    total = sum(images_by_participant[participant_id].values())

    print(f"{participant_id}: {total} images")

    for angle, count in sorted(images_by_participant[participant_id].items()):
        print(f"  - {angle}: {count}")

    print()
    