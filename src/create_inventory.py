import csv
from pathlib import Path


DATA_ROOT = Path("data/raw/extracted")
OUTPUT_FILE = Path("metadata/image_inventory.csv")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

image_paths = sorted(
    path
    for path in DATA_ROOT.rglob("*")
    if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
)

with OUTPUT_FILE.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=[
            "source_file",
            "participant_id",
            "angle",
            "ethnicity",
            "gender",
            "age_category",
            "skin_tone_category",
        ],
    )

    writer.writeheader()

    for image_path in image_paths:
        angle = image_path.parent.name.replace(" (File responses)", "")

        writer.writerow(
            {
                "source_file": str(image_path.relative_to(DATA_ROOT)),
                "participant_id": "",
                "angle": angle,
                "ethnicity": "",
                "gender": "",
                "age_category": "",
                "skin_tone_category": "",
            }
        )

print(f"Created inventory with {len(image_paths)} image rows.")
print(f"Saved to: {OUTPUT_FILE}")