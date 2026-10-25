import csv
from pathlib import Path


PREPROCESSING_REPORT = Path(
    "metadata/retinaface_preprocessing_report.csv"
)
QUALITY_REPORT = Path(
    "metadata/aligned_quality_report.csv"
)
OUTPUT_FILE = Path(
    "metadata/eligible_aligned_images.csv"
)

with PREPROCESSING_REPORT.open(newline="", encoding="utf-8") as file:
    preprocessing_rows = list(csv.DictReader(file))

with QUALITY_REPORT.open(newline="", encoding="utf-8") as file:
    quality_rows = list(csv.DictReader(file))

quality_by_filename = {
    row["aligned_file"]: row
    for row in quality_rows
}

eligible_rows = []

for row in preprocessing_rows:
    if row["status"] != "aligned":
        continue

    aligned_file = Path(row["output_file"]).name
    quality = quality_by_filename.get(aligned_file)

    if quality is None or quality["status"] != "pass":
        continue

    eligible_rows.append(
        {
            "participant_id": row["participant_id"],
            "angle": row["angle"],
            "aligned_file": aligned_file,
            "detector_confidence": row["confidence"],
            "brightness": quality["brightness"],
            "blur_score": quality["blur_score"],
        }
    )

with OUTPUT_FILE.open("w", newline="", encoding="utf-8") as file:
    fieldnames = list(eligible_rows[0].keys())
    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(eligible_rows)

print(f"Eligible aligned images: {len(eligible_rows)}")
print(f"Saved manifest to: {OUTPUT_FILE}")