import csv
from pathlib import Path

import cv2


DATA_ROOT = Path("data/raw/extracted")
METADATA_FILE = Path("metadata/image_inventory.csv")
OUTPUT_FILE = Path("metadata/quality_report.csv")

with METADATA_FILE.open(newline="", encoding="utf-8") as file:
    rows = list(csv.DictReader(file))

quality_rows = []

for row in rows:
    image_path = DATA_ROOT / row["source_file"]
    image = cv2.imread(str(image_path))

    if image is None:
        quality_rows.append(
            {
                "participant_id": row["participant_id"],
                "angle": row["angle"],
                "face_count": 0,
                "brightness": "",
                "blur_score": "",
                "status": "invalid",
            }
        )
        continue

    grayscale_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    face_detector = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    faces = face_detector.detectMultiScale(
        grayscale_image,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(60, 60),
    )

    brightness = float(grayscale_image.mean())
    blur_score = float(cv2.Laplacian(grayscale_image, cv2.CV_64F).var())

    quality_ok = (
        len(faces) == 1
        and 30 <= brightness <= 220
        and blur_score >= 50
    )

    quality_rows.append(
        {
            "participant_id": row["participant_id"],
            "angle": row["angle"],
            "face_count": len(faces),
            "brightness": round(brightness, 2),
            "blur_score": round(blur_score, 2),
            "status": "usable" if quality_ok else "review",
        }
    )

with OUTPUT_FILE.open("w", newline="", encoding="utf-8") as file:
    fieldnames = [
        "participant_id",
        "angle",
        "face_count",
        "brightness",
        "blur_score",
        "status",
    ]

    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(quality_rows)

usable_count = sum(row["status"] == "usable" for row in quality_rows)
review_count = sum(row["status"] == "review" for row in quality_rows)
invalid_count = sum(row["status"] == "invalid" for row in quality_rows)

print(f"Images checked: {len(quality_rows)}")
print(f"Usable by basic checks: {usable_count}")
print(f"Needs review: {review_count}")
print(f"Invalid: {invalid_count}")
print(f"Saved report to: {OUTPUT_FILE}")