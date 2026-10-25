import csv
from pathlib import Path

import cv2


ALIGNED_ROOT = Path("data/processed/retinaface_aligned")
REPORT_FILE = Path("metadata/aligned_quality_report.csv")

BRIGHTNESS_MIN = 30
BRIGHTNESS_MAX = 220
BLUR_MIN = 20

rows = []

for image_path in sorted(ALIGNED_ROOT.glob("*.jpg")):
    image = cv2.imread(str(image_path))

    if image is None:
        rows.append(
            {
                "aligned_file": image_path.name,
                "width": "",
                "height": "",
                "brightness": "",
                "blur_score": "",
                "status": "invalid",
                "reason": "image_could_not_be_read",
            }
        )
        continue

    height, width = image.shape[:2]
    grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    brightness = float(grayscale.mean())
    blur_score = float(cv2.Laplacian(grayscale, cv2.CV_64F).var())

    reasons = []

    if (width, height) != (112, 112):
        reasons.append("wrong_dimensions")

    if brightness < BRIGHTNESS_MIN or brightness > BRIGHTNESS_MAX:
        reasons.append("brightness_out_of_range")

    if blur_score < BLUR_MIN:
        reasons.append("possible_blur")

    rows.append(
        {
            "aligned_file": image_path.name,
            "width": width,
            "height": height,
            "brightness": round(brightness, 2),
            "blur_score": round(blur_score, 2),
            "status": "pass" if not reasons else "review",
            "reason": ";".join(reasons) if reasons else "basic_quality_ok",
        }
    )

with REPORT_FILE.open("w", newline="", encoding="utf-8") as file:
    fieldnames = list(rows[0].keys())
    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

print(f"Aligned images checked: {len(rows)}")
print(f"Passed basic quality checks: {sum(row['status'] == 'pass' for row in rows)}")
print(f"Needs quality review: {sum(row['status'] == 'review' for row in rows)}")
print(f"Saved report to: {REPORT_FILE}")