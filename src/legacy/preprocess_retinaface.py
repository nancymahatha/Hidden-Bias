import csv
import re
from pathlib import Path

import cv2
import numpy as np
from retinaface import RetinaFace


DATA_ROOT = Path("data/raw/extracted")
METADATA_FILE = Path("metadata/image_inventory.csv")
OUTPUT_ROOT = Path("data/processed/retinaface_aligned")
REPORT_FILE = Path("metadata/retinaface_preprocessing_report.csv")

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)

OUTPUT_SIZE = (112, 112)
MIN_CONFIDENCE = 0.90

TARGET_POINTS = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)

with METADATA_FILE.open(newline="", encoding="utf-8") as file:
    rows = list(csv.DictReader(file))

report_rows = []

for row_number, row in enumerate(rows, start=2):
    source_file = row["source_file"]
    participant_id = row["participant_id"].strip()
    angle = row["angle"].strip()
    image_path = DATA_ROOT / source_file

    result = {
        "row_number": row_number,
        "participant_id": participant_id,
        "angle": angle,
        "source_file": source_file,
        "face_count": 0,
        "confidence": "",
        "status": "review",
        "reason": "",
        "output_file": "",
    }

    image = cv2.imread(str(image_path))

    if image is None:
        result["status"] = "invalid"
        result["reason"] = "image_could_not_be_read"
        report_rows.append(result)
        continue

    try:
        detections = RetinaFace.detect_faces(str(image_path))
    except Exception as error:
        result["reason"] = f"detector_error_{type(error).__name__}"
        report_rows.append(result)
        continue

    if not isinstance(detections, dict) or not detections:
        result["reason"] = "no_face_detected"
        report_rows.append(result)
        continue

    result["face_count"] = len(detections)

    if len(detections) != 1:
        result["reason"] = "expected_one_face"
        report_rows.append(result)
        continue

    face = next(iter(detections.values()))
    confidence = float(face["score"])
    result["confidence"] = round(confidence, 4)

    if confidence < MIN_CONFIDENCE:
        result["reason"] = "low_detector_confidence"
        report_rows.append(result)
        continue

    landmarks = face["landmarks"]

    source_points = np.array(
        [
            landmarks["right_eye"],
            landmarks["left_eye"],
            landmarks["nose"],
            landmarks["mouth_right"],
            landmarks["mouth_left"],
        ],
        dtype=np.float32,
    )

    transform, _ = cv2.estimateAffinePartial2D(
        source_points,
        TARGET_POINTS,
        method=cv2.LMEDS,
    )

    if transform is None:
        result["reason"] = "alignment_transform_failed"
        report_rows.append(result)
        continue

    aligned = cv2.warpAffine(image, transform, OUTPUT_SIZE)

    safe_angle = re.sub(r"[^a-z0-9]+", "_", angle.casefold()).strip("_")
    output_name = f"{participant_id}_{safe_angle}_{row_number:03d}.jpg"
    output_path = OUTPUT_ROOT / output_name

    cv2.imwrite(str(output_path), aligned)

    result["status"] = "aligned"
    result["reason"] = "retinaface_detected_and_aligned"
    result["output_file"] = str(output_path)

    report_rows.append(result)

with REPORT_FILE.open("w", newline="", encoding="utf-8") as file:
    fieldnames = list(report_rows[0].keys())
    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(report_rows)

aligned_count = sum(row["status"] == "aligned" for row in report_rows)
review_count = sum(row["status"] == "review" for row in report_rows)
invalid_count = sum(row["status"] == "invalid" for row in report_rows)

print(f"Images processed: {len(report_rows)}")
print(f"RetinaFace aligned images: {aligned_count}")
print(f"Needs review: {review_count}")
print(f"Invalid images: {invalid_count}")
print(f"Saved aligned images to: {OUTPUT_ROOT}")
print(f"Saved report to: {REPORT_FILE}")