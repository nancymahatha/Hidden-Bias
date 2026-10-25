import csv
import re
from pathlib import Path

import cv2
import numpy as np


DATA_ROOT = Path("data/raw/extracted")
METADATA_FILE = Path("metadata/image_inventory.csv")
MODEL_FILE = Path("models/face_detection_yunet_2023mar.onnx")
OUTPUT_ROOT = Path("data/processed/aligned")
REPORT_FILE = Path("metadata/preprocessing_report.csv")

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)

OUTPUT_SIZE = (112, 112)
MIN_CONFIDENCE = 0.80

# ArcFace-style five-point layout, using three points here:
# image-left eye, image-right eye, and nose.
TARGET_POINTS = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
    ],
    dtype=np.float32,
)

detector = cv2.FaceDetectorYN.create(
    str(MODEL_FILE),
    "",
    OUTPUT_SIZE,
    0.70,
    0.30,
    5000,
)

with METADATA_FILE.open(newline="", encoding="utf-8") as file:
    rows = list(csv.DictReader(file))

report_rows = []

for row_number, row in enumerate(rows, start=2):
    source_file = row["source_file"]
    participant_id = row["participant_id"].strip()
    angle = row["angle"].strip()

    image_path = DATA_ROOT / source_file
    image = cv2.imread(str(image_path))

    result = {
        "row_number": row_number,
        "participant_id": participant_id,
        "angle": angle,
        "source_file": source_file,
        "face_count": 0,
        "confidence": "",
        "brightness": "",
        "blur_score": "",
        "status": "review",
        "reason": "",
        "output_file": "",
    }

    if image is None:
        result["status"] = "invalid"
        result["reason"] = "image could_not_be_read"
        report_rows.append(result)
        continue

    height, width = image.shape[:2]
    detector.setInputSize((width, height))

    _, detections = detector.detect(image)

    if detections is None:
        result["reason"] = "no_face_detected"
        report_rows.append(result)
        continue

    result["face_count"] = len(detections)

    if len(detections) != 1:
        result["reason"] = "expected_one_face"
        report_rows.append(result)
        continue

    detection = detections[0]
    confidence = float(detection[4])
    result["confidence"] = round(confidence, 4)

    if confidence < MIN_CONFIDENCE:
        result["reason"] = "low_detector_confidence"
        report_rows.append(result)
        continue

    # YuNet landmark order:
    # right eye, left eye, nose, right mouth, left mouth.
    source_points = np.array(
        [
            [detection[5], detection[6]],
            [detection[7], detection[8]],
            [detection[9], detection[10]],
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

    grayscale = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
    brightness = float(grayscale.mean())
    blur_score = float(cv2.Laplacian(grayscale, cv2.CV_64F).var())

    result["brightness"] = round(brightness, 2)
    result["blur_score"] = round(blur_score, 2)

    safe_angle = re.sub(r"[^a-z0-9]+", "_", angle.casefold()).strip("_")
    output_name = f"{participant_id}_{safe_angle}_{row_number:03d}.jpg"
    output_path = OUTPUT_ROOT / output_name

    cv2.imwrite(str(output_path), aligned)

    result["status"] = "aligned"
    result["reason"] = "detected_and_aligned"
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
print(f"Aligned images: {aligned_count}")
print(f"Needs review: {review_count}")
print(f"Invalid images: {invalid_count}")
print(f"Saved aligned images to: {OUTPUT_ROOT}")
print(f"Saved report to: {REPORT_FILE}")