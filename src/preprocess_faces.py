"""Detect one face per image and align it to the ArcFace 112x112 template.

Detection is SCRFD-10GF from the InsightFace `buffalo_l` pack (`det_10g.onnx`),
running on onnxruntime. Alignment is the standard 5-point similarity transform
(`insightface.utils.face_align.norm_crop`) onto the 112x112 ArcFace template,
which is the crop all three embedders in this study were trained on.

Why not the `retinaface` package
--------------------------------
The earlier version of this stage used the PyPI `retinaface` package, which
pulls in TensorFlow. That is a ~600 MB dependency used for exactly one job, and
its virtualenv is no longer functional. SCRFD is the detector InsightFace
actually ships and benchmarks, it handles profile views better - the two pilot
failures were both at an extreme angle - and it needs nothing beyond the
onnxruntime already required for ArcFace embeddings. One runtime, one
environment, one model download.

This is a deliberate, documented detector change, not a silent swap: the
`detector` column in the report records exactly which model produced each row.

What counts as a usable image
-----------------------------
Exactly one face, detected with confidence >= MIN_CONFIDENCE. Anything else is
recorded with a reason code and no crop is written:
    image_could_not_be_read   file is missing or not an image
    no_face_detected          nothing above the detector threshold
    expected_one_face         more than one person in frame
    low_detector_confidence   a face, but not confidently
    alignment_transform_failed  landmarks unusable

Usage
-----
    python src/preprocess_faces.py
    python src/preprocess_faces.py --dry-run
    python src/preprocess_faces.py --overwrite      # redo existing crops
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data" / "raw" / "extracted"
METADATA_FILE = PROJECT_ROOT / "metadata" / "image_inventory.csv"
OUTPUT_ROOT = PROJECT_ROOT / "data" / "processed" / "retinaface_aligned"
REPORT_FILE = PROJECT_ROOT / "metadata" / "face_preprocessing_report.csv"

OUTPUT_SIZE = 112
#: Detector-specific. SCRFD reports a lower score than the old RetinaFace
#: package for the same clean face (pilot median 0.85 vs 0.97), so the 0.90
#: inherited from that stage rejected 26 of 27 good detections. 0.70 is the
#: cut that keeps every genuine face in the pilot while still rejecting a
#: detection the model is unsure about.
MIN_CONFIDENCE = 0.70
DETECTOR = "scrfd_10g_buffalo_l"
DET_SIZE = (640, 640)


def safe_angle(angle: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", angle.casefold()).strip("_")


def load_detector():
    """Load SCRFD once. Imported lazily so --help stays fast."""
    from insightface.app import FaceAnalysis

    app = FaceAnalysis(
        name="buffalo_l",
        allowed_modules=["detection"],
        providers=["CPUExecutionProvider"],
    )
    app.prepare(ctx_id=-1, det_size=DET_SIZE)
    return app


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dry-run", action="store_true", help="list work without running")
    parser.add_argument(
        "--overwrite", action="store_true", help="re-crop images that already exist"
    )
    args = parser.parse_args()

    if not METADATA_FILE.exists():
        print(f"Inventory not found: {METADATA_FILE}")
        print("Run src/create_inventory.py and src/assign_test_ids.py first.")
        return 1

    with METADATA_FILE.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    missing_ids = [row["source_file"] for row in rows if not row["participant_id"].strip()]
    if missing_ids:
        print(f"{len(missing_ids)} inventory row(s) have no participant_id.")
        print("Run src/assign_test_ids.py first.")
        return 1

    if args.dry_run:
        print(f"Would process {len(rows)} image(s) with {DETECTOR}.")
        return 0

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    app = load_detector()

    from insightface.utils import face_align

    report_rows = []
    for row_number, row in enumerate(rows, start=2):
        participant_id = row["participant_id"].strip()
        angle = row["angle"].strip()
        image_path = DATA_ROOT / row["source_file"]

        result = {
            "row_number": row_number,
            "participant_id": participant_id,
            "angle": angle,
            "source_file": row["source_file"],
            "detector": DETECTOR,
            "face_count": 0,
            "confidence": "",
            "status": "review",
            "reason": "",
            "output_file": "",
        }

        output_name = f"{participant_id}_{safe_angle(angle)}_{row_number:03d}.jpg"
        output_path = OUTPUT_ROOT / output_name

        image = cv2.imread(str(image_path))
        if image is None:
            result["status"] = "invalid"
            result["reason"] = "image_could_not_be_read"
            report_rows.append(result)
            continue

        try:
            faces = app.get(image)
        except Exception as error:  # noqa: BLE001 - report, never abort the batch
            result["reason"] = f"detector_error_{type(error).__name__}"
            report_rows.append(result)
            continue

        result["face_count"] = len(faces)

        if not faces:
            result["reason"] = "no_face_detected"
            report_rows.append(result)
            continue

        if len(faces) > 1:
            result["reason"] = "expected_one_face"
            report_rows.append(result)
            continue

        face = faces[0]
        confidence = float(face.det_score)
        result["confidence"] = round(confidence, 4)

        if confidence < MIN_CONFIDENCE:
            result["reason"] = "low_detector_confidence"
            report_rows.append(result)
            continue

        if face.kps is None or len(face.kps) != 5:
            result["reason"] = "alignment_transform_failed"
            report_rows.append(result)
            continue

        aligned = face_align.norm_crop(image, landmark=face.kps, image_size=OUTPUT_SIZE)
        cv2.imwrite(str(output_path), aligned)

        result["status"] = "aligned"
        result["reason"] = "scrfd_detected_and_aligned"
        result["output_file"] = str(output_path)
        report_rows.append(result)

    with REPORT_FILE.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(report_rows[0].keys()))
        writer.writeheader()
        writer.writerows(report_rows)

    aligned = sum(row["status"] == "aligned" for row in report_rows)
    invalid = sum(row["status"] == "invalid" for row in report_rows)
    review = len(report_rows) - aligned - invalid

    print(f"Detector: {DETECTOR}   Template: {OUTPUT_SIZE}x{OUTPUT_SIZE}")
    print(f"Images processed : {len(report_rows)}")
    print(f"Aligned          : {aligned}")
    print(f"Needs review     : {review}")
    print(f"Unreadable       : {invalid}")

    if review:
        print()
        print("Not aligned - reason codes:")
        reasons = {}
        for row in report_rows:
            if row["status"] == "review":
                reasons[row["reason"]] = reasons.get(row["reason"], 0) + 1
        for reason, count in sorted(reasons.items(), key=lambda item: -item[1]):
            print(f"  {reason:<32} {count}")

    print()
    print(f"Report: {REPORT_FILE.relative_to(PROJECT_ROOT)}")
    print(f"Crops : {OUTPUT_ROOT.relative_to(PROJECT_ROOT)}")
    print()
    print("Next: python src/quality_check_aligned.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
