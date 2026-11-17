"""Render a review page for every image that failed detection or alignment.

Reads the preprocessing report, the eligible-image manifest and the participant
roster, then writes a single self-contained HTML file with one card per rejected
image: the source photo, the participant's demographics, which angle is missing,
why it failed, and what to do about it.

Usage
-----
    python src/build_rejected_html.py
    python src/build_rejected_html.py --output REJECTED_IMAGES.html
"""

from __future__ import annotations

import argparse
import csv
import html
from collections import defaultdict
from pathlib import Path
from urllib.parse import quote

PROJECT_ROOT = Path(__file__).resolve().parent.parent
METADATA = PROJECT_ROOT / "metadata"
DATA_ROOT = PROJECT_ROOT / "data" / "raw" / "extracted"
REQUIRED_ANGLES = ("Front", "3-4 Left", "3-4 Right")

REASONS = {
    "expected_one_face": (
        "More than one face in the frame",
        "The detector found several faces. Retake with only ONE person in frame, "
        "and check nobody is visible behind the participant.",
    ),
    "no_face_detected": (
        "No face found at all",
        "The detector could not find a face. Retake with brighter, even lighting, "
        "hold the camera steady, and make sure the whole face is inside the frame.",
    ),
    "low_detector_confidence": (
        "Detector confidence too low",
        "A face was found but the detector was not confident enough (needs 0.70). "
        "Retake with better light and turn the face slightly more toward the camera.",
    ),
    "alignment_transform_failed": (
        "Landmarks unusable",
        "The five facial landmarks could not be aligned. Retake facing the camera "
        "squarely with both eyes clearly visible.",
    ),
    "image_could_not_be_read": (
        "File could not be read",
        "The file is missing or corrupt. Re-export the photo as JPEG and try again.",
    ),
}


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="REJECTED_IMAGES.html")
    args = parser.parse_args()

    report = read_csv(METADATA / "face_preprocessing_report.csv")
    eligible = read_csv(METADATA / "eligible_aligned_images.csv")
    participants = {r["participant_id"]: r for r in read_csv(METADATA / "participants.csv")}

    present: dict[str, set[str]] = defaultdict(set)
    for row in eligible:
        present[row["participant_id"]].add(row["angle"])

    cards: list[str] = []
    for row in report:
        if row.get("status") == "aligned":
            continue
        pid = row["participant_id"]
        angle = row["angle"]
        # Only report a gap that still matters: the participant is missing this angle.
        if angle in present.get(pid, set()):
            continue
        demo = participants.get(pid, {})
        title, advice = REASONS.get(row.get("reason", ""), ("Failed", "Retake the photo."))
        source = DATA_ROOT / row["source_file"].strip()
        src = quote(str(source.relative_to(PROJECT_ROOT)).replace("\\", "/"))
        confidence = (row.get("confidence") or "").strip()
        conf_line = f"Confidence: {float(confidence):.3f} (need 0.70)" if confidence else "No confidence recorded"
        cards.append(
            f"""
    <div class="card">
      <img src="{html.escape(src)}" alt="{pid} {angle}" loading="lazy">
      <div class="body">
        <div class="row"><span class="pid">{pid}</span>
          <span class="demos">{html.escape(demo.get('ethnicity','?'))} &middot; {html.escape(demo.get('gender','?'))} &middot; {html.escape(demo.get('age_category','?'))}</span>
        </div>
        <div class="angle">Missing angle: <strong>{html.escape(angle)}</strong></div>
        <div class="fail"><strong>{html.escape(title)}</strong><br><span class="conf">{html.escape(conf_line)}</span></div>
        <div class="fix">{html.escape(advice)}</div>
        <div class="file">{html.escape(row['source_file'])}</div>
      </div>
    </div>"""
        )

    with_counts = sum(1 for pid in present if len(present[pid]) >= 3)
    total_missing = sum(1 for pid in present for a in REQUIRED_ANGLES if a not in present[pid])

    document = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Images needing replacement</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ font-family: 'Segoe UI', system-ui, sans-serif; background: #f5f7fa;
         margin: 0; padding: 28px; color: #1a1a2e; }}
  h1 {{ margin: 0 0 6px; font-size: 22px; }}
  .sub {{ color: #5f6b7a; font-size: 14px; margin-bottom: 6px; }}
  .stats {{ display: flex; gap: 10px; flex-wrap: wrap; margin: 18px 0 26px; }}
  .stat {{ background: #fff; border-radius: 10px; padding: 12px 18px;
           box-shadow: 0 1px 4px rgba(0,0,0,.06); }}
  .stat b {{ display: block; font-size: 22px; }}
  .stat span {{ font-size: 12px; color: #6b7684; text-transform: uppercase; letter-spacing: .04em; }}
  .card {{ background: #fff; border-radius: 12px; padding: 16px; margin-bottom: 16px;
           display: flex; gap: 18px; box-shadow: 0 2px 8px rgba(0,0,0,.06); }}
  .card img {{ width: 200px; height: 200px; object-fit: cover; border-radius: 10px;
               border: 1px solid #e3e8ee; background: #eceff3; flex-shrink: 0; }}
  .body {{ flex: 1; min-width: 0; }}
  .row {{ display: flex; align-items: center; gap: 10px; margin-bottom: 8px; flex-wrap: wrap; }}
  .pid {{ background: #1a1a2e; color: #fff; font-weight: 700; padding: 3px 10px;
          border-radius: 6px; font-size: 13px; }}
  .demos {{ font-size: 14px; font-weight: 600; color: #33404f; }}
  .angle {{ font-size: 13px; color: #5f6b7a; margin-bottom: 10px; }}
  .fail {{ background: #fdecef; border-left: 4px solid #c62828; padding: 9px 13px;
           border-radius: 0 8px 8px 0; font-size: 13px; color: #8e1f26; margin-bottom: 9px; }}
  .fail .conf {{ color: #a4545a; font-size: 12px; }}
  .fix {{ background: #eaf6ec; border-left: 4px solid #2e7d32; padding: 9px 13px;
          border-radius: 0 8px 8px 0; font-size: 13px; color: #205c26; }}
  .file {{ font-family: ui-monospace, Consolas, monospace; font-size: 11px;
           color: #93a0ae; margin-top: 9px; }}
  .empty {{ background: #eaf6ec; border-radius: 12px; padding: 24px; font-size: 15px; color: #205c26; }}
</style>
</head>
<body>
<h1>Images needing replacement</h1>
<div class="sub">Every participant should contribute exactly three angles: Front, 3-4 Left, 3-4 Right.
Each photo below failed detection or alignment, so that angle is missing from the analysis.</div>

<div class="stats">
  <div class="stat"><b>{len(present)}</b><span>Participants</span></div>
  <div class="stat"><b>{with_counts}</b><span>Complete (3 angles)</span></div>
  <div class="stat"><b>{total_missing}</b><span>Photos to replace</span></div>
</div>

{''.join(cards) if cards else '<div class="empty">Every participant has all three angles. Nothing to replace.</div>'}

</body>
</html>
"""

    destination = PROJECT_ROOT / args.output
    destination.write_text(document, encoding="utf-8")
    print(f"Rejected images: {len(cards)}")
    print(f"Participants: {len(present)} ({with_counts} complete)")
    print(f"Written: {destination.relative_to(PROJECT_ROOT)}  ({len(document)/1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
