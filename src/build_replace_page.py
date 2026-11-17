"""Build a page where each rejected photo can be replaced by pasting a new one.

Every participant must contribute three angles (Front, 3-4 Left, 3-4 Right). When
a photo fails detection the participant loses that angle. Fixing it means getting
a new photo into the right filename, which is fiddly to do by hand.

This page turns that into a paste-and-download workflow: each missing angle gets a
card showing the photo that failed, the exact filename it must become, and a drop
zone that accepts a pasted image (Ctrl+V), a dragged file, or a picked file. The
page re-encodes whatever you give it to JPEG under the correct name and checks the
resolution and brightness that caused the original failure, so obvious mistakes
are caught before the pipeline runs again.

Previews of the failed originals are embedded as downscaled base64 JPEGs, so the
page works even if it is moved away from the project directory.

Usage
-----
    python src/build_replace_page.py
    python src/build_replace_page.py --output REPLACE_IMAGES.html
"""

from __future__ import annotations

import argparse
import base64
import csv
import html
import json
from collections import defaultdict
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
METADATA = PROJECT_ROOT / "metadata"
DATA_ROOT = PROJECT_ROOT / "data" / "raw" / "extracted"
REQUIRED_ANGLES = ("Front", "3-4 Left", "3-4 Right")

FOLDERS = {"Front": "Front", "3-4 Left": "3-4 Left", "3-4 Right": "3-4 Right"}

REASONS = {
    "expected_one_face": (
        "More than one face in the frame",
        "Only one person may be in frame. Check nobody is visible behind the participant.",
    ),
    "no_face_detected": (
        "No face found at all",
        "Use brighter, even lighting, hold the camera steady, and keep the whole face inside the frame.",
    ),
    "low_detector_confidence": (
        "Detector confidence too low",
        "Better light, and turn the face slightly more toward the camera.",
    ),
    "alignment_transform_failed": (
        "Landmarks unusable",
        "Face the camera squarely with both eyes clearly visible.",
    ),
    "image_could_not_be_read": (
        "File could not be read",
        "Re-export the photo as JPEG and try again.",
    ),
}


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def preview_data_uri(path: Path, max_side: int = 420, quality: int = 75) -> str:
    """Small JPEG preview so the page stays self-contained and light."""
    image = cv2.imread(str(path))
    if image is None:
        return ""
    height, width = image.shape[:2]
    scale = max_side / max(height, width)
    if scale < 1:
        image = cv2.resize(image, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)
    ok, buffer = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buffer.tobytes()).decode("ascii")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="REPLACE_IMAGES.html")
    args = parser.parse_args()

    report = read_csv(METADATA / "face_preprocessing_report.csv")
    eligible = read_csv(METADATA / "eligible_aligned_images.csv")
    participants = {r["participant_id"]: r for r in read_csv(METADATA / "participants.csv")}

    present: dict[str, set[str]] = defaultdict(set)
    for row in eligible:
        present[row["participant_id"]].add(row["angle"])

    items: list[dict] = []
    for row in report:
        if row.get("status") == "aligned":
            continue
        pid = row["participant_id"]
        angle = row["angle"]
        if angle in present.get(pid, set()):
            continue
        demo = participants.get(pid, {})
        source = DATA_ROOT / row["source_file"].strip()
        title, advice = REASONS.get(row.get("reason", ""), ("Failed", "Retake the photo."))
        confidence = (row.get("confidence") or "").strip()
        items.append(
            {
                "pid": pid,
                "angle": angle,
                "folder": FOLDERS.get(angle, angle),
                "target": Path(row["source_file"].strip().replace("\\", "/")).name,
                "ethnicity": demo.get("ethnicity", "?"),
                "gender": demo.get("gender", "?"),
                "age": demo.get("age_category", "?"),
                "reason": title,
                "advice": advice,
                "confidence": f"{float(confidence):.3f}" if confidence else "",
                "preview": preview_data_uri(source),
            }
        )

    items.sort(key=lambda item: (item["pid"], REQUIRED_ANGLES.index(item["angle"]) if item["angle"] in REQUIRED_ANGLES else 9))

    payload = json.dumps(items, ensure_ascii=False).replace("</", "<\\/")
    total = len(items)

    page = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Replace rejected photos</title>
<style>
  * { box-sizing: border-box; }
  body { font-family: 'Segoe UI', system-ui, sans-serif; background: #f5f7fa; margin: 0;
         padding: 28px 28px 80px; color: #1a1a2e; }
  h1 { margin: 0 0 6px; font-size: 22px; }
  .sub { color: #5f6b7a; font-size: 14px; max-width: 900px; line-height: 1.5; }
  .steps { background: #fff; border-radius: 12px; padding: 16px 20px; margin: 18px 0 22px;
           box-shadow: 0 1px 4px rgba(0,0,0,.06); font-size: 14px; line-height: 1.7; }
  .steps b { color: #14324f; }
  .steps code { background: #eef2f7; padding: 1px 6px; border-radius: 4px; font-size: 12px; }
  .stats { display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 22px; }
  .stat { background: #fff; border-radius: 10px; padding: 12px 18px; box-shadow: 0 1px 4px rgba(0,0,0,.06); }
  .stat b { display: block; font-size: 22px; }
  .stat span { font-size: 11px; color: #6b7684; text-transform: uppercase; letter-spacing: .05em; }
  .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(430px, 1fr)); gap: 16px; }
  .card { background: #fff; border-radius: 12px; padding: 14px; display: flex; gap: 14px;
          box-shadow: 0 2px 8px rgba(0,0,0,.06); border: 2px solid transparent; transition: border-color .12s; }
  .card.active { border-color: #2f6fed; }
  .card.done { border-color: #2e7d32; }
  .thumbs { position: relative; width: 170px; flex-shrink: 0; }
  .thumbs img { width: 170px; height: 170px; object-fit: cover; border-radius: 10px;
                border: 1px solid #e3e8ee; background: #eceff3; display: block; }
  .thumbs .newimg { position: absolute; inset: 0; display: none; }
  .card.done .newimg { display: block; }
  .tag { position: absolute; left: 6px; bottom: 6px; font-size: 10px; font-weight: 700;
         letter-spacing: .05em; padding: 3px 7px; border-radius: 5px;
         background: rgba(198,40,40,.92); color: #fff; text-transform: uppercase; }
  .card.done .tag { background: rgba(46,125,50,.94); }
  .body { flex: 1; min-width: 0; display: flex; flex-direction: column; }
  .head { display: flex; align-items: center; gap: 8px; margin-bottom: 6px; flex-wrap: wrap; }
  .pid { background: #1a1a2e; color: #fff; font-weight: 700; padding: 3px 9px; border-radius: 6px; font-size: 12px; }
  .demos { font-size: 13px; font-weight: 600; color: #33404f; }
  .line { font-size: 12.5px; color: #5f6b7a; margin-bottom: 5px; }
  .line b { color: #22303f; }
  .target { font-family: ui-monospace, Consolas, monospace; font-size: 11.5px; color: #14324f;
            background: #eef2f7; padding: 3px 7px; border-radius: 5px; display: inline-block; }
  .fail { background: #fdecef; border-left: 3px solid #c62828; padding: 6px 10px; border-radius: 0 6px 6px 0;
          font-size: 12px; color: #8e1f26; margin: 7px 0; }
  .advice { font-size: 12px; color: #4b5a69; margin-bottom: 9px; line-height: 1.45; }
  .actions { display: flex; gap: 7px; flex-wrap: wrap; margin-top: auto; }
  button { font-family: inherit; font-size: 12px; font-weight: 600; padding: 6px 11px;
           border-radius: 7px; border: 1px solid #cfd8e3; background: #fff; color: #22303f; cursor: pointer; }
  button:hover:not(:disabled) { background: #f2f6fb; }
  button:disabled { opacity: .45; cursor: default; }
  button.primary { background: #2f6fed; border-color: #2f6fed; color: #fff; }
  button.primary:hover:not(:disabled) { background: #2559c4; }
  .warn { font-size: 11.5px; color: #a35b00; margin-top: 6px; display: none; }
  .warn.show { display: block; }
  .bar { position: fixed; left: 0; right: 0; bottom: 0; background: #fff; border-top: 1px solid #e3e8ee;
         padding: 11px 28px; display: flex; align-items: center; gap: 12px;
         box-shadow: 0 -2px 10px rgba(0,0,0,.05); font-size: 13px; }
  .bar .grow { flex: 1; }
  .toast { position: fixed; left: 50%; transform: translateX(-50%); bottom: 64px; background: #1a1a2e;
           color: #fff; padding: 9px 16px; border-radius: 8px; font-size: 13px; opacity: 0;
           pointer-events: none; transition: opacity .18s; }
  .toast.show { opacity: .95; }
  .empty { background: #eaf6ec; border-radius: 12px; padding: 24px; color: #205c26; font-size: 15px; }
</style>
</head>
<body>
<h1>Replace rejected photos</h1>
<div class="sub">Each card is one missing angle. Give the page a new photo for that person at that angle,
and it hands the file back under the exact name the pipeline expects.</div>

<div class="steps">
  <b>1.</b> Click a card so it has a blue border.<br>
  <b>2.</b> Paste the new photo with <code>Ctrl+V</code>, or drag a file onto the card, or use <code>Choose file</code>.<br>
  <b>3.</b> Press <b>Download</b>. The file is saved as <code>Pxxx_angle.jpg</code>.<br>
  <b>4.</b> Drop the downloaded files into <code>data/raw/extracted/&lt;Front | 3-4 Left | 3-4 Right&gt;/</code>, or just tell me and I will copy them in.
</div>

<div class="stats">
  <div class="stat"><b>__TOTAL__</b><span>Photos to replace</span></div>
  <div class="stat"><b id="doneCount">0</b><span>Replaced</span></div>
  <div class="stat"><b id="leftCount">__TOTAL__</b><span>Remaining</span></div>
</div>

<div class="grid" id="grid"></div>
<div class="empty" id="emptyState" hidden>Every missing angle has been replaced. Press Download all, then re-run the pipeline.</div>

<div class="bar">
  <span id="statusLine">Nothing replaced yet.</span>
  <span class="grow"></span>
  <button id="downloadAll" disabled class="primary">Download all</button>
</div>
<div class="toast" id="toast"></div>

<script>
const ITEMS = __DATA__;
const grid = document.getElementById('grid');
const toastEl = document.getElementById('toast');
let activeIndex = null;

function toast(message) {
  toastEl.textContent = message;
  toastEl.classList.add('show');
  clearTimeout(toastEl._t);
  toastEl._t = setTimeout(() => toastEl.classList.remove('show'), 2200);
}

function loadImage(blob) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(blob);
    const img = new Image();
    img.onload = () => { URL.revokeObjectURL(url); resolve(img); };
    img.onerror = () => { URL.revokeObjectURL(url); reject(new Error('not an image')); };
    img.src = url;
  });
}

async function toJpeg(blob) {
  const img = await loadImage(blob);
  const canvas = document.createElement('canvas');
  canvas.width = img.naturalWidth;
  canvas.height = img.naturalHeight;
  canvas.getContext('2d').drawImage(img, 0, 0);
  const jpeg = await new Promise((resolve) => canvas.toBlob(resolve, 'image/jpeg', 0.95));
  // Mean luminance on a small copy, so we can warn about the darkness that
  // caused several of the original failures.
  const small = document.createElement('canvas');
  const side = 48;
  small.width = side; small.height = side;
  const ctx = small.getContext('2d');
  ctx.drawImage(img, 0, 0, side, side);
  const px = ctx.getImageData(0, 0, side, side).data;
  let sum = 0;
  for (let i = 0; i < px.length; i += 4) {
    sum += 0.299 * px[i] + 0.587 * px[i + 1] + 0.114 * px[i + 2];
  }
  return { jpeg, width: img.naturalWidth, height: img.naturalHeight, brightness: sum / (px.length / 4) };
}

function refreshCounters() {
  const done = ITEMS.filter((item) => item.blob).length;
  document.getElementById('doneCount').textContent = done;
  document.getElementById('leftCount').textContent = ITEMS.length - done;
  document.getElementById('downloadAll').disabled = done === 0;
  document.getElementById('statusLine').textContent =
    done === 0 ? 'Nothing replaced yet.' : done + ' of ' + ITEMS.length + ' replaced.';
  if (done === ITEMS.length) document.getElementById('emptyState').hidden = false;
}

function makeCard(item, index) {
  const card = document.createElement('div');
  card.className = 'card';
  card.dataset.index = index;
  card.innerHTML = `
    <div class="thumbs">
      <img src="${item.preview || ''}" alt="${item.pid} ${item.angle}">
      <img class="newimg" alt="replacement">
      <span class="tag">not replaced</span>
    </div>
    <div class="body">
      <div class="head">
        <span class="pid">${item.pid}</span>
        <span class="demos">${item.ethnicity} &middot; ${item.gender} &middot; ${item.age}</span>
      </div>
      <div class="line">Missing angle: <b>${item.angle}</b></div>
      <div class="line">Save as: <span class="target">${item.folder}/${item.target}</span></div>
      <div class="fail"><b>${item.reason}</b>${item.confidence ? ' &middot; confidence ' + item.confidence : ''}</div>
      <div class="advice">${item.advice}</div>
      <div class="actions">
        <button class="pick">Choose file</button>
        <button class="dl primary" disabled>Download</button>
        <button class="clear" disabled>Clear</button>
      </div>
      <div class="warn"></div>
      <input type="file" accept="image/*" hidden>
    </div>`;

  const input = card.querySelector('input[type=file]');
  const warnEl = card.querySelector('.warn');
  const newImg = card.querySelector('.newimg');
  const tag = card.querySelector('.tag');
  const dlBtn = card.querySelector('.dl');
  const clearBtn = card.querySelector('.clear');

  card.addEventListener('click', (event) => {
    if (event.target.tagName === 'BUTTON' || event.target.tagName === 'INPUT') return;
    setActive(index);
  });

  card.querySelector('.pick').addEventListener('click', () => { setActive(index); input.click(); });
  input.addEventListener('change', () => { if (input.files[0]) accept(input.files[0]); });

  card.addEventListener('dragover', (event) => { event.preventDefault(); card.classList.add('active'); });
  card.addEventListener('dragleave', () => { if (activeIndex !== index) card.classList.remove('active'); });
  card.addEventListener('drop', (event) => {
    event.preventDefault();
    setActive(index);
    const file = event.dataTransfer.files[0];
    if (file) accept(file);
  });

  async function accept(blob) {
    let result;
    try {
      result = await toJpeg(blob);
    } catch (error) {
      toast('That file is not an image.');
      return;
    }
    item.blob = result.jpeg;
    item.size = [result.width, result.height];
    newImg.src = URL.createObjectURL(result.jpeg);
    card.classList.add('done');
    tag.textContent = 'replaced';
    dlBtn.disabled = false;
    clearBtn.disabled = false;

    const notes = [];
    const short = Math.min(result.width, result.height);
    if (short < 250) notes.push('Only ' + result.width + 'x' + result.height + ' — the face may be too small to detect. Use the original resolution.');
    if (result.brightness < 55) notes.push('Quite dark (brightness ' + Math.round(result.brightness) + '/255). More light will help detection.');
    if (result.brightness > 215) notes.push('Very bright, possibly overexposed.');
    warnEl.textContent = notes.join(' ');
    warnEl.classList.toggle('show', notes.length > 0);
    refreshCounters();
  }

  dlBtn.addEventListener('click', () => {
    if (!item.blob) return;
    const link = document.createElement('a');
    link.href = URL.createObjectURL(item.blob);
    link.download = item.target;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 4000);
  });

  clearBtn.addEventListener('click', () => {
    item.blob = null;
    newImg.removeAttribute('src');
    card.classList.remove('done');
    tag.textContent = 'not replaced';
    dlBtn.disabled = true;
    clearBtn.disabled = true;
    warnEl.classList.remove('show');
    refreshCounters();
  });

  grid.appendChild(card);
  return card;
}

function setActive(index) {
  activeIndex = index;
  [...grid.children].forEach((card, i) => card.classList.toggle('active', i === index));
}

document.addEventListener('paste', async (event) => {
  const items = [...(event.clipboardData?.items || [])];
  const imageItem = items.find((entry) => entry.type.startsWith('image/'));
  if (!imageItem) {
    toast('No image on the clipboard.');
    return;
  }
  event.preventDefault();
  if (activeIndex === null) {
    const firstEmpty = ITEMS.findIndex((item) => !item.blob);
    if (firstEmpty === -1) { toast('Everything is already replaced.'); return; }
    setActive(firstEmpty);
    toast('No card selected — pasted into ' + ITEMS[firstEmpty].pid + ' ' + ITEMS[firstEmpty].angle + '.');
  }
  const blob = imageItem.getAsFile();
  const card = grid.children[activeIndex];
  const input = card.querySelector('input[type=file]');
  const data = new DataTransfer();
  data.items.add(new File([blob], 'paste.png', { type: blob.type }));
  input.files = data.files;
  input.dispatchEvent(new Event('change'));
});

document.getElementById('downloadAll').addEventListener('click', () => {
  const ready = ITEMS.filter((item) => item.blob);
  ready.forEach((item, i) => {
    setTimeout(() => {
      const link = document.createElement('a');
      link.href = URL.createObjectURL(item.blob);
      link.download = item.target;
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 4000);
    }, i * 400);
  });
  toast('Downloading ' + ready.length + ' file(s). Your browser may ask to allow multiple downloads.');
});

ITEMS.forEach(makeCard);
refreshCounters();
if (ITEMS.length) setActive(0);
</script>
</body>
</html>
"""
    page = page.replace("__DATA__", payload).replace("__TOTAL__", str(total))

    destination = PROJECT_ROOT / args.output
    destination.write_text(page, encoding="utf-8")
    print(f"Rejected angles: {total}")
    print(f"Written: {destination.relative_to(PROJECT_ROOT)}  ({len(page)/1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
