"""Build SKIN_TONE_ANNOTATE.html: a self-contained page for recording ONE
self-reported skin tone per participant using the Monk Skin Tone (MST) Scale.

Each participant gets a card showing their photos (for identification only) and
ten MST swatches (1-10). Clicking a swatch records that person's self-reported
tone. Selections auto-save to the browser's localStorage and can be exported to
CSV (participant_id, mst_tone, mst_hex) for later import into the pipeline.

Usage:
    ./.torchenv/Scripts/python.exe src/_build_skin_tone_annotate.py
"""

from __future__ import annotations

import base64
import csv
import glob
import io
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PARTICIPANTS_CSV = PROJECT_ROOT / "metadata" / "participants.csv"
EXTRACTED_ROOT = PROJECT_ROOT / "data" / "raw" / "extracted"
OUTPUT_HTML = PROJECT_ROOT / "SKIN_TONE_ANNOTATE.html"

# Official Google Monk Skin Tone (MST) scale hex values, published with the
# Google Responsible AI / Ellis Monk release. Used verbatim so reviewers can
# reproduce the swatches.
MST_HEX = {
    1: "#f6ede4",
    2: "#f3e0d3",
    3: "#f3d2b3",
    4: "#ecbfa0",
    5: "#e0a77e",
    6: "#cf944f",
    7: "#b47d52",
    8: "#8f5a36",
    9: "#6c4221",
    10: "#4a2c14",
}
MST_LABEL = {
    1: "very light",
    2: "light",
    3: "light",
    4: "light-medium",
    5: "medium",
    6: "medium",
    7: "medium-dark",
    8: "dark",
    9: "dark",
    10: "deepest",
}

ANGLES = ["Front", "3-4 Left", "3-4 Right"]
THUMB_W = 200


def thumb_b64(image_path: Path) -> str | None:
    img = cv2.imread(str(image_path))
    if img is None:
        return None
    h, w = img.shape[:2]
    scale = THUMB_W / w
    img = cv2.resize(img, (THUMB_W, max(1, int(h * scale))))
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if not ok:
        return None
    return base64.b64encode(buf).decode("ascii")


def find_photo(pid: str, angle: str) -> str | None:
    matches = sorted(glob.glob(str(EXTRACTED_ROOT / angle / f"{pid}_*.jpg")))
    for m in matches:
        b64 = thumb_b64(Path(m))
        if b64:
            return b64
    return None


def load_participants():
    rows = []
    with PARTICIPANTS_CSV.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            pid = (row.get("participant_id") or "").strip()
            if not pid:
                continue
            rows.append(
                {
                    "pid": pid,
                    "ethnicity": (row.get("ethnicity") or "").strip(),
                    "gender": (row.get("gender") or "").strip(),
                    "age_category": (row.get("age_category") or "").strip(),
                }
            )
    return rows


def build_card(p: dict) -> str:
    pid = p["pid"]
    demo = " · ".join(x for x in [p["ethnicity"], p["gender"], p["age_category"]] if x)
    photos = []
    for angle in ANGLES:
        b64 = find_photo(pid, angle)
        if b64:
            photos.append(
                f'<img loading="lazy" alt="{pid} {angle}" '
                f'src="data:image/jpeg;base64,{b64}">'
            )
        else:
            photos.append(f'<div class="nophoto">{angle}<br>no photo</div>')

    swatches = []
    for tone in range(1, 11):
        hexv = MST_HEX[tone]
        swatches.append(
            f'<button class="sw" data-tone="{tone}" '
            f'style="background:{hexv}" '
            f'title="MST {tone} - {MST_LABEL[tone]} ({hexv})"></button>'
        )

    return f"""<div class="card" id="card-{pid}" data-pid="{pid}">
  <div class="card-head">
    <span class="pid">{pid}</span>
    <span class="demo">{demo}</span>
  </div>
  <div class="photos">{"".join(photos)}</div>
  <div class="swatches">{"".join(swatches)}</div>
  <div class="chosen">Reported tone: <span class="val">not set</span></div>
</div>"""


def build_html(participants: list[dict]) -> str:
    cards = "\n".join(build_card(p) for p in participants)
    total = len(participants)

    hex_map_js = ",\n".join(f'    {t}: "{MST_HEX[t]}"' for t in range(1, 11))
    label_map_js = ",\n".join(f'    {t}: "{MST_LABEL[t]}"' for t in range(1, 11))

    palette_legend = "\n".join(
        f'<div class="leg"><span class="leg-sw" style="background:{MST_HEX[t]}"></span>'
        f'<span class="leg-t">MST {t}</span>'
        f'<span class="leg-l">{MST_LABEL[t]}</span>'
        f'<span class="leg-h">{MST_HEX[t]}</span></div>'
        for t in range(1, 11)
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Skin Tone Annotation - Monk Skin Tone (MST) Scale</title>
<style>
  :root {{
    --bg:#f4f6f9; --panel:#ffffff; --ink:#1f2733; --muted:#6b7686;
    --line:#e2e8f0; --accent:#2f6df0; --ok:#1f9d55;
  }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;
    background:var(--bg); color:var(--ink); }}
  header {{ position:sticky; top:0; z-index:20; background:var(--panel);
    border-bottom:1px solid var(--line); padding:14px 20px; }}
  h1 {{ font-size:18px; margin:0 0 4px; }}
  .sub {{ color:var(--muted); font-size:13px; max-width:880px; line-height:1.5; }}
  .bar {{ display:flex; gap:14px; align-items:center; flex-wrap:wrap; margin-top:10px; }}
  .progress {{ flex:1; min-width:200px; height:10px; background:var(--line);
    border-radius:6px; overflow:hidden; }}
  .progress > i {{ display:block; height:100%; width:0; background:var(--ok); }}
  .pcount {{ font-size:13px; color:var(--muted); }}
  .ctrls {{ display:flex; gap:8px; flex-wrap:wrap; }}
  button.act {{ font-size:13px; padding:7px 12px; border:1px solid var(--line);
    background:#fff; border-radius:8px; cursor:pointer; color:var(--ink); }}
  button.act:hover {{ border-color:var(--accent); color:var(--accent); }}
  input[type=text] {{ padding:7px 10px; border:1px solid var(--line); border-radius:8px;
    font-size:13px; min-width:180px; }}
  .legend {{ display:flex; gap:10px; flex-wrap:wrap; margin:14px 20px 0; }}
  .leg {{ display:flex; align-items:center; gap:6px; font-size:12px; background:var(--panel);
    border:1px solid var(--line); border-radius:8px; padding:6px 9px; }}
  .leg-sw {{ width:22px; height:22px; border-radius:5px; border:1px solid rgba(0,0,0,.15); }}
  .leg-t {{ font-weight:600; }}
  .leg-l {{ color:var(--muted); }}
  .leg-h {{ color:var(--muted); font-family:ui-monospace,Menlo,Consolas,monospace; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(300px,1fr));
    gap:14px; padding:16px 20px 60px; }}
  .card {{ background:var(--panel); border:1px solid var(--line); border-radius:12px;
    padding:12px; }}
  .card-head {{ display:flex; justify-content:space-between; align-items:baseline;
    gap:8px; margin-bottom:8px; }}
  .pid {{ font-weight:700; font-size:15px; }}
  .demo {{ font-size:12px; color:var(--muted); text-align:right; }}
  .photos {{ display:flex; gap:6px; justify-content:space-between; }}
  .photos img, .nophoto {{ width:100%; height:96px; object-fit:cover; border-radius:8px;
    background:#eef1f5; border:1px solid var(--line); }}
  .nophoto {{ display:flex; align-items:center; justify-content:center; text-align:center;
    font-size:11px; color:var(--muted); line-height:1.3; }}
  .swatches {{ display:flex; gap:4px; margin:10px 0 6px; }}
  .sw {{ flex:1; height:26px; border:2px solid transparent; border-radius:6px;
    cursor:pointer; padding:0; }}
  .sw:hover {{ outline:2px solid var(--accent); outline-offset:1px; }}
  .sw.sel {{ border-color:var(--ink); box-shadow:0 0 0 2px #fff inset; }}
  .chosen {{ font-size:12px; color:var(--muted); }}
  .chosen .val {{ color:var(--ink); font-weight:600; }}
  .card.done {{ border-color:var(--ok); }}
  footer {{ padding:18px 20px; color:var(--muted); font-size:12px; }}
  code {{ background:#eef1f5; padding:1px 5px; border-radius:4px; }}
</style>
</head>
<body>
<header>
  <h1>Skin Tone Annotation &mdash; Monk Skin Tone (MST) Scale</h1>
  <div class="sub">
    One tone per participant, <b>self-reported by the person</b> from the 10 MST swatches
    below. The photos are only to help you identify who the ID is &mdash; the tone is what
    the participant chose. Click one swatch per card. Your choices auto-save in this browser;
    use <b>Export CSV</b> to download them. MST hex values are the official Google release.
  </div>
  <div class="bar">
    <div class="progress"><i id="prog"></i></div>
    <span class="pcount" id="pcount">0 / {total} set</span>
    <input type="text" id="filter" placeholder="Filter by ID or ethnicity...">
    <div class="ctrls">
      <button class="act" id="export">Export CSV</button>
      <button class="act" id="resume">Resume from CSV</button>
      <button class="act" id="reset">Clear all</button>
      <input type="file" id="file" accept=".csv" hidden>
    </div>
  </div>
</header>

<div class="legend">
{palette_legend}
</div>

<div class="grid" id="grid">
{cards}
</div>

<footer>
  Exported file: <code>skin_tone_annotation.csv</code> with columns
  <code>participant_id, mst_tone, mst_hex</code>. Merge into
  <code>metadata/participants.csv</code> (column <code>skin_tone_monk</code>) before re-running
  the fairness stage.
</footer>

<script>
const MST_HEX = {{
{hex_map_js}
}};
const MST_LABEL = {{
{label_map_js}
}};
const TOTAL = {total};
const KEY = "mst_annotations_v1";
let ann = {{}};
try {{ ann = JSON.parse(localStorage.getItem(KEY)) || {{}}; }} catch(e) {{ ann = {{}}; }}

function save() {{ localStorage.setItem(KEY, JSON.stringify(ann)); }}
function render() {{
  let n = 0;
  document.querySelectorAll(".card").forEach(card => {{
    const pid = card.dataset.pid;
    const tone = ann[pid];
    card.querySelectorAll(".sw").forEach(sw => {{
      sw.classList.toggle("sel", String(sw.dataset.tone) === String(tone));
    }});
    const val = card.querySelector(".val");
    if (tone) {{
      val.textContent = "MST " + tone + " (" + MST_LABEL[tone] + ")";
      card.classList.add("done");
      n++;
    }} else {{
      val.textContent = "not set";
      card.classList.remove("done");
    }}
  }});
  document.getElementById("prog").style.width = (100 * n / TOTAL) + "%";
  document.getElementById("pcount").textContent = n + " / " + TOTAL + " set";
}}

document.getElementById("grid").addEventListener("click", e => {{
  const sw = e.target.closest(".sw");
  if (!sw) return;
  const card = sw.closest(".card");
  const pid = card.dataset.pid;
  const tone = sw.dataset.tone;
  if (ann[pid] == tone) delete ann[pid]; else ann[pid] = tone;
  save(); render();
}});

document.getElementById("filter").addEventListener("input", e => {{
  const q = e.target.value.trim().toLowerCase();
  document.querySelectorAll(".card").forEach(card => {{
    const txt = card.dataset.pid.toLowerCase() + " " + card.querySelector(".demo").textContent.toLowerCase();
    card.style.display = (!q || txt.includes(q)) ? "" : "none";
  }});
}});

document.getElementById("export").addEventListener("click", () => {{
  const rows = [["participant_id","mst_tone","mst_hex"]];
  document.querySelectorAll(".card").forEach(card => {{
    const pid = card.dataset.pid;
    if (ann[pid]) rows.push([pid, ann[pid], MST_HEX[ann[pid]]]);
  }});
  if (rows.length === 1) {{ alert("No tones selected yet."); return; }}
  const csv = rows.map(r => r.join(",")).join("\\n");
  const blob = new Blob([csv], {{type:"text/csv"}});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "skin_tone_annotation.csv";
  a.click();
}});

document.getElementById("resume").addEventListener("click", () =>
  document.getElementById("file").click());
document.getElementById("file").addEventListener("change", e => {{
  const f = e.target.files[0]; if (!f) return;
  const r = new FileReader();
  r.onload = () => {{
    r.result.split(/\\r?\\n/).slice(1).forEach(line => {{
      const c = line.split(","); if (c.length >= 2 && c[1]) ann[c[0].trim()] = c[1].trim();
    }});
    save(); render();
  }};
  r.readAsText(f);
}});

document.getElementById("reset").addEventListener("click", () => {{
  if (confirm("Clear all selections in this browser?")) {{ ann = {{}}; save(); render(); }}
}});

render();
</script>
</body>
</html>
"""


def main() -> int:
    participants = load_participants()
    if not participants:
        print("No participants found in metadata/participants.csv")
        return 1
    html = build_html(participants)
    OUTPUT_HTML.write_text(html, encoding="utf-8")
    print(f"Participants: {len(participants)}")
    print(f"Wrote: {OUTPUT_HTML}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
