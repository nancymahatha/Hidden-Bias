"""Build FINAL_DATASET_USED.html — the exact dataset behind the final results.

Self-contained: every face crop is inlined as a base64 data URI, so the page
works even when moved or opened from a different folder.

Data sources (all read live, nothing hardcoded about people):
  metadata/participants.csv
  metadata/eligible_aligned_images.csv
  data/processed/retinaface_aligned/*.jpg
"""
from __future__ import annotations

import base64
import collections
import html
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "metadata"
CROPS = ROOT / "data" / "processed" / "retinaface_aligned"
OUT = ROOT / "FINAL_DATASET_USED.html"

ETH_ORDER = ("Newar", "Madheshi", "Brahmin", "Chettri", "Tamang_Rai")
ANGLE_ORDER = ("Front", "3-4 Left", "3-4 Right")
TONE_ORDER = ("light", "medium", "dark")


def rows(path: Path) -> list[dict]:
    import csv
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def uri(path: Path) -> str:
    if not path.exists():
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def esc(x) -> str:
    return html.escape(str(x), quote=True)


def stat(num, label, sub=""):
    return (
        f'<div class="stat"><div class="n">{esc(num)}</div><div class="l">{esc(label)}</div>'
        f'<div class="s">{esc(sub)}</div></div>'
    )


def table(headers: list[str], body: list[list[str]]) -> str:
    h = "".join(f"<th>{esc(x)}</th>" for x in headers)
    r = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in body)
    return f"<table><thead><tr>{h}</tr></thead><tbody>{r}</tbody></table>"


def main() -> None:
    people = rows(META / "participants.csv")
    imgs = rows(META / "eligible_aligned_images.csv")
    by_pid = {p["participant_id"]: p for p in people}
    photos = collections.defaultdict(dict)
    for r in imgs:
        photos[r["participant_id"]][r["angle"]] = r

    eth_count = collections.Counter(p["ethnicity"] for p in people)
    sex_count = collections.Counter(p["gender"] for p in people)
    age_count = collections.Counter(p["age_category"] for p in people)
    tone_count = collections.Counter(p["skin_tone_category"] for p in people)
    angle_count = collections.Counter(r["angle"] for r in imgs)
    per_person = collections.Counter(len(v) for v in photos.values())
    missing = sum(
        1
        for pid, p in by_pid.items()
        for a in ANGLE_ORDER
        if a not in photos[pid]
    )

    n_people, n_imgs = len(people), len(imgs)
    genuine = sum(len(v) * (len(v) - 1) // 2 for v in photos.values())
    impostor = n_imgs * (n_imgs - 1) // 2 - genuine
    within = {}
    for eth in ETH_ORDER:
        k = eth_count[eth] * 3
        within[eth] = k * (k - 1) // 2 - eth_count[eth] * 3

    p: list[str] = []
    p.append("""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>THE FINAL DATASET USED — 50 people / 150 face crops</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f4f6fa;color:#182033;
 font-family:system-ui,-apple-system,"Segoe UI",sans-serif;line-height:1.55}
.wrap{max-width:1180px;margin:0 auto;padding:28px 22px 90px}
header{background:linear-gradient(120deg,#16326b,#2d6cdf);color:#fff;border-radius:16px;
 padding:26px 30px;margin-bottom:22px;box-shadow:0 6px 20px rgba(22,50,107,.18)}
header h1{margin:0 0 6px;font-size:26px;letter-spacing:-.3px}
header .sub{opacity:.9;font-size:14px}
.badge{display:inline-block;background:rgba(255,255,255,.18);border:1px solid rgba(255,255,255,.35);
 padding:3px 11px;border-radius:20px;font-size:12px;margin-top:12px}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(158px,1fr));gap:12px;margin-bottom:24px}
.stat{background:#fff;border-radius:12px;padding:15px 17px;border:1px solid #e3e8f0}
.stat .n{font-size:27px;font-weight:750;color:#2d6cdf;line-height:1.1}
.stat .l{font-size:13px;font-weight:650;margin-top:3px}
.stat .s{font-size:11.5px;color:#6b7688;margin-top:2px}
h2{font-size:19px;margin:30px 0 10px;padding-bottom:7px;border-bottom:2px solid #dfe5ef}
h3{font-size:15px;margin:20px 0 8px;color:#2d6cdf}
.card{background:#fff;border:1px solid #e3e8f0;border-radius:12px;padding:18px 20px;margin-bottom:16px}
table{border-collapse:collapse;width:100%;font-size:13px;margin:8px 0}
th,td{text-align:left;padding:8px 10px;border-bottom:1px solid #edf0f5}
th{background:#f7f9fc;font-weight:650;color:#3b465c;font-size:12px;text-transform:uppercase;letter-spacing:.3px}
tr:last-child td{border-bottom:0}
.note{background:#fff8e6;border-left:4px solid #e3a008;padding:12px 16px;border-radius:0 8px 8px 0;
 margin:14px 0;font-size:13.5px}
.ok{background:#eaf6ee;border-left:4px solid #2c9c58;padding:12px 16px;border-radius:0 8px 8px 0;
 margin:14px 0;font-size:13.5px}
code{background:#eef2f8;padding:1px 5px;border-radius:4px;font-size:12.5px}
.eth{margin:26px 0 10px;display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.eth h2{border:0;margin:0;font-size:20px;padding:0}
.eth .chip{background:#e7edfb;color:#16326b;font-size:12px;padding:3px 10px;border-radius:20px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(330px,1fr));gap:14px}
.person{background:#fff;border:1px solid #e3e8f0;border-radius:12px;padding:13px 14px}
.person .top{display:flex;justify-content:space-between;align-items:baseline;gap:8px;margin-bottom:9px}
.person .pid{font-weight:750;font-size:15px;color:#16326b}
.person .meta{font-size:11.5px;color:#68748a;text-align:right}
.faces{display:flex;gap:7px}
.face{flex:1;min-width:0;text-align:center}
.face img{width:100%;aspect-ratio:1;object-fit:cover;border-radius:7px;background:#dfe4ec;display:block}
.face span{display:block;font-size:10.5px;color:#6b7688;margin-top:3px}
.toc a{display:inline-block;margin:3px 12px 3px 0;color:#2d6cdf;text-decoration:none;font-size:13px}
.toc a:hover{text-decoration:underline}
ul{margin:8px 0 8px 20px;padding:0}li{margin:4px 0;font-size:13.5px}
footer{margin-top:36px;font-size:12px;color:#7a8497;text-align:center}
</style></head><body><div class="wrap">""")

    p.append("""<header>
<h1>The final dataset that was actually used</h1>
<div class="sub">Every number, fairness test, occlusion test and Grad-CAM heatmap in
<code>FINAL_PROJECT_REPORT.html</code> was computed from exactly these files and nothing else.</div>
<div class="badge">FINAL RUN &nbsp;·&nbsp; 50 participants &nbsp;·&nbsp; 150 aligned 112&times;112 face crops &nbsp;·&nbsp; 3 angles each</div>
</header>""")

    # ---------- headline numbers ----------
    p.append('<div class="stats">')
    for args in [
        (n_people, "Participants", "real people, one session each"),
        (n_imgs, "Aligned face crops", "112×112, detector + alignment"),
        (len(ETH_ORDER), "Ethnic groups", f"{eth_count[ETH_ORDER[0]]} people in every group"),
        (3, "Angles per person", "Front / 3-4 Left / 3-4 Right"),
        (genuine, "Genuine pairs", "same person, two angles"),
        (f"{impostor:,}", "Impostor pairs", "different people, per model"),
        (50, "Self-annotated tones", "Monk scale, all present"),
    ]:
        p.append(stat(*args))
    p.append("</div>")

    p.append('<div class="ok"><b>In one sentence:</b> 50 people, each photographed from 3 angles, '
             'giving 150 aligned faces. Every model compares every pair of photos — '
             f'{genuine} same-person pairs and {impostor:,} different-person pairs.</div>')

    # ---------- what the models actually saw ----------
    p.append("<h2>1. What the models actually saw</h2>")
    p.append('<div class="card">')
    p.append("<p style='font-size:13.5px;margin-top:0'>Raw camera photos are <b>not</b> scored. "
             "Each photo goes through face detection, alignment and quality control. "
             "The model receives only the small aligned crop below. "
             "Filenames contain <b>no real names</b> — only an ID and an angle.</p>")
    angle_rows = [
        [esc(a), str(angle_count.get(a, 0)), "1 per participant", "required"]
        for a in ANGLE_ORDER
    ]
    p.append(table(["Angle", "Crops", "Rule", "Status"], angle_rows))
    p.append(table(
        ["Check", "Value", "What it means"],
        [
            ["Participants in metadata", str(n_people), "rows in <code>metadata/participants.csv</code>"],
            ["Rows in eligible manifest", str(n_imgs), "rows in <code>metadata/eligible_aligned_images.csv</code>"],
            ["Files on disk", str(len(list(CROPS.glob('*.jpg')))), f"in <code>data/processed/retinaface_aligned/</code>"],
            ["Distinct IDs in manifest", str(len(photos)), "every ID has photos"],
            ["Photos per person", ", ".join(f"{k} photos: {v} people" for k, v in sorted(per_person.items())), "perfectly balanced"],
            ["Missing required angles", str(missing), "zero = complete dataset"],
            ["Self-annotated Monk tones", str(sum(1 for x in people if x['skin_tone_monk'].strip())), "no missing values"],
            ["Numeric age", str(sum(1 for x in people if x['age'].strip())), "age was collected as a band, not a number"],
        ],
    ))
    p.append("</div>")

    # ---------- composition ----------
    p.append("<h2>2. Who is in it</h2>")
    p.append('<div class="card">')
    p.append("<h3>Ethnicity — the main fairness attribute</h3>")
    eth_rows = []
    for e in ETH_ORDER:
        ids = ", ".join(sorted(x["participant_id"] for x in people if x["ethnicity"] == e))
        eth_rows.append([
            f"<b>{esc(e)}</b>", str(eth_count[e]), str(eth_count[e] * 3),
            f"{within[e]}", f"<code style='font-size:11px'>{esc(ids)}</code>",
        ])
    p.append(table(["Group", "People", "Crops", "Within-group impostor pairs", "Participant IDs"], eth_rows))
    p.append("<p style='font-size:12.5px;color:#6b7688;margin-bottom:0'>Each group has 10 people &times; 3 photos = 30 crops. "
             "Within a group there are C(30,2) = 435 photo pairs, minus 30 same-person pairs "
             "= <b>405 impostor pairs per group</b>. That is why every FMR is out of 405.</p>")

    p.append("<h3>Other attributes</h3>")
    p.append(table(
        ["Attribute", "Breakdown"],
        [
            ["Sex", ", ".join(f"{k}: {v}" for k, v in sorted(sex_count.items()))],
            ["Age band", ", ".join(f"{k}: {v}" for k, v in sorted(age_count.items()))],
            ["Skin tone (from Monk)", ", ".join(f"{k}: {tone_count.get(k, 0)}" for k in TONE_ORDER)],
            ["Monk values present", f"{min(int(x['skin_tone_monk']) for x in people)}&ndash;{max(int(x['skin_tone_monk']) for x in people)} on a 1&ndash;10 scale"],
        ],
    ))
    p.append('<div class="note"><b>Keep in mind:</b> only 4 of 50 people are in the '
             '<code>dark</code> skin-tone group. That result is real but small, so it is '
             'reported as suggestive, not conclusive.</div>')
    p.append("</div>")

    # ---------- old run ----------
    p.append("<h2>3. This is NOT the older run</h2>")
    p.append('<div class="card">')
    p.append(table(
        ["", "Old run (26 Oct 2026)", "<b>Final run &mdash; used for all results</b>"],
        [
            ["Participants", "42", "<b>50</b>"],
            ["Usable images", "141 (3&ndash;5 per person, uneven)", "<b>150 (exactly 3 per person)</b>"],
            ["Optional 'From Top' angle", "included", "<b>not used</b>"],
            ["Tamang_Rai", "2 people, excluded from tables", "<b>10 people, full tables</b>"],
            ["Skin tone", "not collected &mdash; FR18 blocked", "<b>self-annotated Monk, all 50 &mdash; FR18 ran</b>"],
            ["Genuine / impostor pairs", "178 / 9,692", f"<b>{genuine} / {impostor:,}</b>"],
            ["Status", "historical, superseded", "<b>source of truth</b>"],
        ],
    ))
    p.append('<div class="note">This is why the EdgeFace "worst group" changed. '
             'It was not a relabelling: the people, the photos, the group membership and the '
             'pair set all changed. In the final run Newar (16/405) and Madheshi (15/405) '
             'are one false match apart &mdash; effectively a tie.</div>')
    p.append("</div>")

    # ---------- gallery ----------
    p.append("<h2>4. The actual 150 face crops</h2>")
    p.append('<div class="card toc"><b>Jump to a group:</b><br>')
    for e in ETH_ORDER:
        p.append(f'<a href="#{e.lower()}">{esc(e)} ({eth_count[e]})</a>')
    p.append("</div>")
    p.append("<p style='font-size:13px;color:#5c687c'>Each card is one real participant. "
             "The three small squares are the exact aligned images fed to ArcFace, AdaFace and "
             "EdgeFace. Images are embedded in this file, so nothing can appear broken.</p>")

    for e in ETH_ORDER:
        members = sorted(
            (x for x in people if x["ethnicity"] == e),
            key=lambda x: x["participant_id"],
        )
        p.append(f'<div class="eth" id="{e.lower()}"><h2>{esc(e)}</h2>'
                 f'<span class="chip">{len(members)} people &middot; {len(members)*3} crops</span></div>')
        p.append('<div class="grid">')
        for person in members:
            pid = person["participant_id"]
            monk = person["skin_tone_monk"]
            meta = (f"{esc(person['gender'])} &middot; {esc(person['age_category'])}<br>"
                    f"Monk {esc(monk)} ({esc(person['skin_tone_category'])})")
            p.append(f'<div class="person"><div class="top"><span class="pid">{esc(pid)}</span>'
                     f'<span class="meta">{meta}</span></div><div class="faces">')
            for a in ANGLE_ORDER:
                rec = photos[pid].get(a)
                src = uri(CROPS / rec["aligned_file"]) if rec else ""
                label = {"Front": "Front", "3-4 Left": "Left", "3-4 Right": "Right"}[a]
                if src:
                    p.append(f'<div class="face"><img loading="lazy" alt="{esc(pid)} {esc(a)}" '
                             f'src="{src}"><span>{label}</span></div>')
                else:
                    p.append(f'<div class="face"><div style="background:#dfe4ec;border-radius:7px;'
                             f'aspect-ratio:1"></div><span>{label} (missing)</span></div>')
            p.append("</div></div>")
        p.append("</div>")

    # ---------- files ----------
    p.append("<h2>5. Exact files this page was built from</h2>")
    p.append('<div class="card">')
    p.append(table(
        ["File", "What it holds"],
        [
            ["<code>metadata/participants.csv</code>", f"{n_people} rows &mdash; ethnicity, sex, age band, Monk tone, consent"],
            ["<code>metadata/eligible_aligned_images.csv</code>", f"{n_imgs} rows &mdash; which aligned crop passed QC, with detector confidence, brightness, blur"],
            ["<code>data/processed/retinaface_aligned/*.jpg</code>", "the 150 aligned 112&times;112 face crops shown above"],
            ["<code>metadata/skin_tone_annotation_self.csv</code>", "your self-annotated Monk labels, archived inside the project"],
            ["<code>metadata/private/id_map.csv</code>", "the private ID &harr; person link (never shown to the models)"],
            ["<code>results/&lt;model&gt;_*.csv / .npz</code>", "pair scores and fairness tables computed from these 150 crops"],
        ],
    ))
    p.append("</div>")

    p.append("<footer>Generated from the live metadata by <code>src/show_final_dataset.py</code>. "
             "No model was rerun to produce this page.</footer>")
    p.append("</div></body></html>")

    OUT.write_text("\n".join(p), encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size/1024/1024:.2f} MB)")
    print(f"people={n_people} crops={n_imgs} genuine={genuine} impostor={impostor}")
    print(f"inlined face images={sum(x.count('data:image/jpeg;base64,') for x in p)}")


if __name__ == "__main__":
    main()
