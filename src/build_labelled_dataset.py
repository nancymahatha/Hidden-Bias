"""Build DATASET_LABELLED.html - the 150 crops, clearly labelled.

Two views of exactly the same 50 people and 150 images:
  1. Ethnicity wise   (5 groups of 10)
  2. Skin-tone category wise (light 8 / medium 38 / dark 4)

Every crop carries its full label: participant ID, ethnicity, angle, gender,
age band, Monk number and derived category. Images are inlined as base64 so
nothing can break when the file is moved.
"""

import base64
import collections
import csv
import html
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
META = ROOT / "metadata"
CROPS = ROOT / "data" / "processed" / "retinaface_aligned"
OUT = ROOT / "DATASET_LABELLED.html"

ETH_ORDER = ("Chettri", "Brahmin", "Madheshi", "Newar", "Tamang_Rai")
TONE_ORDER = ("light", "medium", "dark")
ANGLES = ("Front", "3-4 Left", "3-4 Right")
SHORT_ANGLE = {"Front": "Front", "3-4 Left": "3/4 Left", "3-4 Right": "3/4 Right"}


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def uri(path):
    if not path.exists():
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def esc(x):
    return html.escape(str(x), quote=True)


def person_card(person, photo_map, show_eth=True):
    """One participant: full label plus the three aligned crops."""
    pid = person["participant_id"]
    eth = person["ethnicity"]
    monk = person["skin_tone_monk"].strip()
    cat = person["skin_tone_category"]
    sex = person["gender"]
    age = person["age_category"]
    p = []
    p.append('<div class="person">')
    p.append(f'<div class="pid">{esc(pid)}</div>')
    label_bits = []
    if show_eth:
        label_bits.append(f'<b>{esc(eth)}</b>')
    label_bits.append(f'{esc(sex)}')
    label_bits.append(f'{esc(age)}')
    label_bits.append(f'Monk {esc(monk)} &rarr; {esc(cat)}')
    p.append('<div class="labels">' + ' <span class="dot">&middot;</span> '.join(label_bits) + '</div>')
    p.append('<div class="faces">')
    for a in ANGLES:
        rec = photo_map.get(a)
        src = uri(CROPS / rec["aligned_file"]) if rec else ""
        full = f'{pid}, {eth}, {a}, {sex}, {age}, Monk {monk}, {cat}'
        if src:
            p.append(
                f'<div class="face"><img src="{src}" alt="{esc(full)}" loading="lazy">'
                f'<span class="ang">{SHORT_ANGLE[a]}</span>'
                f'<span class="file">{esc(rec["aligned_file"])}</span></div>'
            )
        else:
            p.append(
                f'<div class="face"><div class="missing">missing</div>'
                f'<span class="ang">{SHORT_ANGLE[a]}</span></div>'
            )
    p.append('</div></div>')
    return "".join(p)


def group_block(title, subtitle, people, photo_map, show_eth, anchor, color):
    p = []
    p.append(f'<div class="group" id="{anchor}">')
    p.append(f'<div class="ghead" style="border-left-color:{color}">')
    p.append(f'<h2>{esc(title)}</h2><span class="chip" style="color:{color};background:{color}18">'
             f'{len(people)} people &middot; {len(people)*3} crops</span>')
    p.append(f'<div class="gsub">{esc(subtitle)}</div></div>')
    p.append('<div class="grid">')
    for person in people:
        pid = person["participant_id"]
        p.append(person_card(person, photo_map.get(pid, {}), show_eth))
    p.append('</div></div>')
    return "".join(p)


def main():
    people = rows(META / "participants.csv")
    imgs = rows(META / "eligible_aligned_images.csv")
    photo_map = collections.defaultdict(dict)
    for r in imgs:
        photo_map[r["participant_id"]][r["angle"]] = r

    eth_n = collections.Counter(p["ethnicity"] for p in people)
    tone_n = collections.Counter(p["skin_tone_category"] for p in people)
    sex_n = collections.Counter(p["gender"] for p in people)
    age_n = collections.Counter(p["age_category"] for p in people)

    p = []
    p.append("""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Dataset, clearly labelled - 50 people / 150 crops</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f5f7fb;color:#1a2335;
 font-family:system-ui,-apple-system,"Segoe UI",sans-serif;line-height:1.5}
.wrap{max-width:1240px;margin:0 auto;padding:26px 20px 80px}
header{background:linear-gradient(120deg,#14356f,#2f6fd6);color:#fff;
 border-radius:16px;padding:24px 28px;margin-bottom:20px;box-shadow:0 6px 18px rgba(20,53,111,.16)}
header h1{margin:0 0 6px;font-size:26px;letter-spacing:-.3px}
header .sub{opacity:.92;font-size:14px;max-width:840px}
header .badge{display:inline-block;background:rgba(255,255,255,.18);
 border:1px solid rgba(255,255,255,.35);padding:3px 11px;border-radius:20px;font-size:12px;margin-top:11px}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:11px;margin-bottom:18px}
.stat{background:#fff;border:1px solid #e2e8f1;border-radius:12px;padding:14px 16px}
.stat .n{font-size:26px;font-weight:750;color:#2f6fd6;line-height:1.1}
.stat .l{font-size:12.5px;font-weight:650;margin-top:3px}
.stat .s{font-size:11px;color:#6d788b;margin-top:2px}
.card{background:#fff;border:1px solid #e2e8f1;border-radius:12px;padding:16px 20px;margin-bottom:18px}
h2{font-size:17px;margin:0 0 4px}
h3{font-size:13px;margin:14px 0 6px;color:#2f6fd6;text-transform:uppercase;letter-spacing:.4px}
table{border-collapse:collapse;width:100%;font-size:12.5px}
th,td{text-align:left;padding:7px 9px;border-bottom:1px solid #edf0f5}
th{background:#f7f9fc;font-size:11px;text-transform:uppercase;letter-spacing:.3px;color:#3b465c}
tr:last-child td{border-bottom:0}
.note{background:#fff8e6;border-left:4px solid #e3a008;padding:11px 15px;
 border-radius:0 8px 8px 0;font-size:13px;margin:12px 0}
.tabs{display:flex;gap:8px;margin:22px 0 18px;flex-wrap:wrap}
.tabs button{background:#fff;border:1px solid #d7e0ee;color:#41506a;
 padding:10px 20px;border-radius:10px;cursor:pointer;font-size:14px;font-weight:700}
.tabs button.on{background:#2f6fd6;color:#fff;border-color:#2f6fd6}
.view{display:none}.view.on{display:block}
.jump{margin:6px 0 16px}
.jump a{display:inline-block;margin:3px 12px 3px 0;color:#2f6fd6;
 text-decoration:none;font-size:12.5px;font-weight:600}
.jump a:hover{text-decoration:underline}
.group{margin:22px 0 30px}
.ghead{border-left:5px solid #2f6fd6;padding-left:13px;display:flex;
 align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:12px}
.ghead h2{margin:0}
.gsub{width:100%;font-size:12px;color:#6d788b}
.chip{font-size:11.5px;padding:3px 10px;border-radius:20px;font-weight:700}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:13px}
.person{background:#fff;border:1px solid #e2e8f1;border-radius:11px;padding:12px 14px}
.pid{font-weight:800;font-size:15px;color:#14356f}
.labels{font-size:11px;color:#69758a;margin:2px 0 9px}
.labels b{color:#1a2335}
.dot{color:#b9c2d2}
.faces{display:flex;gap:7px}
.face{flex:1;min-width:0;text-align:center}
.face img{width:100%;aspect-ratio:1;object-fit:cover;border-radius:7px;
 background:#e2e6ee;display:block;border:1px solid #e2e8f1}
.ang{display:block;font-size:11px;font-weight:700;color:#2f6fd6;margin-top:4px}
.file{display:block;font-size:9px;color:#8a94a6;word-break:break-all;line-height:1.25}
.missing{aspect-ratio:1;background:#eceff5;border-radius:7px;display:flex;
 align-items:center;justify-content:center;font-size:11px;color:#98a2b4}
.key{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:10px}
.key div{font-size:12.5px}
.key b{color:#14356f}
footer{text-align:center;font-size:11.5px;color:#8791a3;margin-top:34px}
@media print{.tabs{display:none}.view{display:block!important}}
</style></head><body><div class="wrap">""")

    p.append("""<header>
<h1>The dataset, properly labelled</h1>
<div class="sub">These are the exact 150 aligned face crops that every model saw.
Each of the 50 people appears from three angles. Nothing here is raw camera
photos: detection and alignment happened first. Use the two tabs to see the
same people either <b>ethnicity wise</b> or <b>skin-tone category wise</b>.</div>
<div class="badge">FINAL RUN &nbsp;&middot;&nbsp; 50 people &nbsp;&middot;&nbsp; 3 angles each &nbsp;&middot;&nbsp; 150 crops</div>
</header>""")

    p.append('<div class="stats">')
    for n, l, s in [
        (len(people), "Participants", "one session each"),
        (len(imgs), "Aligned crops", "112x112, after QC"),
        (len(ETH_ORDER), "Ethnic groups", "10 people each"),
        (3, "Angles per person", "Front / Left / Right"),
        (tone_n["light"], "Light tone", "Monk 1-3"),
        (tone_n["medium"], "Medium tone", "Monk 4-6"),
        (tone_n["dark"], "Dark tone", "Monk 7-10"),
    ]:
        p.append(f'<div class="stat"><div class="n">{n}</div><div class="l">{esc(l)}</div>'
                 f'<div class="s">{esc(s)}</div></div>')
    p.append('</div>')

    # Quick reference tables
    p.append('<div class="card"><h3>Quick reference - how the 50 people are distributed</h3>')
    p.append('<div class="grid" style="grid-template-columns:repeat(auto-fit,minmax(250px,1fr))">')
    for title, counter in [
        ("Ethnicity", eth_n), ("Skin-tone category", tone_n),
        ("Gender", sex_n), ("Age band", age_n),
    ]:
        p.append('<div><table><tr><th>' + esc(title) + '</th><th>People</th><th>Crops</th></tr>')
        for k in (ETH_ORDER if title == "Ethnicity" else
                  TONE_ORDER if title == "Skin-tone category" else sorted(counter)):
            p.append(f'<tr><td>{esc(k)}</td><td>{counter[k]}</td><td>{counter[k]*3}</td></tr>')
        p.append('</table></div>')
    p.append('</div></div>')

    p.append('<div class="note"><b>Read the labels like this:</b> '
             '<code>P003</code> is the anonymous participant ID. '
             '<code>Monk 3</code> is the self-annotated skin tone on a 1-10 scale. '
             '<code>light / medium / dark</code> is the grouping used in the fairness test. '
             'The three photos of one person are kept together as a group; they are never '
             'split across training and testing.</div>')

    # Tabs
    p.append('<div class="tabs">'
             '<button class="on" data-v="eth">Ethnicity wise</button>'
             '<button data-v="tone">Skin-tone category wise</button></div>')

    # ---- View 1: ethnicity ----
    p.append('<div class="view on" id="v-eth">')
    p.append('<div class="card jump"><b>Jump to group:</b><br>')
    for e in ETH_ORDER:
        p.append(f'<a href="#eth-{e.lower()}">{esc(e)} ({eth_n[e]})</a>')
    p.append('</div>')
    colors = ["#2f6fd6", "#0e9f8a", "#d1495b", "#7c4dcc", "#c97a10"]
    for e, col in zip(ETH_ORDER, colors):
        members = sorted((x for x in people if x["ethnicity"] == e),
                         key=lambda x: x["participant_id"])
        p.append(group_block(
            e, f'{len(members)} people x 3 angles = {len(members)*3} crops. '
               f'Every fairness rate for {e} is measured from these crops.',
            members, photo_map, True, f'eth-{e.lower()}', col))
    p.append('</div>')

    # ---- View 2: skin tone category ----
    p.append('<div class="view" id="v-tone">')
    p.append('<div class="card jump"><b>Jump to category:</b><br>')
    for t in TONE_ORDER:
        p.append(f'<a href="#tone-{t}">{esc(t)} ({tone_n[t]})</a>')
    p.append('</div>')
    tone_colors = {"light": "#0e9f8a", "medium": "#2f6fd6", "dark": "#7c4dcc"}
    tone_desc = {
        "light": "Monk 1-3. 8 people only, so results here are based on a small number of people.",
        "medium": "Monk 4-6. This is the largest group and carries most of the statistics.",
        "dark": "Monk 7-10. Only 4 people. Any result here is suggestive, not conclusive.",
    }
    for t in TONE_ORDER:
        members = sorted((x for x in people if x["skin_tone_category"] == t),
                         key=lambda x: (x["ethnicity"], x["participant_id"]))
        p.append(group_block(
            f'{t.capitalize()} skin tone', tone_desc[t],
            members, photo_map, True, f'tone-{t}', tone_colors[t]))
    p.append('</div>')

    # Label key
    p.append('<div class="card"><h3>Label key</h3><div class="key">')
    for b, t in [
        ("Participant ID", "P001 to P050. Anonymous. No real names are stored with the images."),
        ("Ethnicity", "One of five Nepali groups, 10 people in each."),
        ("Front / 3-4 Left / 3-4 Right", "The three angles photographed for every person."),
        ("Monk number", "Self-annotated skin tone on a 1-10 scale (Monk Skin Tone Scale)."),
        ("light / medium / dark", "Monk 1-3 / 4-6 / 7-10. This is the category used in the report."),
        ("Filename", "The exact aligned crop file used by the models."),
    ]:
        p.append(f'<div><b>{esc(b)}</b><br>{esc(t)}</div>')
    p.append('</div></div>')

    p.append('<footer>Built from <code>metadata/participants.csv</code>, '
             '<code>metadata/eligible_aligned_images.csv</code> and the 150 aligned JPEGs. '
             'All images embedded. No model was rerun.</footer>')

    p.append("""</div>
<script>
document.querySelectorAll('.tabs button').forEach(function(b){
  b.onclick=function(){
    document.querySelectorAll('.tabs button').forEach(function(x){x.classList.remove('on');});
    document.querySelectorAll('.view').forEach(function(x){x.classList.remove('on');});
    b.classList.add('on');
    document.getElementById('v-'+b.dataset.v).classList.add('on');
    window.scrollTo({top:0,behavior:'smooth'});
  };
});
</script></body></html>""")

    OUT.write_text("\n".join(p), encoding="utf-8")
    inlined = sum(x.count("data:image/jpeg;base64,") for x in p)
    print(f"wrote {OUT} ({OUT.stat().st_size/1024/1024:.2f} MB)")
    print(f"people={len(people)} crops={len(imgs)} inlined={inlined}")


if __name__ == "__main__":
    main()
