"""Build ANNOTATE.html - a self-contained annotation page.

Why self-contained: the photos live on disk under paths with spaces, brackets
and parentheses. Referencing them from an HTML file works only if the browser
is pointed at the same folder, and breaks the moment the file is moved or the
preview panel serves it from elsewhere. So every photo is downscaled and
embedded as base64 inside the HTML. The result is one file you can double-click
anywhere, on any machine, with no setup.

What the annotator gets, per person:

* the photos, grouped, with the angle read from the filename
* a dropdown to correct an angle - needed only when the filename was wrong
* three dropdowns: ethnicity, sex, age
* an auto-generated unique label ("newar young girl 1", "... 2") so two
  different people who share every descriptor never collapse into one identity

Answers are saved in the browser's localStorage on every change, so the page
can be closed and reopened. "Export CSV" writes the file the pipeline reads.

Run:
    python src/build_annotation_html.py
    python src/build_annotation_html.py --out ANNOTATE.html --max-side 320
"""

from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_roster import PROJECT_ROOT, build  # noqa: E402
from import_annotation import match, read_annotation  # noqa: E402

EXTRACTED = PROJECT_ROOT / "data" / "raw" / "extracted"
PARTICIPANTS_CSV = PROJECT_ROOT / "metadata" / "participants.csv"


def annotated_ids() -> set[str]:
    """Participant IDs that already have a row in metadata/participants.csv."""
    if not PARTICIPANTS_CSV.exists():
        return set()
    with PARTICIPANTS_CSV.open(newline="", encoding="utf-8-sig") as handle:
        return {
            (row.get("participant_id") or "").strip()
            for row in csv.DictReader(handle)
            if (row.get("participant_id") or "").strip()
        }

def seed_from_participants() -> dict:
    """Existing answers from metadata/participants.csv, shaped like an export.

    Returned in the same form ``match()`` produces so ``collect()`` does not need
    to know where the answers came from. ``_photos`` is empty on purpose: angle
    corrections are already applied to the roster from ``photo_angles.csv``, so
    there is nothing to override here.
    """
    if not PARTICIPANTS_CSV.exists():
        return {}
    seeded: dict = {}
    with PARTICIPANTS_CSV.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            pid = (row.get("participant_id") or "").strip()
            if not pid:
                continue
            seeded[pid] = {
                "ethnicity": (row.get("ethnicity") or "").strip(),
                "gender": (row.get("gender") or "").strip(),
                "age_category": (row.get("age_category") or "").strip(),
                "skin_tone_monk": (row.get("skin_tone_monk") or "").strip(),
                "_photos": {},
            }
    return seeded


#: The five groups as the annotator asked for them. Tamang and Rai are merged
#: into one label because both are represented by a single participant pair.
ETHNICITY_OPTIONS = ("Newar", "Madheshi", "Brahmin", "Chettri", "Tamang_Rai")

SEX_OPTIONS = ("Female", "Male", "Other")

AGE_OPTIONS = ("young", "adult", "old")

#: Monk Skin Tone scale, recorded from what the participant says about
#: themselves - never judged from the photograph. Deliberately optional: it does
#: not gate the "done" state, because the cohort collected before this field
#: existed has no values and a required field would mark every one of them
#: incomplete. "unknown" is an explicit answer so that a blank is never silently
#: read as a value.
MONK_OPTIONS = tuple(str(value) for value in range(1, 11)) + ("unknown",)

ANGLE_OPTIONS = ("Front", "3-4 Left", "3-4 Right", "From Top", "Exclude")

#: Words in a filename that imply a descriptor. Used only to show a hint the
#: annotator may apply with one click - never applied automatically, because
#: ethnicity must come from the participant, not from a filename.
ETHNICITY_HINTS = {
    "brahmin": "Brahmin",
    "bahun": "Brahmin",
    "chetri": "Chettri",
    "chhetri": "Chettri",
    "newar": "Newar",
    "newari": "Newar",
    "madheshi": "Madheshi",
    "madhesi": "Madheshi",
    "tamang": "Tamang_Rai",
    "rai": "Tamang_Rai",
}
AGE_HINTS = {
    "young": "young",
    "girl": "young",
    "boy": "young",
    "adult": "adult",
    "old": "old",
    "elder": "old",
}
SEX_HINTS = {
    "male": "Male",
    "man": "Male",
    "boy": "Male",
    "father": "Male",
    "female": "Female",
    "woman": "Female",
    "girl": "Female",
    "mom": "Female",
    "mother": "Female",
}


def resolve_path(item: dict) -> Path:
    """Where a roster entry actually sits on disk."""
    raw = item["path"].replace("\\", "/")
    candidate = PROJECT_ROOT / raw
    if candidate.exists():
        return candidate
    # imported entries record the zip-internal path, not the extracted one
    nested = EXTRACTED / raw
    if nested.exists():
        return nested
    return candidate


def thumbnail(path: Path, max_side: int, quality: int) -> str:
    """Return a data-URI JPEG, or an empty string if the file will not open."""
    try:
        from PIL import Image

        with Image.open(path) as image:
            image = image.convert("RGB")
            image.thumbnail((max_side, max_side), Image.LANCZOS)
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=quality, optimize=True)
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{encoded}"
    except Exception as error:  # noqa: BLE001 - a broken photo must not stop the build
        print(f"  ! could not embed {path.name}: {error}")
        return ""


def hints_for(label: str) -> dict:
    """Descriptor words found in a person's label, for the one-click hint."""
    words = label.casefold().replace("_", " ").split()
    hint: dict[str, str] = {}
    for word in words:
        if word in ETHNICITY_HINTS and "ethnicity" not in hint:
            hint["ethnicity"] = ETHNICITY_HINTS[word]
        if word in AGE_HINTS and "age" not in hint:
            hint["age"] = AGE_HINTS[word]
        if word in SEX_HINTS and "sex" not in hint:
            hint["sex"] = SEX_HINTS[word]
    return hint


def collect(people: list[dict], pairs: dict, max_side: int, quality: int) -> tuple[list[dict], dict]:
    """One record per person, photos embedded, plus any answers already given."""
    payload: list[dict] = []
    seed: dict = {}
    total_photos = 0

    for record in people:
        photos = []
        for item in record["files"]:
            path = resolve_path(item)
            data = thumbnail(path, max_side, quality)
            if not data:
                continue
            photos.append(
                {
                    "src": data,
                    "angle": item["angle"] or "Front",
                    "file": Path(item["path"]).name,
                }
            )
        total_photos += len(photos)

        # an imported participant's label is a person's real name; the others
        # are descriptive. Keep the difference visible to the annotator.
        original = record["label"]
        if record["pool"] == "imported" and original.startswith("P0"):
            original = ""

        payload.append(
            {
                "id": record["id"],
                "original": original,
                "pool": record["pool"],
                "hint": hints_for(record["label"]),
                "photos": photos,
            }
        )

        # carry across answers from a previous export, keyed by photo name so a
        # renumbering cannot attach them to the wrong face
        row = pairs.get(record["id"])
        if row:
            angles = {}
            for index, photo in enumerate(photos):
                chosen = row["_photos"].get(photo["file"])
                if chosen and chosen != photo["angle"]:
                    angles[str(index)] = chosen
            seed[record["id"]] = {
                "ethnicity": row.get("ethnicity", "").strip(),
                "sex": row.get("gender", "").strip(),
                "age": row.get("age_category", "").strip(),
                "monk": row.get("skin_tone_monk", "").strip(),
                "angles": angles,
                "confirmed": False,
            }

        print(f"  {record['id']}  {len(photos)} photo(s)  {record['label']}")

    print(f"\n{len(payload)} people, {total_photos} photos embedded, {len(seed)} pre-filled")
    return payload, seed


CSS = """
:root{
  --bg:#f6f7f9; --card:#ffffff; --ink:#1a2230; --muted:#6b7789;
  --line:#e2e6ec; --accent:#2f6fed; --accent-soft:#eaf1ff;
  --ok:#1f9d5c; --ok-soft:#e6f6ee; --warn:#b4541a; --warn-soft:#fdf0e6;
  --shadow:0 1px 2px rgba(20,30,50,.06),0 6px 18px rgba(20,30,50,.05);
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
  font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif}
h1{font-size:19px;margin:0;font-weight:650;letter-spacing:-.01em}
.bar{position:sticky;top:0;z-index:40;background:rgba(255,255,255,.94);
  backdrop-filter:blur(10px);border-bottom:1px solid var(--line)}
.bar-in{max-width:1180px;margin:0 auto;padding:12px 20px;display:flex;
  align-items:center;gap:16px;flex-wrap:wrap}
.progress{flex:1;min-width:180px}
.track{height:7px;background:#e8ecf2;border-radius:99px;overflow:hidden}
.fill{height:100%;width:0;background:var(--accent);transition:width .25s ease}
.count{font-size:12.5px;color:var(--muted);margin-top:5px;font-variant-numeric:tabular-nums}
button{font:inherit;cursor:pointer;border-radius:9px;border:1px solid var(--line);
  background:#fff;padding:8px 14px;color:var(--ink);transition:.15s}
button:hover{border-color:#c8d1de;background:#fbfcfe}
button.primary{background:var(--accent);border-color:var(--accent);color:#fff;font-weight:600}
button.primary:hover{background:#2560d8}
button.ghost{background:transparent;border-color:transparent;color:var(--muted)}
button.ghost:hover{background:#eef1f6;color:var(--ink)}
.seg{display:flex;border:1px solid var(--line);border-radius:9px;overflow:hidden;background:#fff}
.seg button{border:0;border-radius:0;padding:7px 13px;font-size:13.5px;color:var(--muted)}
.seg button.on{background:var(--accent-soft);color:var(--accent);font-weight:600}
.wrap{max-width:1180px;margin:0 auto;padding:20px}
.note{background:#fff;border:1px solid var(--line);border-radius:12px;padding:14px 18px;
  margin-bottom:18px;font-size:13.5px;color:var(--muted);box-shadow:var(--shadow)}
.note b{color:var(--ink)}
.note ul{margin:8px 0 0;padding-left:18px}
.note li{margin:3px 0}
.grid{display:grid;gap:16px;grid-template-columns:repeat(auto-fill,minmax(430px,1fr))}
/* grouped mode: the outer container stops being a grid so the section
   headings can sit between full-width rows of cards */
#grid.grouped{display:block}
.grouphead{display:flex;align-items:baseline;gap:12px;margin:30px 0 12px;
  padding-bottom:8px;border-bottom:2px solid var(--line)}
#grid.grouped > .grouphead:first-child{margin-top:2px}
.grouphead h2{font-size:16px;margin:0;letter-spacing:.2px}
.grouphead .gcount{color:var(--muted);font-size:12.5px;margin-left:auto}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;
  padding:14px;box-shadow:var(--shadow);transition:.18s}
.card.done{border-color:#bfe4d0;background:linear-gradient(0deg,var(--ok-soft),var(--ok-soft)) content-box,#fff}
.card.hidden{display:none}
.head{display:flex;align-items:center;gap:9px;margin-bottom:11px}
.pid{font-weight:700;font-size:14.5px;font-variant-numeric:tabular-nums}
.orig{font-size:12px;color:var(--muted);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.tag{margin-left:auto;font-size:11px;padding:3px 9px;border-radius:99px;
  background:#eef1f6;color:var(--muted);white-space:nowrap;font-weight:600}
.card.done .tag{background:#d6f0e2;color:var(--ok)}
.photos{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:12px}
figure{margin:0;width:104px}
figure img{width:104px;height:104px;object-fit:cover;border-radius:9px;
  border:1px solid var(--line);display:block;cursor:zoom-in;background:#f0f2f5}
figure img:hover{border-color:var(--accent)}
figcaption{margin-top:4px}
.angle{width:100%;font:inherit;font-size:11px;color:var(--muted);border:1px solid transparent;
  border-radius:6px;background:#f4f6f9;padding:3px 4px;cursor:pointer}
.angle:hover{border-color:var(--line)}
.angle.changed{background:var(--warn-soft);color:var(--warn);font-weight:600}
.fields{display:grid;grid-template-columns:1fr 1fr;gap:9px}
.field label{display:block;font-size:11px;color:var(--muted);margin-bottom:3px;font-weight:600;
  text-transform:uppercase;letter-spacing:.03em}
.field label .opt{font-weight:400;text-transform:none;letter-spacing:0;opacity:.7}
.field select{width:100%;font:inherit;font-size:13.5px;padding:7px 8px;border-radius:8px;
  border:1px solid var(--line);background:#fff;color:var(--ink)}
.field select:focus{outline:2px solid var(--accent-soft);border-color:var(--accent)}
.field select.empty{color:#9aa6b6}
.result{margin-top:11px;display:flex;align-items:center;gap:9px;flex-wrap:wrap;
  padding-top:11px;border-top:1px dashed var(--line)}
.result .lbl{font-size:13.5px;font-weight:650;color:var(--accent);font-family:ui-monospace,Menlo,monospace}
.result .lbl.pending{color:#9aa6b6;font-weight:500;font-family:inherit}
.result .num{font-size:11px;color:var(--muted)}
.hint{margin-left:auto;font-size:11.5px;color:var(--muted);display:flex;align-items:center;gap:6px}
.hint code{background:#f4f6f9;padding:2px 6px;border-radius:5px;font-size:11px}
.hint button{padding:4px 9px;font-size:11.5px;border-radius:7px}
.modal{position:fixed;inset:0;background:rgba(12,18,28,.82);display:none;
  align-items:center;justify-content:center;z-index:100;padding:30px}
.modal.on{display:flex}
.modal img{max-width:min(92vw,900px);max-height:88vh;border-radius:12px}
.empty{text-align:center;color:var(--muted);padding:50px 20px}
@media(max-width:520px){.grid{grid-template-columns:1fr}.fields{grid-template-columns:1fr}}
"""

JS = """
const DATA = window.__PEOPLE__;
const ETH = window.__ETH__, SEX = window.__SEX__, AGE = window.__AGE__, ANG = window.__ANG__,
      MONK = window.__MONK__;
const KEY = 'fusemachine_annotation_v2';
// when true the cards are rendered in one section per ethnicity
const GROUP = !!window.__GROUP__;

// answers already exported are baked in as a starting point; anything saved in
// this browser since then wins over them
let state = Object.assign({}, window.__SEED__ || {}, load());
let filter = 'all';

function load(){
  try{ return JSON.parse(localStorage.getItem(KEY)) || {}; }catch(e){ return {}; }
}
function save(){
  localStorage.setItem(KEY, JSON.stringify(state));
  document.getElementById('count').textContent = done() + ' / ' + DATA.length + ' annotated';
  document.getElementById('fill').style.width = (100*done()/DATA.length) + '%';
}
function rec(id){
  if(!state[id]) state[id] = {ethnicity:'', sex:'', age:'', monk:'', angles:{}, confirmed:false};
  return state[id];
}
function done(){
  return DATA.filter(p => { const r = state[p.id]; return r && r.ethnicity && r.sex && r.age; }).length;
}

// girl/boy for the young, woman/man otherwise - matches the wording already
// used in the filenames (chetri girl, newar old woman).
function sexWord(sex, age){
  if(!sex) return '';
  if(age === 'young') return sex === 'Female' ? 'girl' : 'boy';
  return sex === 'Female' ? 'woman' : 'man';
}
function baseLabel(r){
  if(!r.ethnicity || !r.sex || !r.age) return '';
  const eth = r.ethnicity.toLowerCase().replace(/_/g,' ');
  return eth + ' ' + r.age + ' ' + sexWord(r.sex, r.age);
}

// two different people with the same descriptor must not share a label, so
// each gets a running number in roster order
function labels(){
  const seen = {}, out = {};
  DATA.forEach(p => {
    const b = baseLabel(rec(p.id));
    if(!b){ out[p.id] = ''; return; }
    seen[b] = (seen[b] || 0) + 1;
    out[p.id] = b + ' ' + seen[b];
  });
  return out;
}

function opts(list, current, blank){
  let html = '<option value=""' + (current ? '' : ' selected') + '>' + blank + '</option>';
  list.forEach(v => {
    html += '<option value="' + v + '"' + (v === current ? ' selected' : '') + '>' + v + '</option>';
  });
  return html;
}

function render(){
  const grid = document.getElementById('grid');
  const L = labels();
  const card = p => {
    const r = rec(p.id);
    const complete = r.ethnicity && r.sex && r.age;
    const hint = p.hint || {};
    const hintText = ['ethnicity','sex','age'].map(k => hint[k]).filter(Boolean).join(' / ');
    const hintBtn = hintText
      ? '<span class="hint">filename: <code>' + hintText + '</code>' +
        '<button data-apply="' + p.id + '">apply</button></span>'
      : '';
    const photos = p.photos.map((ph, i) => {
      const changed = r.angles[i] && r.angles[i] !== ph.angle;
      return '<figure>' +
        '<img src="' + ph.src + '" data-zoom="1" alt="' + p.id + ' angle ' + (i+1) + '">' +
        '<figcaption><select class="angle' + (changed ? ' changed' : '') +
          '" data-id="' + p.id + '" data-i="' + i + '">' +
          opts(ANG, r.angles[i] || ph.angle, '') +
        '</select></figcaption></figure>';
    }).join('');
    return '<article class="card' + (complete ? ' done' : '') + '" data-id="' + p.id +
        '" data-done="' + (complete ? '1' : '0') + '">' +
      '<div class="head"><span class="pid">' + p.id + '</span>' +
        (p.original ? '<span class="orig">' + p.original + '</span>' : '') +
        '<span class="tag">' + (complete ? 'done' : 'incomplete') + '</span></div>' +
      '<div class="photos">' + photos + '</div>' +
      '<div class="fields">' +
        '<div class="field"><label>Ethnicity</label><select data-id="' + p.id + '" data-k="ethnicity" class="' +
          (r.ethnicity ? '' : 'empty') + '">' + opts(ETH, r.ethnicity, 'choose...') + '</select></div>' +
        '<div class="field"><label>Sex</label><select data-id="' + p.id + '" data-k="sex" class="' +
          (r.sex ? '' : 'empty') + '">' + opts(SEX, r.sex, 'choose...') + '</select></div>' +
        '<div class="field"><label>Age</label><select data-id="' + p.id + '" data-k="age" class="' +
          (r.age ? '' : 'empty') + '">' + opts(AGE, r.age, 'choose...') + '</select></div>' +
        '<div class="field"><label>Monk skin tone <span class="opt">optional</span></label>' +
          '<select data-id="' + p.id + '" data-k="monk" class="' + (r.monk ? '' : 'empty') + '">' +
          opts(MONK, r.monk, 'not recorded') + '</select></div>' +
      '</div>' +
      '<div class="result">' +
        (L[p.id]
          ? '<span class="lbl">' + L[p.id] + '</span><span class="num">unique label</span>'
          : '<span class="lbl pending">fill all three to get a unique label</span>') +
        hintBtn +
      '</div>' +
    '</article>';
  };

  grid.classList.toggle('grouped', !!GROUP);

  if(!GROUP){
    grid.innerHTML = DATA.map(card).join('');
  } else {
    // section per ethnicity, in the canonical order; anyone whose ethnicity is
    // still blank collects at the end so an unfinished row cannot hide
    const buckets = {};
    DATA.forEach(p => {
      const key = rec(p.id).ethnicity || '__none__';
      (buckets[key] = buckets[key] || []).push(p);
    });
    const order = ETH.concat(['__none__']);
    let markup = '';
    order.forEach(key => {
      const items = buckets[key];
      if(!items || !items.length) return;
      const photos = items.reduce((n, p) => n + p.photos.length, 0);
      const name = key === '__none__' ? 'Ethnicity not set' : key;
      markup += '<div class="grouphead"><h2>' + name + '</h2>' +
        '<span class="gcount">' + items.length +
        (items.length === 1 ? ' person' : ' people') + ' &middot; ' + photos +
        (photos === 1 ? ' photo' : ' photos') + '</span></div>';
      markup += '<div class="grid">' + items.map(card).join('') + '</div>';
    });
    grid.innerHTML = markup;
  }
  applyFilter();
  save();
}

function applyFilter(){
  let shown = 0;
  document.querySelectorAll('.card').forEach(card => {
    const isDone = card.dataset.done === '1';
    const match = filter === 'all' || (filter === 'todo' && !isDone) || (filter === 'done' && isDone);
    card.classList.toggle('hidden', !match);
    if(match) shown++;
  });
  document.getElementById('empty').style.display = shown ? 'none' : 'block';
}

document.addEventListener('change', event => {
  const el = event.target;
  if(el.dataset.k){
    rec(el.dataset.id)[el.dataset.k] = el.value;
    render();
  } else if(el.classList.contains('angle')){
    const r = rec(el.dataset.id);
    const p = DATA.find(x => x.id === el.dataset.id);
    const original = p.photos[Number(el.dataset.i)].angle;
    if(el.value === original) delete r.angles[el.dataset.i];
    else r.angles[el.dataset.i] = el.value;
    render();
  }
});

document.addEventListener('click', event => {
  const zoom = event.target.closest('[data-zoom]');
  if(zoom){
    const modal = document.getElementById('modal');
    document.getElementById('modalimg').src = zoom.src;
    modal.classList.add('on');
    return;
  }
  const apply = event.target.closest('[data-apply]');
  if(apply){
    const id = apply.dataset.apply;
    const hint = DATA.find(x => x.id === id).hint;
    const r = rec(id);
    if(hint.ethnicity) r.ethnicity = hint.ethnicity;
    if(hint.sex) r.sex = hint.sex;
    if(hint.age) r.age = hint.age;
    render();
  }
});

document.getElementById('modal').addEventListener('click', e => {
  if(e.target.id !== 'modalimg') e.currentTarget.classList.remove('on');
});

document.querySelectorAll('.seg button').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.seg button').forEach(b => b.classList.remove('on'));
    btn.classList.add('on');
    filter = btn.dataset.f;
    applyFilter();
  });
});

document.getElementById('export').addEventListener('click', () => {
  const L = labels();
  // Column names match metadata/participants.csv so the file drops straight
  // into merge_demographics.py without a conversion step.
  const head = ['participant_id','unique_label','ethnicity','gender','age_category',
                'skin_tone_monk','consent','self_reported','notes'];
  const rows = DATA.map(p => {
    const r = rec(p.id);
    const photos = p.photos.map((ph, i) => {
      const angle = r.angles[i] || ph.angle;
      return ph.file + '=' + angle;
    }).join(' | ');
    return [p.id, L[p.id] || '', r.ethnicity || '', r.sex || '', r.age || '',
            r.monk || '', 'yes', 'yes', 'photos: ' + photos];
  });
  const csv = [head, ...rows]
    .map(row => row.map(cell => '"' + String(cell).replace(/"/g,'""') + '"').join(','))
    .join('\\r\\n');
  const blob = new Blob(['\\ufeff' + csv], {type:'text/csv;charset=utf-8;'});
  const link = document.createElement('a');
  link.href = URL.createObjectURL(blob);
  link.download = 'annotation.csv';
  link.click();
  URL.revokeObjectURL(link.href);
});

document.getElementById('reset').addEventListener('click', () => {
  if(!confirm('Clear every answer on this page? This cannot be undone.')) return;
  state = {};
  localStorage.removeItem(KEY);
  render();
});

document.getElementById('search').addEventListener('input', e => {
  const q = e.target.value.trim().toLowerCase();
  document.querySelectorAll('.card').forEach(card => {
    const id = card.dataset.id.toLowerCase();
    const orig = (card.querySelector('.orig') || {}).textContent || '';
    card.classList.toggle('hidden', q && !id.includes(q) && !orig.toLowerCase().includes(q));
  });
  // in grouped mode, drop a heading whose whole section was filtered out
  if(GROUP){
    document.querySelectorAll('.grouphead').forEach(head => {
      const section = head.nextElementSibling;
      const any = section && section.querySelector('.card:not(.hidden)');
      head.style.display = any ? '' : 'none';
      if(section) section.style.display = any ? '' : 'none';
    });
  }
});

render();
"""


def html(payload: list[dict], seed: dict, group: bool = False) -> str:
    data = json.dumps(payload, ensure_ascii=False)
    seed_json = json.dumps(seed, ensure_ascii=False)
    title = "Participants by ethnicity" if group else "Annotate participants"
    return (
        "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n"
        "<meta charset=\"utf-8\">\n"
        "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">\n"
        f"<title>{title}</title>\n"
        f"<style>{CSS}</style>\n</head>\n<body>\n"
        '<div class="bar"><div class="bar-in">\n'
        f"  <h1>{title}</h1>\n"
        '  <div class="progress"><div class="track"><div class="fill" id="fill"></div></div>\n'
        '    <div class="count" id="count"></div></div>\n'
        '  <div class="seg">\n'
        '    <button data-f="all" class="on">All</button>\n'
        '    <button data-f="todo">To do</button>\n'
        '    <button data-f="done">Done</button>\n'
        "  </div>\n"
        '  <input id="search" placeholder="search id or name"\n'
        '    style="font:inherit;font-size:13.5px;padding:8px 11px;border:1px solid var(--line);'
        'border-radius:9px;width:170px">\n'
        '  <button class="primary" id="export">Export CSV</button>\n'
        '  <button class="ghost" id="reset">Reset</button>\n'
        "</div></div>\n"
        '<div class="wrap">\n'
        '  <div class="note">\n'
        "    <b>Three dropdowns per person.</b> Photos are already labelled with their angle &mdash;\n"
        "    change an angle only if it is wrong.\n"
        "    <ul>\n"
        "      <li><b>Ethnicity</b> must be what the participant told you. Never judge it from the face.</li>\n"
        "      <li><b>Age</b> is a band: young, adult, old.</li>\n"
        "      <li><b>Monk skin tone</b> (1-10) is optional, and must be the participant's "
        "own answer about themselves - never judged from the photograph. If they would "
        "rather not say, leave it as <i>not recorded</i> instead of guessing.</li>\n"
        "      <li><b>The unique label</b> appears once all three are set, e.g.\n"
        "      <code>newar young girl 1</code>. Two different people with identical answers\n"
        "      get <code>1</code> and <code>2</code>, so they never merge into one identity.</li>\n"
        "      <li>Answers save automatically in this browser. Finish, then press <b>Export CSV</b>.</li>\n"
        "    </ul>\n"
        "  </div>\n"
        '  <div class="grid" id="grid"></div>\n'
        '  <div class="empty" id="empty" style="display:none">Nothing in this filter.</div>\n'
        "</div>\n"
        '<div class="modal" id="modal"><img id="modalimg" alt="enlarged"></div>\n'
        "<script>\n"
        f"window.__PEOPLE__ = {data};\n"
        f"window.__SEED__ = {seed_json};\n"
        f"window.__ETH__ = {json.dumps(list(ETHNICITY_OPTIONS))};\n"
        f"window.__SEX__ = {json.dumps(list(SEX_OPTIONS))};\n"
        f"window.__MONK__ = {json.dumps(list(MONK_OPTIONS))};\n"
        f"window.__AGE__ = {json.dumps(list(AGE_OPTIONS))};\n"        f"window.__ANG__ = {json.dumps(list(ANGLE_OPTIONS))};\n"
        f"window.__GROUP__ = {json.dumps(bool(group))};\n"
        f"{JS}\n"
        "</script>\n</body>\n</html>\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "ANNOTATE.html")
    parser.add_argument("--max-side", type=int, default=320,
                        help="longest side of each embedded thumbnail, in pixels")
    parser.add_argument("--quality", type=int, default=72,
                        help="JPEG quality of the embedded thumbnails")
    parser.add_argument("--from-csv", type=Path, default=None,
                        help="pre-fill the page with answers from an earlier annotation export")
    parser.add_argument("--only-new", action="store_true",
                        help="show only people not yet in metadata/participants.csv, so a "
                             "batch can be annotated without re-exporting everyone")
    parser.add_argument("--group", action="store_true",
                        help="render one section per ethnicity instead of a flat list")
    args = parser.parse_args()

    people = build()

    if args.only_new:
        already = annotated_ids()
        before = len(people)
        people = [p for p in people if p["id"] not in already]
        print(f"--only-new: {len(people)} of {before} people still need annotating")
        if not people:
            print("nothing to annotate - every person in the roster already has a row")
            return 0
    pairs: dict = {}
    if args.from_csv:
        rows = read_annotation(args.from_csv)
        pairs, _ = match(people, rows)
        print(f"pre-filling from {args.from_csv.name}: {len(pairs)} matched")
    else:
        # With no export supplied, start from the canonical participant table so
        # the page opens showing what has already been recorded. Otherwise every
        # already-annotated person looks blank and the annotator has to redo 48
        # people to reach a state the project is already in.
        pairs = seed_from_participants()
        print(f"pre-filling from metadata/participants.csv: {len(pairs)} matched")

    print("Collecting people and embedding photos...")
    payload, seed = collect(people, pairs, args.max_side, args.quality)

    document = html(payload, seed, group=args.group)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(document, encoding="utf-8")
    size = args.out.stat().st_size / (1024 * 1024)
    print(f"written {args.out}  ({size:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
