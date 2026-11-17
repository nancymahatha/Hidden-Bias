#!/usr/bin/env python3
"""Build a visual, editable dataset overview HTML."""
from pathlib import Path
import csv
import json

ROOT = Path(__file__).resolve().parent.parent
PARTICIPANTS = ROOT / "metadata" / "participants.csv"
OUT = ROOT / "DATASET_GALLERY_50.html"

ETH_COLORS = {
    "Chettri": "#0d6efd",
    "Brahmin": "#6610f2",
    "Newar": "#0dcaf0",
    "Madheshi": "#fd7e14",
    "Tamang_Rai": "#20c997",
}

ETH_BG = {
    "Chettri": "#e7f1ff",
    "Brahmin": "#f0e7ff",
    "Newar": "#e7fcff",
    "Madheshi": "#fff3e0",
    "Tamang_Rai": "#e7faf3",
}


def load():
    rows = []
    with PARTICIPANTS.open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows.append(r)
    return rows


def build_html():
    rows = load()
    by_eth = {}
    for r in rows:
        by_eth.setdefault(r["ethnicity"], []).append(r)

    stats = {}
    for eth, members in by_eth.items():
        stats[eth] = {
            "n": len(members),
            "male": sum(1 for m in members if m["gender"] == "Male"),
            "female": sum(1 for m in members if m["gender"] == "Female"),
            "young": sum(1 for m in members if m["age_category"] == "young"),
            "adult": sum(1 for m in members if m["age_category"] == "adult"),
            "old": sum(1 for m in members if m["age_category"] == "old"),
        }

    participants_js = []
    for r in rows:
        pid = r["participant_id"]
        participants_js.append({
            "id": pid,
            "ethnicity": r["ethnicity"],
            "gender": r["gender"],
            "age_category": r["age_category"],
            "notes": r["notes"],
            "img": f"data/raw/extracted/Front/{pid}_front.jpg",
        })

    # Build gallery sections
    sections = []
    for eth in sorted(by_eth.keys(), key=lambda e: -len(by_eth[e])):
        members = by_eth[eth]
        s = stats[eth]
        cards = []
        for p in members:
            pid = p["participant_id"]
            img_path = f"data/raw/extracted/Front/{pid}_front.jpg"
            eth_opts = "\n".join(
                f'<option value="{e}" {"selected" if e == p["ethnicity"] else ""}>{e}</option>'
                for e in ["Chettri", "Brahmin", "Newar", "Madheshi", "Tamang_Rai"]
            )
            gen_opts = "\n".join(
                f'<option value="{g}" {"selected" if g == p["gender"] else ""}>{g}</option>'
                for g in ["Male", "Female"]
            )
            age_opts = "\n".join(
                f'<option value="{a}" {"selected" if a == p["age_category"] else ""}>{a}</option>'
                for a in ["young", "adult", "old"]
            )
            cards.append(
                f'<div class="card" data-id="{pid}" data-eth="{p["ethnicity"]}" data-gender="{p["gender"]}" data-age="{p["age_category"]}">\n'
                f'  <div class="unsaved" id="dot-{pid}"></div>\n'
                f'  <img class="card-img" src="{img_path}" alt="{pid}" onerror="this.style.opacity=0.3">\n'
                f'  <div class="card-id">{pid}</div>\n'
                f'  <div class="card-field"><label>Ethnicity</label><select onchange="mark(\'{pid}\')" id="eth-{pid}">{eth_opts}</select></div>\n'
                f'  <div class="card-field"><label>Gender</label><select onchange="mark(\'{pid}\')" id="gen-{pid}">{gen_opts}</select></div>\n'
                f'  <div class="card-field"><label>Age</label><select onchange="mark(\'{pid}\')" id="age-{pid}">{age_opts}</select></div>\n'
                f'  <div class="card-field"><label>Notes</label><input type="text" value="{p["notes"]}" id="note-{pid}" oninput="mark(\'{pid}\')"></div>\n'
                f'</div>\n'
            )

        sections.append(
            f'<div class="eth-section" data-eth="{eth}">\n'
            f'  <div class="eth-header" style="background:{ETH_BG.get(eth, "#fff")};border-color:{ETH_COLORS.get(eth, "#ccc")}" onclick="toggle(this)">\n'
            f'    <div class="eth-title"><span style="color:{ETH_COLORS.get(eth, "#333")}">{eth}</span><span class="eth-badge">{s["n"]}</span></div>\n'
            f'    <div class="eth-stats">M{s["male"]} F{s["female"]} · Y{s["young"]} A{s["adult"]} O{s["old"]}</div>\n'
            f'  </div>\n'
            f'  <div class="eth-body">\n'
            f'    {"".join(cards)}\n'
            f'  </div>\n'
            f'</div>\n'
        )

    all_json = json.dumps(participants_js)

    # Build JS separately to avoid f-string brace conflicts
    js_code = """
const ALL = """ + all_json + """;
let changed = new Set();

function toggle(hdr) {
  const body = hdr.nextElementSibling;
  body.style.display = body.style.display === 'none' ? 'grid' : 'none';
}

function expandAll() {
  document.querySelectorAll('.eth-body').forEach(b => b.style.display = 'grid');
}
function collapseAll() {
  document.querySelectorAll('.eth-body').forEach(b => b.style.display = 'none');
}

function mark(id) {
  changed.add(id);
  const dot = document.getElementById('dot-' + id);
  if (dot) dot.classList.add('show');
}

function filterAll() {
  const q = document.getElementById('search').value.toLowerCase();
  const ethF = document.getElementById('filter-eth').value;
  const genF = document.getElementById('filter-gender').value;
  const ageF = document.getElementById('filter-age').value;

  document.querySelectorAll('.eth-section').forEach(sec => {
    const eth = sec.dataset.eth;
    const showEth = !ethF || eth === ethF;
    sec.style.display = showEth ? '' : 'none';
    if (!showEth) return;

    sec.querySelectorAll('.card').forEach(card => {
      const id = card.dataset.id.toLowerCase();
      const note = card.querySelector('input[type="text"]').value.toLowerCase();
      const gender = document.getElementById('gen-' + card.dataset.id).value;
      const age = document.getElementById('age-' + card.dataset.id).value;
      const match = (!q || id.includes(q) || note.includes(q))
        && (!genF || gender === genF)
        && (!ageF || age === ageF);
      card.style.display = match ? '' : 'none';
    });
  });
  updateOverallStats();
}

function updateOverallStats() {
  const visible = [...document.querySelectorAll('.card')].filter(c => c.style.display !== 'none');
  const stats = document.getElementById('overall-stats');
  let male=0, female=0, young=0, adult=0, old=0;
  for (const c of visible) {
    if (c.dataset.gender === 'Male') male++; else female++;
    if (c.dataset.age === 'young') young++;
    else if (c.dataset.age === 'adult') adult++;
    else if (c.dataset.age === 'old') old++;
  }
  stats.innerHTML = `
    <div class="stat-pill"><div class="num">${visible.length}</div><div class="lbl">Visible</div></div>
    <div class="stat-pill"><div class="num">${male}</div><div class="lbl">Male</div></div>
    <div class="stat-pill"><div class="num">${female}</div><div class="lbl">Female</div></div>
    <div class="stat-pill"><div class="num">${young}</div><div class="lbl">Young</div></div>
    <div class="stat-pill"><div class="num">${adult}</div><div class="lbl">Adult</div></div>
    <div class="stat-pill"><div class="num">${old}</div><div class="lbl">Old</div></div>
  `;
}

function showToast(msg, isError) {
  const t = document.getElementById('toast');
  t.textContent = msg;
  t.className = 'toast show' + (isError ? ' error' : '');
  setTimeout(() => t.classList.remove('show'), 2500);
}

function saveChanges() {
  if (!changed.size) { showToast('No changes to save'); return; }
  downloadCSV();
  changed.clear();
  document.querySelectorAll('.unsaved').forEach(d => d.classList.remove('show'));
  showToast('Changes saved! CSV downloaded.');
}

function downloadCSV() {
  const rows = ALL.map(p => ({
    participant_id: p.id,
    ethnicity: document.getElementById('eth-' + p.id).value,
    gender: document.getElementById('gen-' + p.id).value,
    age_category: document.getElementById('age-' + p.id).value,
    notes: document.getElementById('note-' + p.id).value,
  }));
  const header = 'participant_id,ethnicity,gender,age_category,notes\\n';
  const csv = header + rows.map(r => `${r.participant_id},${r.ethnicity},${r.gender},${r.age_category},"${r.notes}"`).join('\\n');
  const blob = new Blob([csv], {type: 'text/csv'});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'participants_edited.csv';
  a.click();
}

updateOverallStats();
"""

    html_doc = (
        '<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="UTF-8">\n'
        '<title>Dataset Gallery — 50 Participants</title>\n'
        '<style>\n'
        '  * { box-sizing: border-box; margin: 0; padding: 0; }\n'
        '  body { font-family: "Segoe UI", system-ui, -apple-system, sans-serif; background: #f0f2f5; color: #1a1a2e; padding: 20px; padding-bottom: 80px; }\n'
        '  h1 { font-size: 26px; margin-bottom: 6px; }\n'
        '  .subtitle { color: #666; font-size: 14px; margin-bottom: 18px; }\n'
        '  .top-bar { display: flex; gap: 12px; flex-wrap: wrap; align-items: center; margin-bottom: 18px; }\n'
        '  .top-bar input, .top-bar select { padding: 8px 12px; border: 1px solid #d0d4dc; border-radius: 8px; font-size: 13px; background: #fff; }\n'
        '  .top-bar button { padding: 8px 16px; border: none; border-radius: 8px; background: #2d6cdf; color: #fff; font-size: 13px; cursor: pointer; }\n'
        '  .top-bar button:hover { background: #1a5bc4; }\n'
        '  .overall-stats { display: flex; gap: 12px; flex-wrap: wrap; margin-bottom: 22px; }\n'
        '  .stat-pill { background: #fff; border-radius: 10px; padding: 10px 16px; box-shadow: 0 1px 3px rgba(0,0,0,0.06); min-width: 110px; }\n'
        '  .stat-pill .num { font-size: 22px; font-weight: 700; color: #2d6cdf; }\n'
        '  .stat-pill .lbl { font-size: 11px; color: #777; text-transform: uppercase; letter-spacing: 0.4px; margin-top: 2px; }\n'
        '  .eth-section { background: #fff; border-radius: 14px; margin-bottom: 18px; box-shadow: 0 1px 4px rgba(0,0,0,0.06); overflow: hidden; }\n'
        '  .eth-header { display: flex; align-items: center; justify-content: space-between; padding: 14px 18px; cursor: pointer; user-select: none; border-left: 5px solid #ccc; }\n'
        '  .eth-header:hover { filter: brightness(0.97); }\n'
        '  .eth-title { font-size: 16px; font-weight: 700; display: flex; align-items: center; gap: 10px; }\n'
        '  .eth-badge { font-size: 11px; font-weight: 600; padding: 3px 10px; border-radius: 20px; background: #eee; color: #444; }\n'
        '  .eth-stats { font-size: 12px; color: #666; }\n'
        '  .eth-body { padding: 0 18px 18px; display: grid; grid-template-columns: repeat(auto-fill, minmax(160px, 1fr)); gap: 14px; }\n'
        '  .card { background: #fafbfc; border-radius: 12px; padding: 10px; border: 1px solid #e8eaed; transition: transform .15s, box-shadow .15s; position: relative; }\n'
        '  .card:hover { transform: translateY(-2px); box-shadow: 0 4px 12px rgba(0,0,0,0.08); }\n'
        '  .card-img { width: 100%; aspect-ratio: 1; object-fit: cover; border-radius: 8px; background: #e8eaed; display: block; }\n'
        '  .card-id { font-size: 13px; font-weight: 700; margin-top: 8px; color: #2d6cdf; }\n'
        '  .card-field { margin-top: 6px; font-size: 12px; }\n'
        '  .card-field label { display: block; color: #888; font-size: 10px; text-transform: uppercase; letter-spacing: 0.3px; margin-bottom: 2px; }\n'
        '  .card-field select, .card-field input { width: 100%; padding: 5px 7px; border: 1px solid #d0d4dc; border-radius: 6px; font-size: 12px; background: #fff; }\n'
        '  .card-field input:focus, .card-field select:focus { outline: none; border-color: #2d6cdf; }\n'
        '  .unsaved { position: absolute; top: 8px; right: 8px; width: 8px; height: 8px; border-radius: 50%; background: #ffc107; display: none; }\n'
        '  .unsaved.show { display: block; }\n'
        '  .save-bar { position: fixed; bottom: 0; left: 0; right: 0; background: #fff; border-top: 1px solid #e8eaed; padding: 12px 20px; display: flex; justify-content: center; gap: 12px; box-shadow: 0 -2px 10px rgba(0,0,0,0.06); z-index: 100; }\n'
        '  .save-bar button { padding: 10px 24px; border: none; border-radius: 8px; font-size: 14px; font-weight: 600; cursor: pointer; }\n'
        '  .btn-primary { background: #2d6cdf; color: #fff; }\n'
        '  .btn-primary:hover { background: #1a5bc4; }\n'
        '  .btn-ghost { background: #f0f2f5; color: #444; }\n'
        '  .btn-ghost:hover { background: #e4e6e9; }\n'
        '  .toast { position: fixed; top: 20px; right: 20px; background: #198754; color: #fff; padding: 12px 18px; border-radius: 10px; font-size: 13px; font-weight: 600; box-shadow: 0 4px 12px rgba(0,0,0,0.15); transform: translateX(200%); transition: transform .3s; z-index: 200; }\n'
        '  .toast.show { transform: translateX(0); }\n'
        '  .toast.error { background: #dc3545; }\n'
        '</style>\n'
        '</head>\n<body>\n'
        '<h1>Dataset Gallery</h1>\n'
        '<div class="subtitle">50 participants · Front images shown · From Top excluded · Click any field to edit</div>\n'
        '<div class="top-bar">\n'
        '  <input type="text" id="search" placeholder="Search ID or note..." oninput="filterAll()">\n'
        '  <select id="filter-eth" onchange="filterAll()"><option value="">All Ethnicities</option><option>Chettri</option><option>Brahmin</option><option>Newar</option><option>Madheshi</option><option>Tamang_Rai</option></select>\n'
        '  <select id="filter-gender" onchange="filterAll()"><option value="">All Genders</option><option>Male</option><option>Female</option></select>\n'
        '  <select id="filter-age" onchange="filterAll()"><option value="">All Ages</option><option>young</option><option>adult</option><option>old</option></select>\n'
        '  <button onclick="expandAll()">Expand All</button>\n'
        '  <button onclick="collapseAll()">Collapse All</button>\n'
        '</div>\n'
        '<div class="overall-stats" id="overall-stats"></div>\n'
        '<div id="gallery">\n'
        + "".join(sections) +
        '</div>\n'
        '<div class="save-bar">\n'
        '  <button class="btn-ghost" onclick="downloadCSV()">Download CSV</button>\n'
        '  <button class="btn-primary" onclick="saveChanges()">Save Changes</button>\n'
        '</div>\n'
        '<div class="toast" id="toast">Saved!</div>\n'
        '<script>\n'
        + js_code +
        '</script>\n'
        '</body>\n</html>\n'
    )

    OUT.write_text(html_doc, encoding="utf-8")
    print(f"written {OUT}")


if __name__ == "__main__":
    build_html()
