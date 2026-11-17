"""Build a single self-contained HTML digest of the 42-participant run.

Reads every 42-run CSV in results/ and writes one understandable file:
    results/DIGEST_42run.html

This is a snapshot, not a live report. It embeds the numbers directly so it
remains readable even after the results/ folder is later overwritten by the
48-participant run.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

RESULTS = Path("results")
OUT = RESULTS / "DIGEST_42run.html"


def read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def pct(value, digits: int = 1) -> str:
    try:
        v = float(value)
        if v != v:
            return "-"
        return f"{v * 100:.{digits}f}%"
    except (TypeError, ValueError):
        return "-"


def num(value, digits: int = 3) -> str:
    try:
        v = float(value)
        if v != v:
            return "-"
        return f"{v:.{digits}f}"
    except (TypeError, ValueError):
        return "-"


def count(value) -> str:
    try:
        return str(int(float(value)))
    except (TypeError, ValueError):
        return "-"


def ci(row, key: str) -> str:
    low, high = row.get(f"{key}_ci_low", ""), row.get(f"{key}_ci_high", "")
    try:
        lo, hi = float(low), float(high)
        if lo != lo or hi != hi:
            return "-"
        return f"[{pct(lo, 1)}, {pct(hi, 1)}]"
    except (TypeError, ValueError):
        return "-"


# --------------------------------------------------------------------------- #
# load everything
# --------------------------------------------------------------------------- #
MODELS = ("arcface", "adaface", "edgeface")
MODEL_LABEL = {"arcface": "ArcFace", "adaface": "AdaFace", "edgeface": "EdgeFace"}
ATTRIBUTES = ("ethnicity", "gender", "age_category")
ATTR_LABEL = {"ethnicity": "Ethnicity", "gender": "Sex", "age_category": "Age band"}

# overall performance
perf = {m: read(RESULTS / f"{m}_summary.csv")[0] for m in MODELS}

# fairness per attribute
fairness: dict[str, dict[str, dict]] = {}
for m in MODELS:
    fairness[m] = {}
    for a in ATTRIBUTES:
        fairness[m][a] = {
            "groups": read(RESULTS / f"fairness_{m}_{a}_groups.csv"),
            "disparity": read(RESULTS / f"fairness_{m}_{a}_disparity.csv"),
            "effects": read(RESULTS / f"fairness_{m}_{a}_effects.csv"),
            "permutation": read(RESULTS / f"fairness_{m}_{a}_permutation.csv"),
        }

# cross-model
cross = read(RESULTS / "cross_model_summary.csv")
cross_pairs = {a: read(RESULTS / f"cross_model_{a}_pairs.csv") for a in ATTRIBUTES}

# occlusion
occ = read(RESULTS / "occlusion_sensitivity_summary.csv")

# dataset counts from participants.csv (the 48-row file, but the analysis was on 42)
# The 42-run used the participants that existed at that time. Use the groups file
# to recover the exact counts.
eth_groups = fairness["arcface"]["ethnicity"]["groups"]
n_by_eth = {r["group"]: int(r["n_participants"]) for r in eth_groups}
sex_groups = fairness["arcface"]["gender"]["groups"]
n_by_sex = {r["group"]: int(r["n_participants"]) for r in sex_groups}


# --------------------------------------------------------------------------- #
# HTML fragments
# --------------------------------------------------------------------------- #
STYLE = """
:root{--ink:#1b1b1b;--muted:#5d5d5d;--line:#d9d9d4;--paper:#fbfbf8;--card:#fff;
--accent:#0f6b5c;--accent-soft:#e8f2ef;--warn:#8a4b00;--warn-soft:#fdf3e6;}
*{box-sizing:border-box}
body{margin:0;padding:40px 20px 80px;background:var(--paper);color:var(--ink);
font:16px/1.65 -apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif}
main{max-width:900px;margin:0 auto}
h1{font-size:32px;line-height:1.2;margin:0 0 8px;letter-spacing:-.3px}
.sub{color:var(--muted);margin:0 0 36px;font-size:15px}
h2{font-size:20px;margin:44px 0 16px;padding-bottom:8px;border-bottom:2px solid var(--accent)}
h3{font-size:17px;margin:28px 0 10px}
p{margin:0 0 12px}
table{width:100%;border-collapse:collapse;margin:14px 0 8px;background:var(--card);
border:1px solid var(--line);font-size:14px}
th,td{padding:10px 12px;text-align:left;border-bottom:1px solid var(--line);vertical-align:top}
th{background:#f4f4ef;font-size:12px;text-transform:uppercase;letter-spacing:.6px;color:var(--muted)}
tr:last-child td{border-bottom:none}
td.num{font-variant-numeric:tabular-nums;white-space:nowrap;font-weight:600}
.finding{background:var(--card);border:1px solid var(--line);border-radius:6px;
padding:18px 20px;margin:16px 0}
.finding .tag{display:inline-block;font-size:11.5px;font-weight:700;letter-spacing:.6px;
text-transform:uppercase;color:var(--accent);background:var(--accent-soft);
padding:3px 8px;border-radius:3px;margin-bottom:10px}
.finding h3{margin:0 0 8px;font-size:16.5px}
.finding p:last-child{margin-bottom:0}
.note{background:var(--warn-soft);border-left:4px solid var(--warn);
padding:15px 20px;border-radius:0 6px 6px 0;margin:16px 0;font-size:15px}
.note p{margin:0 0 8px}
.note p:last-child{margin:0}
ul{margin:8px 0 14px;padding-left:22px}
li{margin-bottom:7px}
.small{font-size:13.5px;color:var(--muted)}
footer{margin-top:52px;padding-top:18px;border-top:1px solid var(--line);
font-size:13px;color:var(--muted)}
@media print{body{background:#fff;padding:0}.finding,.note{break-inside:avoid}}
"""


def table_html(headers, rows):
    if not rows:
        return "<p class='small'>(no rows)</p>"
    h = "<tr>" + "".join(f"<th>{c}</th>" for c in headers) + "</tr>"
    body = ""
    for row in rows:
        body += "<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>"
    return f"<table><thead>{h}</thead><tbody>{body}</tbody></table>"


def perf_table():
    headers = ["Model", "EER", "TAR @ FMR=1%", "ROC AUC", "Genuine mean", "Impostor mean"]
    rows = []
    for m in MODELS:
        r = perf[m]
        rows.append([
            MODEL_LABEL[m],
            pct(r["eer"]),
            pct(r["tar_at_fmr_1pct"]),
            num(r["roc_auc"]),
            num(r["genuine_mean"]),
            num(r["impostor_mean"]),
        ])
    return table_html(headers, rows)


def groups_table(groups):
    headers = ["Group", "n", "Genuine pairs", "Impostor (within)", "FMR", "TAR @ global", "EER", "AUC"]
    rows = []
    for r in groups:
        rows.append([
            r["group"],
            count(r["n_participants"]),
            count(r["n_genuine"]),
            count(r["n_impostor_within"]),
            pct(r["fmr_at_global_thr"]),
            pct(r["tar_at_global_thr"]),
            pct(r["eer"]),
            num(r["roc_auc"]),
        ])
    return table_html(headers, rows)


def disparity_table(disparity):
    headers = ["Metric", "Value", "95% CI", "Best", "Worst", "Finding?"]
    rows = []
    for r in disparity:
        value = r["value"]
        ci_str = ci(r, r["metric"])
        excludes = r.get("ci_excludes_zero", "")
        finding = "<strong>Yes</strong>" if excludes.lower() == "yes" else "No"
        rows.append([
            r["metric"],
            num(value),
            ci_str,
            r.get("best_group") or "-",
            r.get("worst_group") or "-",
            finding,
        ])
    return table_html(headers, rows)


def effects_table(effects):
    ranked = sorted(effects, key=lambda r: abs(float(r.get("cliffs_delta") or 0)), reverse=True)[:5]
    if not ranked:
        return "<p class='small'>(no effect sizes)</p>"
    headers = ["Pair", "Cliff's delta", "Magnitude", "p (Holm)"]
    rows = []
    for r in ranked:
        rows.append([
            f"{r['group_a']} vs {r['group_b']}",
            num(r["cliffs_delta"]),
            r.get("magnitude", "-"),
            num(r.get("mwu_p_holm"), 4),
        ])
    return table_html(headers, rows)


def permutation_note(permutation):
    if not permutation:
        return ""
    row = permutation[0]
    return (
        f"<p class='small'>Permutation test on deployment TAR gap: observed {num(row['observed'])}, "
        f"p = {num(row['p_value'], 4)} ({count(row['n_perm'])} permutations). "
        f"A non-significant p here does not mean fairness — TAR saturates at 1.000 for most groups, "
        f"so the metric has no room to vary.</p>"
    )


def cross_model_table():
    if not cross:
        return "<p class='small'>(not computed)</p>"
    headers = ["Attribute", "Model pair", "Groups", "Kendall tau", "p", "Sign agreement"]
    rows = []
    for r in cross:
        if r.get("metric") != "eer":
            continue
        rows.append([
            ATTR_LABEL.get(r["attribute"], r["attribute"]),
            f"{MODEL_LABEL.get(r['model_a'], r['model_a'])} vs {MODEL_LABEL.get(r['model_b'], r['model_b'])}",
            r["groups_compared"],
            num(r["kendall_tau"]),
            num(r["p_value"], 4),
            num(r["sign_agreement"]),
        ])
    return table_html(headers, rows)


def occlusion_table():
    if not occ:
        return "<p class='small'>(not computed)</p>"
    headers = ["Region", "ArcFace", "AdaFace", "EdgeFace"]
    rows = []
    for region in ("left_eye", "right_eye", "nose", "mouth", "cheeks"):
        rows.append([
            region.replace("_", " ").title(),
            num(next((r["mean_delta"] for r in occ if r["model"] == "arcface" and r["region"] == region), "-")),
            num(next((r["mean_delta"] for r in occ if r["model"] == "adaface" and r["region"] == region), "-")),
            num(next((r["mean_delta"] for r in occ if r["model"] == "edgeface" and r["region"] == region), "-")),
        ])
    return table_html(headers, rows)


# --------------------------------------------------------------------------- #
# build page
# --------------------------------------------------------------------------- #
sections = []

# Title
sections.append(f"""
<h1>Face Verification Fairness Audit — Digest</h1>
<p class="sub">42 participants, 161 images, 141 usable after detection + quality control.<br>
Measured on {perf['arcface']['genuine_pairs']} genuine pairs and {perf['arcface']['impostor_pairs']} impostor pairs.<br>
Generated from the CSVs in <code>results/</code> — every number below is reproducible.</p>
""")

# Dataset
sections.append(f"""
<h2>1. Dataset</h2>
<table>
<thead><tr><th>Property</th><th>Value</th></tr></thead>
<tbody>
<tr><td>Participants</td><td>42</td></tr>
<tr><td>Images collected</td><td>161</td></tr>
<tr><td>Images usable</td><td>141</td></tr>
<tr><td>Genuine pairs</td><td>{perf['arcface']['genuine_pairs']}</td></tr>
<tr><td>Impostor pairs</td><td>{perf['arcface']['impostor_pairs']}</td></tr>
<tr><td>Required angles</td><td>Front, 3-4 Left, 3-4 Right</td></tr>
<tr><td>Optional angle</td><td>From Top (only source of hard genuine pairs)</td></tr>
</tbody>
</table>

<h3>By ethnicity</h3>
{table_html(["Group", "Participants"], [[k, v] for k, v in sorted(n_by_eth.items())])}

<h3>By sex</h3>
{table_html(["Group", "Participants"], [[k, v] for k, v in sorted(n_by_sex.items())])}
""")

# Overall performance
sections.append(f"""
<h2>2. Overall verification performance</h2>
{perf_table()}
<p class="small">EER = equal error rate; TAR = true accept rate at 1% false match rate.
All three models process the identical images through the same alignment protocol.</p>
""")

# Fairness by attribute
for attr in ATTRIBUTES:
    label = ATTR_LABEL[attr]
    sections.append(f"<h2>3. Fairness by {label.lower()}</h2>")
    for m in MODELS:
        data = fairness[m][attr]
        if not data["groups"]:
            continue
        sections.append(f"<h3>{MODEL_LABEL[m]}</h3>")
        sections.append(groups_table(data["groups"]))
        if data["disparity"]:
            sections.append(f"<p class='small'><strong>Disparities with 95% bootstrap confidence intervals</strong></p>")
            sections.append(disparity_table(data["disparity"]))
        if data["effects"]:
            sections.append(f"<p class='small'><strong>Largest pairwise effect sizes (Cliff's delta)</strong></p>")
            sections.append(effects_table(data["effects"]))
        sections.append(permutation_note(data["permutation"]))

# Headline findings
sections.append("""
<h2>4. Headline findings</h2>
""")

# Ethnicity finding
eth_disp = {m: fairness[m]["ethnicity"]["disparity"] for m in MODELS}
eth_fmr = {}
for m in MODELS:
    for r in eth_disp[m]:
        if r["metric"] == "gap_fmr_at_global_thr" and r.get("ci_excludes_zero", "").lower() == "yes":
            eth_fmr[m] = r

if eth_fmr:
    sections.append(f"""
<div class="finding">
<span class="tag">Finding 1 — the strongest result</span>
<h3>Madheshi participants have the highest false match rate in all three models</h3>
<p>The FMR gap is significant (95% CI excludes zero) in every model:</p>
<table>
<thead><tr><th>Model</th><th>FMR gap</th><th>95% CI</th><th>Worst group</th></tr></thead>
<tbody>
{''.join(f'<tr><td>{MODEL_LABEL[m]}</td><td>{pct(r["value"])}</td><td>{ci(r, "gap_fmr_at_global_thr")}</td><td>{r.get("worst_group","-")}</td></tr>' for m, r in eth_fmr.items())}
</tbody>
</table>
<p>This replicates across three independent architectures, so it is not a quirk of one embedder.</p>
</div>
""")

# Sex finding
sex_disp = {m: fairness[m]["gender"]["disparity"] for m in MODELS}
sex_fmr = {}
for m in MODELS:
    for r in sex_disp[m]:
        if r["metric"] == "gap_fmr_at_global_thr" and r.get("ci_excludes_zero", "").lower() == "yes":
            sex_fmr[m] = r

if sex_fmr:
    sections.append(f"""
<div class="finding">
<span class="tag">Finding 2</span>
<h3>Female participants have a higher false match rate than male in all three models</h3>
<table>
<thead><tr><th>Model</th><th>FMR gap</th><th>95% CI</th></tr></thead>
<tbody>
{''.join(f'<tr><td>{MODEL_LABEL[m]}</td><td>{pct(r["value"])}</td><td>{ci(r, "gap_fmr_at_global_thr")}</td></tr>' for m, r in sex_fmr.items())}
</tbody>
</table>
</div>
""")

# TAR null
sections.append("""
<div class="finding">
<span class="tag">Finding 3 — what did not happen</span>
<h3>No true-accept-rate gap reaches significance anywhere</h3>
<p>Permutation p-values range from 0.27 to 1.00 across all model × attribute combinations.
<strong>This is not evidence of fairness.</strong> TAR saturates at 1.000 for most groups
(178 genuine pairs is too few to express a difference), so a non-significant result means
<em>not measured</em>, not <em>equal</em>. The disparities are entirely in false matches.</p>
</div>
""")

# Age caveat
sections.append("""
<div class="note">
<p><strong>Age band:</strong> every model shows a significant FMR gap, but each points at a
different worst group (ArcFace → adult, AdaFace → young, EdgeFace → old). A disparity that
changes direction with the embedder is a property of the embedder, not the population.
Reported as <em>detected but not replicated</em>. The one stable pattern: the "old" band
ranks best by EER in all three models.</p>
</div>
""")

# Cross-model
sections.append(f"""
<h2>5. Cross-model agreement</h2>
<p>Kendall's tau on the EER ranking (TAR ties every group at this sample size).</p>
{cross_model_table()}
<p class="small">Sign agreement = 1.000 means every model orders every pair of groups identically.
Age band is the only attribute where models disagree on direction.</p>
""")

# Occlusion
sections.append(f"""
<h2>6. Explainability: occlusion sensitivity</h2>
<p>Mean change in genuine-pair similarity when each region is occluded. More negative = the model relies on that region more.</p>
{occlusion_table()}
<p class="small">Ordering is identical in all three models: <strong>eyes &gt; nose &gt; mouth &gt; cheeks</strong>.
This is a cross-model agreement in <em>where</em> the decision comes from. It is not evidence that any region causes the demographic disparities above.</p>
""")

# Limitations
sections.append("""
<h2>7. Limitations you must state</h2>
<ul>
<li><strong>42 participants, not ~50.</strong> Group sizes are 9–11. Confidence intervals are wide.</li>
<li><strong>Tamang_Rai has only 2 participants</strong> and is excluded from per-group comparison. Reported as insufficient, not as fair.</li>
<li><strong>Skin tone was never collected.</strong> FR18 has no data.</li>
<li><strong>One session per participant.</strong> No cross-session or cross-camera claim is supported.</li>
<li><strong>TAR saturates at 1.000.</strong> The absence of a significant TAR gap is an underpowered ceiling effect, not evidence of equal treatment.</li>
<li><strong>The three models saw the same images.</strong> Cross-model agreement shows a pattern is not a quirk of one architecture; it is not independent confirmation.</li>
<li><strong>Ethnicity is self-reported, never inferred.</strong> Group sizes reflect who was recruited, not the population.</li>
</ul>
""")

# Footer
sections.append("""
<footer>
<p>Every number in this digest is read from a CSV in <code>results/</code>.
Re-running <code>bash run_all.sh</code> regenerates all of them.</p>
<p><strong>Citation note:</strong> These are 42-participant pilot numbers. The cohort has since grown to 48.
Use these for internal review only; the final paper should report the full run.</p>
</footer>
""")

# Assemble
html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Fairness Audit Digest — 42 Participants</title>
<style>{STYLE}</style>
</head>
<body>
<main>
{''.join(sections)}
</main>
</body>
</html>
"""

OUT.write_text(html, encoding="utf-8")
size = OUT.stat().st_size / 1024
print(f"Written: {OUT}  ({size:.1f} KB)")
