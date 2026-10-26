"""Build a single self-contained HTML page that explains every output file.

Reading a directory of CSVs and PNGs is not a reasonable way to understand a
project. This script walks the results and metadata folders in pipeline order
and produces one page that says, for each artefact: what produced it, what it
contains, and how to read the numbers in it.

Everything is embedded (images as base64, tables inlined), so the page works
offline with no server and can be attached to an email or a report.

Usage
-----
    python src/build_outputs_guide.py
    python src/build_outputs_guide.py --open
"""

from __future__ import annotations

import argparse
import base64
import csv
import html
import webbrowser
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT_ROOT / "results"
METADATA = PROJECT_ROOT / "metadata"
PUBLIC = METADATA / "public"
OUTPUT = PROJECT_ROOT / "OUTPUTS_GUIDE.html"

MODEL_LABEL = {"arcface": "ArcFace", "adaface": "AdaFace", "edgeface": "EdgeFace"}
ATTRIBUTE_LABEL = {
    "ethnicity": "Ethnicity",
    "gender": "Gender",
    "age_category": "Age band",
    "skin_tone_category": "Skin tone",
}


# --------------------------------------------------------------------------- #
# html helpers
# --------------------------------------------------------------------------- #
def image_block(path: Path, caption: str) -> str:
    if not path.exists():
        return f'<p class="missing">missing: {html.escape(path.name)}</p>'
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return (
        f'<figure><img src="data:image/png;base64,{data}" alt="{html.escape(caption)}">'
        f"<figcaption>{caption}</figcaption></figure>"
    )


def read_csv(path: Path):
    if not path.exists():
        return None, []
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.reader(file)
        rows = list(reader)
    if not rows:
        return None, []
    return rows[0], rows[1:]


def table_block(path: Path, caption: str, max_rows: int = 30) -> str:
    header, rows = read_csv(path)
    if header is None:
        return f'<p class="missing">missing: {html.escape(path.name)}</p>'

    shown = rows[:max_rows]
    head = "".join(f"<th>{html.escape(cell)}</th>" for cell in header)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(cell)}</td>" for cell in row) + "</tr>"
        for row in shown
    )
    truncated = (
        f'<p class="truncated">showing {len(shown)} of {len(rows)} rows &mdash; '
        f"full data in <code>{html.escape(path.name)}</code></p>"
        if len(rows) > max_rows
        else ""
    )
    return (
        f"<h4>{caption}</h4>"
        f'<div class="tablewrap"><table><thead><tr>{head}</tr></thead>'
        f"<tbody>{body}</tbody></table></div>{truncated}"
    )


def file_line(path: Path, description: str) -> str:
    if not path.exists():
        return ""
    size = path.stat().st_size
    readable = f"{size / 1024:.0f} KB" if size >= 1024 else f"{size} B"
    return (
        f'<li><code>{html.escape(path.name)}</code> '
        f'<span class="size">{readable}</span><br>'
        f'<span class="desc">{description}</span></li>'
    )


def section(anchor: str, number: str, title: str, body: str) -> str:
    return (
        f'<section id="{anchor}"><h2><span class="num">{number}</span>'
        f"{title}</h2>{body}</section>"
    )


# --------------------------------------------------------------------------- #
# content
# --------------------------------------------------------------------------- #
def stage_data() -> str:
    body = """
<p class="lead">Everything downstream starts from an inventory of the images and
a record of who each person is. The inventory lists the 36 collected files; two
were dropped later because no face could be detected.</p>
<ul class="files">
"""
    body += file_line(
        PUBLIC / "image_inventory.csv",
        "One row per collected image: source file, participant ID, camera angle. "
        "Ethnicity/gender/age/skin-tone columns are blank here because the labels "
        "live in participants.csv instead.",
    )
    body += file_line(
        METADATA / "participants.csv",
        "The demographic table the fairness layer reads: one row per participant, "
        "self-reported labels only. Written by src/import_annotation.py.",
    )
    body += file_line(
        METADATA / "private" / "id_map.csv",
        "Audit trail linking each de-identified photo back to the name it was "
        "collected under. Stays on this machine; never published.",
    )
    body += "</ul>"
    body += table_block(PUBLIC / "image_inventory.csv", "The inventory, first rows", 8)
    body += """
<p class="read"><strong>How to read it:</strong> 9 participants, 4 angles each
would be 36 images; you have 36 collected. P001 and P002 are short by one image
because their <em>From Top</em> shot produced no detectable face.</p>
"""
    return body


def stage_alignment() -> str:
    body = """
<p class="lead">RetinaFace finds the face, five landmarks are used to warp it to a
standard 112&times;112 crop, and a quality gate rejects anything too dark or too
blurry. Only images that pass all three steps reach the models.</p>
<ul class="files">
"""
    body += file_line(
        PUBLIC / "face_preprocessing_report.csv",
        "Per image: how many faces were found, detector confidence, and the outcome "
        "(aligned / no_face_detected).",
    )
    body += file_line(
        PUBLIC / "aligned_quality_report.csv",
        "Per aligned crop: brightness and blur score, and pass/fail.",
    )
    body += file_line(
        PUBLIC / "eligible_aligned_images.csv",
        "The final allow-list — the 34 images that go on to be embedded.",
    )
    body += "</ul>"
    body += table_block(
        PUBLIC / "eligible_aligned_images.csv", "The 34 eligible images", 10
    )
    body += """
<p class="read"><strong>How to read it:</strong> 36 in, 34 out. The two failures
are <code>no_face_detected</code> on the <em>From Top</em> angle — a steep
downward view the detector does not handle. All 34 that survived also passed
quality, so nothing was lost to blur or exposure. This is the point where the
dataset stops shrinking.</p>
"""
    return body


def stage_embeddings() -> str:
    body = """
<p class="lead">Each face becomes a 512-number vector — a "fingerprint" of the
face. Two images of the same person should produce vectors pointing in nearly the
same direction; two different people should not.</p>
<ul class="files">
"""
    for model in ("arcface", "adaface", "edgeface"):
        body += file_line(
            RESULTS / f"{model}_embeddings.npz",
            f"{MODEL_LABEL[model]}: 34 vectors of 512 numbers. Binary, not readable "
            "in a spreadsheet. Excluded from git — these are biometric templates.",
        )
    body += file_line(
        RESULTS / "arcface_cohort_stats.csv",
        "Per image: its average similarity to all other-identity images, and the "
        "spread of that similarity. Used by the normalisation step.",
    )
    body += "</ul>"
    body += table_block(
        RESULTS / "arcface_cohort_stats.csv", "Cohort statistics, first rows", 8
    )
    body += """
<p class="read"><strong>How to read it:</strong> <code>cohort_mean</code> is how
much this particular face looks like everybody else. Some faces sit near the
population centre and score high against everyone — that is a property of the
face, not of the model, and it is what cohort normalisation removes.
<code>cohort_std</code> is how spread out those similarities are.</p>
"""
    return body


def stage_pairs() -> str:
    body = """
<p class="lead">Every pair of images is compared, and the similarity is recorded
along with whether the two images show the same person (genuine) or different
people (impostor). With 34 images that is 561 pairs.</p>
<ul class="files">
"""
    for model in ("arcface", "adaface", "edgeface"):
        body += file_line(
            RESULTS / f"{model}_pair_scores.csv",
            f"{MODEL_LABEL[model]}: 561 rows — pair type, the two participant IDs, "
            "the two angles, and the cosine similarity.",
        )
    body += file_line(
        RESULTS / "arcface_pair_scores_znorm.csv",
        "ArcFace scores after cohort normalisation. Same rows, rescaled.",
    )
    body += "</ul>"
    body += table_block(RESULTS / "arcface_pair_scores.csv", "ArcFace pairs, first rows", 8)
    body += """
<p class="read"><strong>How to read it:</strong> cosine similarity runs roughly
&minus;1 to +1. Genuine pairs should be high, impostor pairs low. The gap between
those two clusters is what the whole evaluation measures — and every metric in the
next section is just a different way of summarising that gap. 48 genuine pairs and
513 impostor pairs is a very lopsided ratio, which is normal: any real dataset has
far more pairs of different people than of the same person.</p>
"""
    return body


def stage_metrics() -> str:
    body = """
<p class="lead">These are the headline numbers. All three models were scored with
exactly the same images, pairs and code, so differences between them are the
model's doing.</p>
<ul class="files">
"""
    for model in ("arcface", "adaface", "edgeface"):
        body += file_line(
            RESULTS / f"{model}_summary.csv",
            f"{MODEL_LABEL[model]}: one row with EER, TAR at two operating points, "
            "ROC AUC, and the score ranges.",
        )
    body += "</ul>"
    body += table_block(RESULTS / "arcface_summary.csv", "ArcFace headline metrics")
    body += table_block(RESULTS / "adaface_summary.csv", "AdaFace headline metrics")
    body += table_block(RESULTS / "edgeface_summary.csv", "EdgeFace headline metrics")
    body += image_block(
        RESULTS / "arcface_roc_curve.png",
        "ROC curve — ArcFace. Up and to the left is better.",
    )
    body += image_block(
        RESULTS / "adaface_roc_curve.png",
        "ROC curve — AdaFace. Note how much lower it sits at the strict end.",
    )
    body += image_block(
        RESULTS / "edgeface_roc_curve.png",
        "ROC curve — EdgeFace. Close to ArcFace overall, weaker under 1% FMR.",
    )
    body += image_block(
        RESULTS / "arcface_det_curve.png",
        "DET curve — ArcFace. Down and to the left is better.",
    )
    body += image_block(
        RESULTS / "adaface_det_curve.png",
        "DET curve — AdaFace.",
    )
    body += image_block(
        RESULTS / "edgeface_det_curve.png",
        "DET curve — EdgeFace.",
    )
    body += """
<p class="read"><strong>How to read the table:</strong></p>
<ul class="plain">
<li><code>eer</code> — the point where the model wrongly accepts a stranger as
often as it wrongly rejects the right person. Lower is better. 0.062 means 6.2%.</li>
<li><code>tar_at_fmr_1pct</code> — <em>the headline number.</em> Allow the model
to wrongly accept 1% of strangers, then ask what share of genuine pairs it still
accepts. Higher is better. ArcFace gets 0.896.</li>
<li><code>roc_auc</code> — the chance a random genuine pair scores above a random
impostor pair. 0.5 is a coin flip, 1.0 is perfect.</li>
<li><code>fmr_at_eer</code> / <code>fnmr_at_eer</code> — the two error rates at
that crossing point; they are equal by definition, which is a useful sanity check.</li>
</ul>
<p class="read"><strong>What the ROC curve shows:</strong> every possible
threshold, from "accept everyone" (top right) to "accept nobody" (bottom left).
The closer the curve hugs the top-left corner, the better. A curve that is a
straight diagonal would mean the model is guessing.</p>
<p class="read"><strong>Comparing the three:</strong> ArcFace and EdgeFace are
close on AUC (0.994 vs 0.986) but EdgeFace loses ground at the strict operating
point (0.792 vs 0.896 at 1% FMR, and 0.625 vs 0.813 at 0.1%). AdaFace sits between
them. That ordering matters: it says the lightweight model is competitive when you
can tolerate false accepts, but not when you cannot.</p>
"""
    return body


def stage_uncertainty() -> str:
    body = """
<p class="lead">Nine participants is a small sample, so every number above has an
error bar. This section quantifies it by resampling participants thousands of
times and recomputing the metrics each time.</p>
<ul class="files">
"""
    for model in ("arcface", "adaface", "edgeface"):
        body += file_line(
            RESULTS / f"{model}_bootstrap_ci.csv",
            f"{MODEL_LABEL[model]}: 95% confidence intervals for EER, TAR at two "
            "operating points, and AUC — by two resampling methods.",
        )
    body += "</ul>"
    body += table_block(RESULTS / "arcface_bootstrap_ci.csv", "ArcFace intervals", 12)
    body += image_block(
        RESULTS / "arcface_bootstrap_distributions.png",
        "The bootstrap distributions behind the ArcFace intervals.",
    )
    body += """
<p class="read"><strong>How to read it:</strong> <code>point_estimate</code> is
the number from the previous section; <code>ci_low</code> and
<code>ci_high</code> are the range the true value plausibly sits in.</p>
<p class="read"><strong>Two methods, and why both are shown:</strong></p>
<ul class="plain">
<li><code>pair</code> — treats each of the 561 pairs as independent. Easy, but
wrong: one participant contributes dozens of correlated pairs, so this
understates the uncertainty.</li>
<li><code>subject</code> — resamples <em>participants</em>, keeping all of their
pairs together. This is the honest one. Report this one.</li>
</ul>
<p class="read"><strong>What it means practically:</strong> ArcFace's EER is
6.2%, but the interval runs from 0.1% to 11.5%. That is not a flaw in the code —
it is the truth about a 9-person sample. It is also why this project is framed as
a feasibility audit rather than an estimate of national fairness. When the
50-participant data arrives these intervals will narrow substantially.</p>
"""
    return body


def stage_occlusion() -> str:
    body = """
<p class="lead">The explainability requirement: cover one facial region at a
time, recompute the similarity, and see how much the score moves. If a region
matters to the model, blocking it should hurt the score.</p>
<ul class="files">
"""
    body += file_line(
        RESULTS / "occlusion_sensitivity_summary.csv",
        "Average similarity change per region, per model. The headline table.",
    )
    body += file_line(
        RESULTS / "occlusion_sensitivity.csv",
        "Every individual measurement, before averaging.",
    )
    body += "</ul>"
    body += table_block(
        RESULTS / "occlusion_sensitivity_summary.csv", "Region sensitivity by model"
    )
    body += image_block(
        RESULTS / "occlusion_sensitivity.png", "Sensitivity per region and model."
    )
    body += image_block(
        RESULTS / "occlusion_region_map.png", "Which pixels were covered for each region."
    )
    body += """
<p class="read"><strong>How to read it:</strong> more negative = the model relied
on that region more. All three models give the same ordering —
<strong>eyes &gt; nose &gt; mouth &gt; cheeks</strong> — which is the expected,
interpretable result and a genuine cross-model consistency check.</p>
<p class="read"><strong>The one anomaly:</strong> EdgeFace on cheeks is
<em>positive</em> (+0.008) — blocking the cheeks slightly <em>improved</em> the
match. That is small enough to be noise, but it is worth one sentence in the
report rather than being quietly dropped.</p>
<p class="read"><strong>What this does not show:</strong> it is not evidence that
any region causes demographic bias. It only shows which regions the model uses.</p>
"""
    return body


KNOWN_MODELS = ("arcface", "adaface", "edgeface")


def parse_fairness_stem(stem: str) -> tuple[str, str]:
    """Split 'fairness_arcface_age_category_groups' into (model, attribute)."""
    core = stem
    if core.startswith("fairness_"):
        core = core[len("fairness_"):]
    for suffix in ("_groups", "_disparity", "_effects", "_permutation"):
        if core.endswith(suffix):
            core = core[: -len(suffix)]
            break
    for model in KNOWN_MODELS:
        if core.startswith(model + "_"):
            return model, core[len(model) + 1:]
    return "", ""


def fairness_matrix() -> str:
    """Compact overview of every fairness run."""
    rows = []
    for path in sorted(RESULTS.glob("fairness_*_groups.csv")):
        model, attribute = parse_fairness_stem(path.stem)
        if not model:
            continue
        header, group_rows = read_csv(path)
        if header is None:
            continue
        index = {name: position for position, name in enumerate(header)}
        n_groups = len(group_rows)

        disparity, _ = read_csv(
            RESULTS / f"fairness_{model}_{attribute}_disparity.csv"
        )
        gap = ci = ""
        if disparity:
            d_header, d_rows = read_csv(
                RESULTS / f"fairness_{model}_{attribute}_disparity.csv"
            )
            d_index = {name: position for position, name in enumerate(d_header)}
            for row in d_rows:
                if row[d_index["metric"]] == "gap_tar_at_global_thr":
                    gap = f"{float(row[d_index['value']]):+.3f}"
                    low, high = row[d_index["ci_low"]], row[d_index["ci_high"]]
                    if low not in ("", "nan"):
                        ci = f"[{float(low):.3f}, {float(high):.3f}]"
                    break

        perm_header, perm_rows = read_csv(
            RESULTS / f"fairness_{model}_{attribute}_permutation.csv"
        )
        p_value = ""
        if perm_header and perm_rows:
            p_index = perm_header.index("p_value")
            if perm_rows[0][p_index]:
                p_value = f"{float(perm_rows[0][p_index]):.3f}"

        rows.append(
            "<tr>"
            f"<td>{MODEL_LABEL.get(model, model)}</td>"
            f"<td>{ATTRIBUTE_LABEL.get(attribute, attribute)}</td>"
            f"<td>{n_groups}</td>"
            f"<td>{gap}</td><td>{ci}</td><td>{p_value}</td>"
            "</tr>"
        )

    if not rows:
        return '<p class="missing">No fairness runs found.</p>'

    return (
        '<h4>Every fairness run at a glance</h4>'
        '<div class="tablewrap"><table><thead><tr>'
        "<th>model</th><th>attribute</th><th>groups</th>"
        "<th>TAR gap</th><th>95% CI</th><th>permutation p</th>"
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
    )


def stage_fairness() -> str:
    body = """
<div class="warn">
<strong>Read the interval, not the point estimate.</strong> A gap is only called a
finding when its 95% confidence interval excludes zero. Most point estimates in
this section are small and their intervals cross zero, which means "not measured",
not "no bias". The narrative version, with that distinction applied consistently,
is <code>FAIRNESS_REPORT.md</code>.
</div>
<p class="lead">This is the part the project exists for: split the pairs by
demographic group and ask whether the model treats every group the same way. Each
run produces four tables and three charts.</p>
"""
    body += fairness_matrix()

    body += """
<h3>Worked example: ArcFace, ethnicity</h3>
<p class="lead">Shown in full so you can see what one run produces. The other
eleven runs have the same shape.</p>
<ul class="files">
"""
    body += file_line(
        RESULTS / "fairness_arcface_ethnicity_groups.csv",
        "One row per group: how many participants and pairs, and the full metric set.",
    )
    body += file_line(
        RESULTS / "fairness_arcface_ethnicity_disparity.csv",
        "The gaps between groups, each with a confidence interval.",
    )
    body += file_line(
        RESULTS / "fairness_arcface_ethnicity_effects.csv",
        "Pairwise effect sizes on genuine scores, with Holm-corrected p-values.",
    )
    body += file_line(
        RESULTS / "fairness_arcface_ethnicity_permutation.csv",
        "Permutation test: is the gap bigger than chance relabelling would produce?",
    )
    body += "</ul>"

    body += table_block(
        RESULTS / "fairness_arcface_ethnicity_groups.csv",
        "1. Per-group metrics",
    )
    body += image_block(
        RESULTS / "fairness_arcface_ethnicity_tar.png",
        "TAR per group under two threshold policies.",
    )
    body += image_block(
        RESULTS / "fairness_arcface_ethnicity_distributions.png",
        "Genuine score distributions per group, with the global threshold marked.",
    )
    body += image_block(
        RESULTS / "fairness_arcface_ethnicity_forest.png",
        "Each group's deviation from the pooled average.",
    )
    body += table_block(
        RESULTS / "fairness_arcface_ethnicity_disparity.csv",
        "2. Disparity between groups",
    )
    body += table_block(
        RESULTS / "fairness_arcface_ethnicity_effects.csv",
        "3. Pairwise effect sizes",
    )
    body += table_block(
        RESULTS / "fairness_arcface_ethnicity_permutation.csv",
        "4. Permutation test",
    )

    body += """
<p class="read"><strong>How to read the two TAR bars.</strong> Each group gets two
bars, because "fair" depends on the question you ask:</p>
<ul class="plain">
<li><strong>Global threshold</strong> — one cut-off for everyone, the way a real
deployment works. Answers: <em>who gets rejected more often in practice?</em></li>
<li><strong>Group-calibrated</strong> — each group gets its own cut-off set to the
same false-match rate. Answers: <em>if we equalised FMR, would each group still
perform as well?</em></li>
</ul>
<p class="read">If the two bars differ a lot for one group, that group's problem is
<em>threshold placement</em>, not score quality. If both bars are low, the model
genuinely separates that group's faces worse. In the demo data Madhesi goes from
0.73 to 1.00 between the two policies — a threshold problem, not a model problem.</p>
<p class="read"><strong>How to read the disparity table.</strong></p>
<ul class="plain">
<li><code>value</code> — the gap between the best and worst group. Bigger is worse.</li>
<li><code>ci_low</code> / <code>ci_high</code> — the plausible range for that gap.</li>
<li><code>ci_excludes_zero</code> — <strong>the column that matters.</strong>
<code>no</code> means the interval spans zero, so the gap could be nothing at all.
Report those as inconclusive, not as a finding.</li>
<li><code>ratio_...</code> — worst group divided by best. The 0.80 floor comes
from the "four-fifths rule" used in employment law; below it, a disparity is
usually treated as material.</li>
<li><code>share_of_gap_from_threshold</code> — what fraction of the deployment gap
disappears once you equalise FMR. Near 1.0 means almost all of it was the
threshold.</li>
</ul>
<p class="read"><strong>How to read the effect table.</strong></p>
<ul class="plain">
<li><code>cliffs_delta</code> — probability that a random genuine pair from group
A scores above one from group B, rescaled to &minus;1..+1. 0 means
indistinguishable. <strong>This is the one to quote</strong> at your sample size.</li>
<li><code>cles</code> — the same thing before rescaling: 0.5 is no difference.</li>
<li><code>cohens_d</code> — the conventional effect size, but it inflates when the
two groups have different spreads. Check <code>variance_ratio</code>: above 1.5,
distrust it.</li>
<li><code>mwu_p_holm</code> — the p-value after correcting for testing every pair
of groups. Uncorrected p-values overstate significance.</li>
<li><code>caution</code> — filled in when the two effect sizes disagree. If it is
non-empty, the groups differ in <em>spread</em> rather than in typical score, and
the rank-based measure is the honest one.</li>
</ul>
<p class="read"><strong>How to read the permutation test.</strong> Shuffle which
participant belongs to which group, recompute the gap, repeat 1000 times. The
p-value is how often a random shuffle produces a gap at least as large as the real
one. Small p = the real gap is unlikely to be chance. Every permutation test in
this section is non-significant, which is consistent with the confidence intervals
above: at this sample size the TAR gap is not distinguishable from relabelling
noise.</p>
"""
    return body


def stage_files() -> str:
    """Full index of every output, grouped by folder."""
    blocks = []
    for label, folder, note in (
        ("metadata/", METADATA, "Participant metadata and processing reports. Private."),
        ("metadata/public/", PUBLIC, "De-identified copies — safe to publish."),
        ("results/", RESULTS, "All computed outputs from the real dataset."),
        (
            "metadata/private/",
            METADATA / "private",
            "Name-to-ID mapping and the raw annotation export. Never publish.",
        ),
    ):
        if not folder.is_dir():
            continue
        items = sorted(
            path
            for path in folder.iterdir()
            if path.is_file() and not path.name.startswith(".")
        )
        rows = "".join(
            f"<tr><td><code>{html.escape(path.name)}</code></td>"
            f"<td>{path.stat().st_size / 1024:.0f} KB</td></tr>"
            for path in items
        )
        blocks.append(
            f"<h3>{label}</h3><p class='desc'>{note} "
            f"{len(items)} files.</p>"
            f'<div class="tablewrap"><table><thead><tr><th>file</th>'
            f"<th>size</th></tr></thead><tbody>{rows}</tbody></table></div>"
        )
    return "".join(blocks)


GLOSSARY = (
    ("FMR", "False Match Rate", "Of all pairs of <em>different</em> people, the share the model wrongly calls a match. Lower is better."),
    ("FNMR", "False Non-Match Rate", "Of all pairs of the <em>same</em> person, the share the model wrongly rejects. Lower is better."),
    ("TAR / GAR", "True Acceptance Rate", "1 &minus; FNMR. The share of genuine pairs correctly accepted. Higher is better."),
    ("EER", "Equal Error Rate", "The threshold where FMR equals FNMR. A single-number summary of the trade-off. Lower is better."),
    ("ROC AUC", "Area under the ROC curve", "Chance that a random genuine pair scores above a random impostor pair. 0.5 = guessing, 1.0 = perfect."),
    ("DET curve", "Detection Error Trade-off", "Like ROC but stretched so the low-error region is readable."),
    ("d&prime;", "d-prime", "How far apart the genuine and impostor clusters sit, in standard deviations. Higher is better."),
    ("Cliff's delta", "rank effect size", "Chance a score from group A beats one from B, rescaled to &minus;1..+1. 0 = indistinguishable. Robust with small samples."),
    ("CLES", "common-language effect size", "The same quantity as a plain probability. 0.5 = no difference."),
    ("Cohen's d", "standardised mean difference", "Mean difference divided by pooled spread. Familiar but unreliable when group spreads differ."),
    ("Holm", "Holm&ndash;Bonferroni", "A correction applied when testing many pairs of groups, so that 'significant' means what it says."),
    ("bootstrap CI", "confidence interval", "Range the true value plausibly sits in, estimated by resampling participants."),
    ("permutation p", "randomisation test", "How often relabelling participants at random produces a gap as large as the observed one."),
)


def glossary() -> str:
    rows = "".join(
        f"<tr><td><strong>{short}</strong><br><span class='muted'>{long}</span></td>"
        f"<td>{text}</td></tr>"
        for short, long, text in GLOSSARY
    )
    return (
        '<div class="tablewrap"><table class="glossary"><thead><tr>'
        "<th>term</th><th>what it means</th></tr></thead>"
        f"<tbody>{rows}</tbody></table></div>"
    )


# --------------------------------------------------------------------------- #
# page
# --------------------------------------------------------------------------- #
def build() -> Path:
    participants_exist = (METADATA / "participants.csv").exists()

    nav = "".join(
        f'<a href="#{anchor}">{title}</a>'
        for anchor, title in (
            ("data", "1 · Data"),
            ("align", "2 · Alignment"),
            ("embed", "3 · Embeddings"),
            ("pairs", "4 · Pairs"),
            ("metrics", "5 · Headline metrics"),
            ("unc", "6 · Uncertainty"),
            ("occ", "7 · Occlusion"),
            ("fair", "8 · Fairness"),
            ("files", "9 · File index"),
            ("gloss", "Glossary"),
        )
    )

    status = (
        "<li><strong>Demographic labels:</strong> <span class='bad'>not filled in</span> "
        "— fairness numbers are synthetic</li>"
        if not participants_exist
        else "<li><strong>Demographic labels:</strong> <span class='good'>present</span></li>"
    )

    body = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Outputs guide — face verification fairness audit</title>
<style>
  :root {{
    --ink:#1c2733; --muted:#5c6b7a; --line:#dde4ec; --bg:#ffffff;
    --soft:#f6f8fb; --accent:#1f4e79; --warn:#8a5a00; --bad:#a3342d; --good:#3a6b35;
  }}
  * {{ box-sizing:border-box; }}
  body {{
    margin:0; background:var(--bg); color:var(--ink);
    font:15px/1.62 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
  }}
  header {{
    padding:38px 40px 26px; border-bottom:1px solid var(--line); background:var(--soft);
  }}
  header h1 {{ margin:0 0 6px; font-size:25px; letter-spacing:-.2px; }}
  header p {{ margin:0; color:var(--muted); max-width:70ch; }}
  .status {{ margin:16px 0 0; padding:0; list-style:none; font-size:14px; }}
  .status li {{ margin:3px 0; }}
  nav {{
    position:sticky; top:0; z-index:5; background:rgba(255,255,255,.96);
    border-bottom:1px solid var(--line); padding:10px 40px;
    backdrop-filter:blur(6px);
  }}
  nav a {{
    color:var(--muted); text-decoration:none; font-size:13px;
    margin-right:16px; white-space:nowrap;
  }}
  nav a:hover {{ color:var(--accent); }}
  main {{ max-width:940px; padding:8px 40px 90px; }}
  section {{ padding:34px 0 8px; border-bottom:1px solid var(--line); }}
  h2 {{ font-size:19px; margin:0 0 14px; }}
  h2 .num {{
    display:inline-block; min-width:26px; color:var(--accent);
    font-weight:600; margin-right:6px;
  }}
  h3 {{ font-size:15px; margin:26px 0 8px; }}
  h4 {{ font-size:13px; margin:20px 0 6px; color:var(--muted);
        text-transform:uppercase; letter-spacing:.04em; }}
  p.lead {{ margin:0 0 14px; }}
  .read {{ background:var(--soft); border-left:3px solid var(--accent);
           padding:11px 15px; margin:14px 0; font-size:14px; }}
  .read strong {{ color:var(--accent); }}
  ul.plain {{ margin:8px 0 14px; padding-left:20px; font-size:14px; }}
  ul.plain li {{ margin:5px 0; }}
  ul.files {{ list-style:none; padding:0; margin:0 0 8px; font-size:13.5px; }}
  ul.files li {{ padding:7px 0 7px 14px; border-left:2px solid var(--line); margin:0 0 2px; }}
  ul.files code {{ background:var(--soft); padding:1px 5px; border-radius:3px;
                   font-size:12.5px; }}
  .size {{ color:var(--muted); font-size:12px; margin-left:6px; }}
  .desc {{ color:var(--muted); }}
  .muted {{ color:var(--muted); font-size:12.5px; }}
  .warn {{ background:#fdf6e7; border:1px solid #efd9a8; color:var(--warn);
           padding:12px 16px; border-radius:5px; margin:0 0 16px; font-size:14px; }}
  .bad {{ color:var(--bad); font-weight:600; }}
  .good {{ color:var(--good); font-weight:600; }}
  .missing {{ color:var(--bad); font-size:13px; }}
  .tablewrap {{ overflow-x:auto; margin:0 0 6px; border:1px solid var(--line);
                border-radius:5px; }}
  table {{ border-collapse:collapse; width:100%; font-size:12.5px;
           font-variant-numeric:tabular-nums; }}
  th, td {{ padding:6px 10px; text-align:left; border-bottom:1px solid var(--line);
            white-space:nowrap; }}
  th {{ background:var(--soft); font-weight:600; color:var(--muted);
        position:sticky; top:0; }}
  tbody tr:last-child td {{ border-bottom:none; }}
  table.glossary td {{ white-space:normal; }}
  figure {{ margin:18px 0; }}
  figure img {{ max-width:100%; border:1px solid var(--line); border-radius:5px; }}
  figcaption {{ font-size:12.5px; color:var(--muted); margin-top:6px; }}
  .truncated {{ font-size:12px; color:var(--muted); margin:4px 0 0; }}
  code {{ font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; }}
</style></head><body>

<header>
  <h1>Outputs guide &mdash; fairness audit of pretrained face verification models</h1>
  <p>Every file this project produces, in the order it is produced, with a note on
  what it contains and how to read the numbers. Generated from the current
  contents of <code>results/</code> and <code>metadata/</code>.</p>
  <ul class="status">
    <li><strong>Dataset:</strong> 9 participants, 34 usable images, 561 pairs</li>
    <li><strong>Models:</strong> ArcFace, AdaFace, EdgeFace</li>
    {status}
  </ul>
</header>

<nav>{nav}</nav>

<main>
{section("data", "1", "The data", stage_data())}
{section("align", "2", "Face detection, alignment and quality control", stage_alignment())}
{section("embed", "3", "Embeddings", stage_embeddings())}
{section("pairs", "4", "Pair scoring", stage_pairs())}
{section("metrics", "5", "Headline verification metrics", stage_metrics())}
{section("unc", "6", "How much to trust the numbers", stage_uncertainty())}
{section("occ", "7", "Which face regions matter", stage_occlusion())}
{section("fair", "8", "Fairness analysis by demographic group", stage_fairness())}
{section("files", "9", "Complete file index", stage_files())}
{section("gloss", "", "Glossary", glossary())}
</main>
</body></html>"""

    OUTPUT.write_text(body, encoding="utf-8")
    return OUTPUT


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--open", action="store_true", help="open in the browser")
    args = parser.parse_args()

    path = build()
    size = path.stat().st_size / 1024
    print(f"Wrote {path}  ({size:.0f} KB)")
    print("Open it in a browser - everything is embedded, no server needed.")
    if args.open:
        webbrowser.open(path.as_uri())


if __name__ == "__main__":
    main()
