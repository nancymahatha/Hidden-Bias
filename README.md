# A Fairness and Explainability Evaluation of Pretrained Face Verification Models Across Five Nepali Ethnic Groups

A controlled, feasibility-oriented fairness audit of three pretrained face
verification models on a newly collected Nepali facial dataset spanning five
self-identified ethnic groups: **Chettri, Brahmin, Madheshi, Newar, Tamang_Rai**.

**Author:** Nancy Mahatha · **Type:** individual academic project · **Duration:** 7 weeks

---

## Start here — the whole project in plain language

Imagine a face-check app at an airport: it compares two photos and says "same
person" or "different person." We asked a simple question about three such apps
(**ArcFace, AdaFace, EdgeFace**): *do they make mistakes more often for some
Nepali ethnic groups than for others?*

To find out, we collected photos from **50 volunteers** (10 from each of five
groups, 3 angles each = 150 photos), ran all three models through the **exact
same steps**, and counted every wrong "same person" decision.

**The short answer:** all three models are nearly perfect overall (about 100%
correct). But when you look *inside* that near-perfect score, one group is
wrongly matched far more often than another, in **all three models**. The models
are not equally accurate for everyone, even though their headline accuracy looks
identical.

**Important limit:** this is a small, controlled study of 50 people. It shows a
real difference *in this sample*. It does **not** measure fairness across all of
Nepal, and it does **not** claim to know *why* the difference exists.

The rest of this README walks you from the absolute basics, through the results,
to the statistical proofs that the finding is not a fluke — and then shows you
how to reproduce everything.

---

## Table of contents

1. [The basics — no background needed](#1-the-basics--no-background-needed)
2. [The question and the three models](#2-the-question-and-the-three-models)
3. [The dataset](#3-the-dataset)
4. [Results — what we found](#4-results--what-we-found)
5. [Proofs — how we know it is real](#5-proofs--how-we-know-it-is-real)
6. [Explainability — what the models look at](#6-explainability--what-the-models-look-at)
7. [Mitigation — a fix that needs no labels](#7-mitigation--a-fix-that-needs-no-labels)
8. [Limitations — what this cannot show](#8-limitations--what-this-cannot-show)
9. [Reproducing the project](#9-reproducing-the-project)
10. [Where everything lives](#10-where-everything-lives)
11. [Figures](#11-figures)
12. [Data availability and ethics](#12-data-availability-and-ethics)

---

## 1. The basics — no background needed

If you have never worked with face recognition before, this section gives you
the handful of ideas you need. Each term is explained in plain words first.

**Face verification = "Are these two photos the same person?"**
This is different from face *identification* ("Who is this person?"). Verification
only ever compares a pair of photos and returns a number.

**An embedding = a face reduced to a list of numbers.**
A model turns each 112×112 face crop into a list of 512 numbers (a "fingerprint"
of the face). Two photos of the same person produce fingerprints that point in
nearly the same direction; two different people produce fingerprints that point
in different directions.

**Cosine similarity = how closely two fingerprints point the same way.**
It is a score from −1 to +1. Higher means "more likely the same person."

**A threshold = the cut-off line.**
We pick one number. Any pair scoring above it is accepted as "same person";
anything below is rejected. Moving the line trades one kind of mistake for
another.

**Genuine and impostor pairs.**
A **genuine pair** is two photos of the *same* person (correct answer: accept).
An **impostor pair** is two photos of *different* people (correct answer: reject).
Every person has 3 photos, so 3 genuine pairs per person; every pair of photos
from different people is an impostor pair.

**The four words you will see everywhere:**

| Word | Plain meaning |
|---|---|
| **FMR** (False Match Rate) | How often two *different* people are wrongly accepted. The dangerous mistake — a stranger gets through. |
| **FNMR** (False Non-Match Rate) | How often the *same* person is wrongly rejected. Annoying, but not a security breach. |
| **TAR** (True Accept Rate) | How often the *same* person is correctly accepted. `TAR = 100% − FNMR`. |
| **EER** (Equal Error Rate) | The single point where FMR and FNMR are equal — a quick summary of overall accuracy. Lower is better. |

We also report **ROC AUC**: a single number from 0 to 1 summarising how well the
score separates genuine from impostor pairs at *every* possible threshold. 1.0
means perfect separation.

**The key insight of this project:** a model can score 100% TAR and 0% EER and
*still* be unfair. If one group has a 6.7% false match rate and another has 0%,
the overall average still looks near-perfect because the affected group is only
one fifth of the sample. That is why we look **inside** the headline number,
group by group, instead of stopping at "accuracy is 100%."

---

## 2. The question and the three models

**The narrow question:** *Do measurable demographic performance differences
exist in pretrained face verification models on this sample, and are those
differences consistent across architectures?*

**Why three models?** If only one model shows a gap, it might just be a quirk of
that one design. If all three show it, the pattern is more likely to be a
property of the task or the data rather than a single implementation detail.

| Model | Role | Checkpoint |
|---|---|---|
| ArcFace | baseline | InsightFace `buffalo_l` (w600k_r50) |
| AdaFace | quality-adaptive | IR-50 / MS1MV2 |
| EdgeFace | lightweight | EdgeFace-S (γ=0.5) |

All three are **pretrained** — we did not train or fine-tune them. All three run
through an **identical** protocol: same detector, same alignment, same pair
construction, same metrics. So any difference between them is attributable to
the model, not to the pipeline.

**Metrics computed:** FMR, FNMR, TAR/GAR, EER, ROC, DET, and genuine/impostor
similarity distributions — reported overall and per demographic group, with
subject-clustered bootstrap confidence intervals, effect sizes, and a
permutation test.

---

## 3. The dataset

| Item | Value |
|---|---|
| Participants | **50** (10 per ethnic group) |
| Ethnic groups | Chettri, Brahmin, Madheshi, Newar, Tamang_Rai |
| Sex | 25 female, 25 male |
| Age band | 20 young, 20 adult, 10 old |
| Skin tone (self-annotated, Monk 1–10) | light 8, medium 38, dark 4 |
| Images collected | 150 |
| Images usable after detection + quality control | 150 |
| Pairs per model | **11,175** = 150 genuine + 11,025 impostor |
| Within-group impostor pairs per ethnic group | 405 |

All photos are anonymised before any model sees them: each file is named
`P###_<angle>.jpg`, and the real-name-to-ID map never leaves this machine.

**Ethnicity is self-reported only.** It is never inferred from a surname, from
appearance, or from any other indirect cue — inferring it would invalidate the
comparison the study exists to make, and the project requirement forbids it.
Labels are entered in `ANNOTATE.html`, which offers constrained dropdowns and
auto-numbered unique labels, validated by `src/import_annotation.py` before
becoming `metadata/participants.csv`.

**Skin tone is self-annotated** on the Monk Skin Tone Scale (1–10) for all 50
participants and binned into light (8), medium (38), and dark (4). Because the
dark group has only 4 participants, skin-tone comparisons involving that cell
are flagged as suggestive. A pixel-measured ITA proxy was explored but did not
track the self-annotation (Spearman −0.34, p = 0.016), so the self-annotated
labels are used.

---

## 4. Results — what we found

### 4.1 Overall performance: near-perfect, at the ceiling

Measured on the final balanced sample (150 genuine / 11,025 impostor pairs per
model):

| Model | ROC AUC | EER [95% CI] | TAR @ FMR=1% [95% CI] |
|---|---|---|---|
| ArcFace | 1.0000 | 0.036% [0.000%, 0.082%] | 100.0% [100.0%, 100.0%] |
| AdaFace | 1.0000 | 0.000% [0.000%, 0.000%] | 100.0% [100.0%, 100.0%] |
| EdgeFace | 1.0000 | 0.018% [0.000%, 0.041%] | 100.0% [100.0%, 100.0%] |

Intervals are 95% **subject-level** bootstrap intervals (resampling the 50
people, 2,000 times). Genuine and impostor score piles barely overlap, which is
why every headline number sits at the ceiling.

![Genuine vs impostor similarity distributions](results/readme_figures/02_scores.png)

### 4.2 The headline finding: false-match disparities in all three models

Every group difference is reported with a subject-clustered 95% bootstrap
interval, and is called a finding only where that interval excludes the null.

- **TAR sits at its ceiling (100.0%)** across all ethnic, gender, age, and
  skin-tone groups in all three models. The permutation tests on TAR return
  `p = 1.0` because there is no measurable room to vary at this sample size —
  this is read as **underpowered for TAR**, *not* as proof of equal treatment.
- **False-match-rate (FMR) disparities are detected in all three models.**
  The disparity shows up in *false accepts* (strangers wrongly matching), not in
  *true accepts*.

**Ethnicity** — at one global threshold (global FMR = 1%):

| Model | Best group | Worst group | FMR gap [95% bootstrap CI] | CI excludes 0? |
|---|---|---|---|---|
| ArcFace | Chettri (0.0%) | Madheshi (6.7%) | 6.67 pp [2.71, 25.28] | yes |
| AdaFace | Chettri (0.2%) | Madheshi (6.4%) | 6.17 pp [2.65, 16.34] | yes |
| EdgeFace | Chettri (0.2%) | Newar (4.0%) | 3.70 pp [1.67, 16.11] | yes |

Chettri has the lowest FMR in all three models. Madheshi is worst in ArcFace and
AdaFace; EdgeFace has a near-tie between Newar and Madheshi. The **gap** (worst
minus best) is the quantity with the honest wide interval — notice the upper
bounds reach 16–25 percentage points, because a handful of look-alike faces
drive the false matches.

![False-match rate by ethnic group](results/readme_figures/03_ethnicity_fmr.png)

**Gender** — the most consistent directional finding:

**Female** participants have a higher FMR than male participants in **all three
models** (ArcFace 3.0% vs 0.5%; AdaFace 2.9% vs 0.8%; EdgeFace 2.6% vs 0.5%).
The gap is 2.44 / 2.15 / 2.07 percentage points respectively, and every
interval excludes zero. This is the one disparity whose worst group is the same
in all three models.

**Age and skin tone** — FMR gaps also exclude zero in all three models, but the
worst group flips between models, and the dark skin-tone cell has only 4
participants, so those are reported as suggestive rather than stable.

![FMR by sex and within-vs-cross ethnicity false matches](results/readme_figures/04_gender_and_within.png)

Full detail — exact Clopper–Pearson intervals, Holm-corrected effect sizes,
quality-stratified confound checks, cluster-robust regression, and limitations —
is in [`FAIRNESS_REPORT.md`](FAIRNESS_REPORT.md).

### 4.3 Are the models encoding demographic signal at all?

Two checks say yes, the 512-number face fingerprints carry demographic
information:

- **Linear probing:** train a simple classifier on the frozen embeddings to
  predict ethnicity. Accuracy is **43.3% / 34.0% / 36.7%** (ArcFace / AdaFace /
  EdgeFace) against a **20%** chance baseline for five groups; permutation
  `p = 0.0099` for all three. Gender prediction is 68% / 75% / 84% against 50%
  chance. This is a property of the data and the pretrained representations, not
  evidence of a deliberate rule.
- **Within-group vs cross-group impostor similarity:** two strangers from the
  *same* ethnic group score higher on average than two strangers from *different*
  groups — ArcFace 0.0463 vs 0.0230 (Cohen's d = 0.30), AdaFace 0.0425 vs 0.0216
  (d = 0.27), EdgeFace 0.0834 vs 0.0450 (d = 0.32), all `p < 0.001`. Faces from
  the same group look more alike to these models, which makes within-group
  impostor pairs easier to confuse.

![ArcFace embeddings in PCA and t-SNE space](results/readme_figures/05_embeddings.png)

---

## 5. Proofs — how we know it is real

A reviewer will ask: *"Could this gap just be luck, blurry photos, or a few
weird faces?"* This section answers each objection with a specific test. Every
number comes from a committed CSV in `results/`.

### Proof 1 — Exact counts and binomial intervals (not a guess)

Every per-group rate is printed with its raw counts (`n_false_matches` /
`n_impostor_within`) and an **exact Clopper–Pearson** 95% interval, not a normal
approximation. At this sample size the approximation collapses to zero width
wherever a group has no errors, which would falsely claim certainty exactly
where the comparison is being made. A group with 0 errors reads as *bounded*
(e.g. 0.00% to 0.91%), never as *perfect*.

### Proof 2 — Subject-level bootstrap (2,000 resamples of whole people)

Pairs are **not independent**: one person with 3 photos contributes 3 genuine
pairs, and a distinctive face appears in many impostor pairs. So we resample
**whole people**, keeping all of a person's pairs together, 2,000 times.

- **Within-group ethnic FMR gap** — the 95% interval excludes zero in all three
  models: ArcFace **6.67% [2.71%, 25.28%]**, AdaFace **6.17% [2.65%, 16.34%]**,
  EdgeFace **3.70% [1.67%, 16.11%]**. This is the honest interval for the gap;
  its width is the main reason we call this a pilot, not a population estimate.
- **Overall metrics** — EER, TAR @ 1% FMR, and ROC AUC sit at the ceiling
  (EER 0.036% [0, 0.082%] for ArcFace, 0.018% [0, 0.041%] for EdgeFace, 0.0%
  for AdaFace; TAR 1.000; AUC 1.000). The overall intervals are tiny because the
  task is easy; **all the uncertainty lives in the gap**.

Source: `results/fairness_<model>_ethnicity_disparity.csv` and
`results/<model>_bootstrap_ci.csv`.

### Proof 3 — Two-way cluster-robust regression, controlling for blur

Because an impostor pair involves two people, its errors are correlated with
other pairs sharing either person. We fit a linear probability model on the
0/1 false-match outcome with **two-way cluster-robust standard errors**
(clustered on both participants, Cameron–Gelbach–Miller), with standardised
blur added as a covariate. A linear probability model is used instead of
logistic regression because two groups record zero false matches, where the
logistic coefficient has no finite maximum.

**Joint Wald test that all ethnic group coefficients are zero (df = 4):**

| Model | Quality-adjusted χ² | p | Unadjusted χ² | p | Blur p |
|---|---|---|---|---|---|
| ArcFace | 11.34 | 0.0230 | 11.69 | 0.0198 | 0.139 |
| AdaFace | 38.42 | < 0.0001 | 37.01 | < 0.0001 | 0.172 |
| EdgeFace | 12.88 | 0.0119 | 13.37 | 0.0096 | 0.553 |

All three clear `p < 0.025` **after** controlling for blur, and blur itself is
never significant. So the group effect is not a blur artefact.

**An honest caveat:** the *pairwise* contrasts (each group vs Brahmin) are all
non-significant (`p = 0.14–0.83`). The joint test says "the groups are not all
equal"; it does **not** let us name one specific group as significantly worse
than Brahmin. We report the observed ordering descriptively, not as a
pairwise verdict.

Source: `results/cluster_robust_<model>_ethnicity.csv`.

### Proof 4 — Quality-stratified confound check

Impostor pairs are scored by the quality of their *worse* image, split into
three quality tertiles, and each group's FMR is recomputed **inside** each
tertile. If the ordering survives within tertiles, quality is not the
explanation. In our data the gap survives in some tertiles but the worst group
shifts between tertiles (Tamang_Rai / Madheshi / Brahmin), because cells are
small and one look-alike pair can move a cell. This is reported as **unstable
across quality strata** — a genuine limitation, not hidden. The
`top_participant_share` column records what fraction of a cell's false matches
come from one person.

Source: `results/quality_stratified_<model>.csv` and
`results/quality_stratified_summary.csv`.

### Proof 5 — The Biometric Menagerie (why we resample whole people)

Some people's faces match many strangers simply because they have a common,
average-looking face (Doddington 1998; Yager & Dunstone 2010). This is a
property of the face itself, not blur or photo quality. In this cohort:

**The top 5 of 50 people carry 45.6%–50.6% of all within-group false matches**
(AdaFace 45.6%, EdgeFace 49.0%, ArcFace 50.6%) — versus 10% if false matches
were spread evenly.

This is exactly *why* Proof 2 resamples whole people and Proof 3 clusters on
both participants: a look-alike pair travels together in the resample, so the
interval honestly reflects that a few faces dominate the errors.

### Proof 6 — Cross-model agreement

A difference is only a property of the population if it survives a change of
embedder. Kendall's tau compares the group ordering (by FMR at the global
threshold) between models: ethnicity AdaFace vs ArcFace τ = 0.800 (sign
agreement 90%), ArcFace vs EdgeFace τ = 0.600 (80%), AdaFace vs EdgeFace
τ = 0.400 (70%). Gender ordering is identical (100% sign agreement) in all
three pairs. Note the three models were scored on the *same* images, so their
errors are correlated — this shows the pattern is not a quirk of one
architecture, not independent confirmation.

Source: `results/cross_model_summary.csv` and `results/cross_model_*_ranks.csv`.

### Proof 7 — What the permutation test does *not* prove

The permutation test (10,000 label shuffles, seed 42) only tests the TAR gap,
and returns `p = 1.0` because every group sits at TAR 1.000 — there is no
spread to test. **No FMR permutation p-value is reported.** The evidence for
the FMR gap is the bootstrap CI (Proof 2) and the cluster-robust test
(Proof 3). We state this plainly rather than leaning on a vacuous p-value.

### Proofs at a glance

| Objection | Test | Result | File |
|---|---|---|---|
| "Is the gap luck?" | Subject bootstrap, 2,000 resamples | Gap CI excludes 0 in all 3 models | `fairness_<m>_ethnicity_disparity.csv` |
| "Is it blurry photos?" | Cluster-robust LPM + blur control | Joint Wald p = 0.023 / <0.0001 / 0.012; blur n.s. | `cluster_robust_<m>_ethnicity.csv` |
| "Is one group really worse?" | Pairwise contrasts vs Brahmin | All n.s. (p 0.14–0.83) — do not name one | `cluster_robust_<m>_ethnicity.csv` |
| "Is it a quality artefact?" | Quality tertiles | Unstable across tertiles; reported as such | `quality_stratified_<m>.csv` |
| "Is it just a few weird faces?" | Top-5 share of false matches | 46–51% from 5 of 50 people → resample people | `results/quality_stratified_<m>.csv` |
| "Is it one model's quirk?" | Kendall's tau across models | 70–90% sign agreement (ethnicity), 100% (gender) | `cross_model_summary.csv` |
| "Does the TAR permutation confirm it?" | TAR permutation | p = 1.0, underpowered — no FMR p reported | `fairness_<m>_ethnicity_permutation.csv` |

---

## 6. Explainability — what the models look at

Two complementary methods, both reported per model and per group in
`results/journal_xai_by_ethnicity.csv`.

**Occlusion sensitivity** masks one facial region at a time on the aligned
112×112 crop and measures the drop in genuine-pair similarity — a *causal*
probe, because the region is physically removed, not merely highlighted. The
ordering is **identical in all three models**:

**left eye > right eye > nose > mouth > cheeks**

(e.g. ArcFace mean drops −0.060 / −0.052 / −0.038 / −0.029 / −0.018). No
occlusion region shows a significant ethnicity difference in any model, so
occlusion does not explain the fairness gap.

**Grad-CAM** weights the last convolutional feature map by backpropagated
gradients to show where the embedding attends. ArcFace concentrates 44.7% of
its attention on the face core, AdaFace 19.8%, EdgeFace 13.9%; only AdaFace
shows a significant difference in core attention across ethnic groups
(Kruskal–Wallis p = 0.0204), but the pattern does not track the FMR gaps, so
Grad-CAM is reported as descriptive only.

![Explainability methods schematic](results/readme_figures/06_xai_methods.png)

![Occlusion sensitivity by facial region](results/readme_figures/06_occlusion.png)

The Grad-CAM overlays themselves are **not committed** — they are images of
identifiable participants, so `.gitignore` excludes `results/gradcam/*.png`.
The attention statistics are committed as CSVs in `results/gradcam/`; regenerate
the overlays locally with `python src/gradcam_xai.py`.

---

## 7. Mitigation — a fix that needs no labels

**Cohort S-Norm** rescales each pair score by the mean and standard deviation of
that image's similarity to a cohort of *other* identities. It is post-hoc and
model-agnostic: no demographic labels are used at test time, and no retraining
is needed.

Applied to all three models it cuts the ethnicity FMR gap by **37.0% (ArcFace),
32.0% (AdaFace), 6.7% (EdgeFace)**, and the sex gap by **42.4% / 44.8% /
35.7%**, while TAR stays at 1.0. Full table:
`results/journal_mitigation_snorm.csv`.

![Cohort S-Norm gap reduction](results/readme_figures/08_mitigation.png)

---

## 8. Limitations — what this cannot show

- **Small balanced sample:** 10 participants per ethnic group (n = 50 total).
  Per-group intervals are wide; this is a controlled pilot, not a
  population-level estimate for Nepal.
- **Underpowered for TAR:** with few hundred genuine pairs and most groups at
  TAR 1.000, a true-accept disparity would have to be very large to detect. No
  measurable TAR gap is *not* proof of equal treatment.
- **No metric below 1% FMR:** TAR at FMR = 0.1% is omitted because the impostor
  pair count is roughly an order of magnitude short of what that operating point
  needs.
- **One device, one session:** same-session genuine pairs are easier than the
  cross-session pairs used in benchmark evaluations, so absolute numbers are
  optimistic; no cross-camera or cross-session claim is supported.
- **Skin tone is a coarse self-report** (light 8 / medium 38 / dark 4); the dark
  cell has too few impostor pairs and is flagged as suggestive.
- **Age is a three-band self-report** (young / adult / old), not numeric, so no
  age-gradient analysis is possible.
- **Ethnicity is self-reported and not inferred**; group sizes reflect who was
  recruited, not the population.
- **The three models are not independent replications** — they were scored on
  the same images.
- **No causal claim about bias:** the study documents observed differences in
  this sample; it does not claim a model is "racist" or that any facial region
  causes the gap.

---

## 9. Reproducing the project

### Setup

```bash
python -m venv .torchenv
.torchenv/Scripts/pip install -r requirements.txt      # Windows
# source .torchenv/bin/activate && pip install -r requirements.txt   # Linux/macOS

# fetch vendored model code (git submodules)
git submodule update --init --recursive
```

Without the submodule step, `third_party/AdaFace` and `third_party/edgeface`
are empty and `model_zoo.py` cannot load those embedders. ArcFace still works,
since it comes from the `insightface` package.

Pretrained weights (not committed — they are large binary files):

```
ArcFace   -> ~/.insightface/models/buffalo_l/w600k_r50.onnx
AdaFace   -> models/adaface_ir50_ms1mv2.ckpt
EdgeFace  -> third_party/edgeface/checkpoints/edgeface_s_gamma_05.pt
```

### Run the full pipeline

```bash
bash run_all.sh          # detect → align → QC → embeddings → pairs → metrics → fairness
python show_results.py   # instant readable summary of results/
```

`run_all.sh` runs preprocessing, embeddings, pairing, metrics, bootstrap,
occlusion, score normalisation, and — if `metadata/participants.csv` exists —
the fairness runs, cross-model comparison, quality confound check,
cluster-robust model, and report. If the metadata is missing it skips those
stages and tells you to run `import_annotation.py` first.

### The pipeline stage by stage

```
detect -> align -> quality control -> embeddings -> pairs -> metrics -> fairness
```

| Stage | Script | Output |
|---|---|---|
| Anonymise + file | `src/materialise_dataset.py --apply` | `data/raw/extracted/<Angle>/P###_*.jpg` |
| Inventory | `src/create_inventory.py --force` | `metadata/image_inventory.csv` |
| Anonymised IDs | `src/assign_test_ids.py` | participant IDs `P001…` |
| Detection + alignment | `src/preprocess_faces.py` | `data/processed/retinaface_aligned/` |
| Quality control | `src/quality_check_aligned.py` | `metadata/aligned_quality_report.csv` |
| Eligible manifest | `src/create_eligible_manifest.py` | `metadata/eligible_aligned_images.csv` |
| Embeddings | `src/extract_embeddings.py --model <m>` | `results/<m>_embeddings.npz` |
| Pair scoring | `src/score_pairs.py --model <m>` | `results/<m>_pair_scores.csv` |
| Metrics + curves | `src/evaluate_model.py --model <m>` | `results/<m>_metrics.csv`, ROC/DET |
| Uncertainty | `src/bootstrap_ci.py --model <m>` | `results/<m>_bootstrap_ci.csv` |
| Occlusion sensitivity | `src/occlusion_sensitivity.py` | `results/occlusion_sensitivity*.csv` |
| Score normalisation | `src/score_normalization.py --model <m>` | `results/<m>_pair_scores_znorm.csv` |
| Per-group metrics | `src/fairness_analysis.py` | `results/fairness_<m>_<attr>_*.csv` |
| Quality confound | `src/quality_stratified.py` | `results/quality_stratified_<m>.csv` |
| Cluster-robust | `src/cluster_robust.py` | `results/cluster_robust_<m>_<attr>.csv` |
| Cross-model | `src/cross_model_fairness.py` | `results/cross_model_*.csv` |
| Report | `src/fairness_report.py` | `FAIRNESS_REPORT.md` |

Detector: **SCRFD-10GF** (`det_10g.onnx`) on onnxruntime, aligned with
`face_align.norm_crop` to 112×112, `MIN_CONFIDENCE = 0.70`. The output folder
keeps its legacy `retinaface_aligned` name for continuity.

**Design rule:** scripts are *stages*, not a framework. Each reads files from
`metadata/` or `results/`, writes new files there, and prints a short summary.
No script imports another's output at runtime — the CSVs on disk are the
interface. That is why you can re-run any single stage after a fix.

For the full script-by-script guide, including shared modules and the
recommended code-reading order, see [`CODE_GUIDE.md`](CODE_GUIDE.md).
For collection and annotation instructions, see [`DATA_COLLECTION.md`](DATA_COLLECTION.md).
For the full statistical report, see [`FAIRNESS_REPORT.md`](FAIRNESS_REPORT.md).

---

## 10. Where everything lives

| If you want to… | Open |
|---|---|
| read the plain-language overview | this README, [Start here](#start-here--the-whole-project-in-plain-language) |
| read the full findings and proof tables | [`FAIRNESS_REPORT.md`](FAIRNESS_REPORT.md) |
| understand every script and its order | [`CODE_GUIDE.md`](CODE_GUIDE.md) |
| collect and annotate new photos | [`DATA_COLLECTION.md`](DATA_COLLECTION.md) + `ANNOTATE.html` (build with `src/build_annotation_html.py`) |
| understand every *output* file | `OUTPUTS_GUIDE.html` (run `python src/build_outputs_guide.py`) |
| see the results as charts | [`results/readme_figures/`](results/readme_figures/) or [Figures](#11-figures) |
| see the exact numbers behind a claim | [`results/`](results/) CSVs |
| push and present the work on GitHub | [`GITHUB_WORKFLOW.md`](GITHUB_WORKFLOW.md) |

**Folder map:**

```
fusemachine/
├── data/                       images — NEVER commit (gitignored)
├── metadata/
│   ├── participants.csv        ← generated by import_annotation.py (gitignored)
│   ├── private/                ← GITIGNORED: id_map, photo_angles, annotation, person_roster
│   └── public/                 ← de-identified, safe to publish
├── models/                     pretrained weights — never commit
├── results/                    computed outputs (flat CSVs + figures)
├── src/                        all code
├── third_party/                vendored AdaFace / EdgeFace model code (submodules)
├── FAIRNESS_REPORT.md          generated report — primary written output
├── CODE_GUIDE.md               script-by-script guide
├── DATA_COLLECTION.md          collection protocol
├── GITHUB_WORKFLOW.md          publishing guide
├── run_all.sh                  full pipeline
└── show_results.py             terminal summary of results/
```

---

## 11. Figures

Every panel below is built from the committed result tables by
`python src/make_readme_figures.py` and lives in
[`results/readme_figures/`](results/readme_figures/).

### 01 · Dataset

Counts by ethnicity, sex, age, and skin tone are described in
[`metadata/public/participants.csv`](metadata/public/participants.csv); no
photographs are published.

### 02 · Score distributions

![Genuine vs impostor similarity distributions](results/readme_figures/02_scores.png)

### 03 · Headline finding — ethnicity FMR

![False-match rate by ethnic group](results/readme_figures/03_ethnicity_fmr.png)

### 04 · Gender gap and within-ethnicity concentration

![FMR by sex and within-vs-cross ethnicity false matches](results/readme_figures/04_gender_and_within.png)

### 05 · Embedding geometry

![ArcFace embeddings in PCA and t-SNE space](results/readme_figures/05_embeddings.png)

### 06 · Explainability — occlusion sensitivity

![Occlusion sensitivity by facial region](results/readme_figures/06_occlusion.png)

### 07 · Explainability — Grad-CAM

![Explainability methods schematic](results/readme_figures/06_xai_methods.png)

The Grad-CAM attention grid is **not** shown here: it contains identifiable
participant photographs and is excluded by `.gitignore`
(`results/gradcam/*/*.png`). The attention statistics are committed as CSVs in
`results/gradcam/`; regenerate the overlays locally with
`python src/gradcam_xai.py`.

### 08 · Mitigation — cohort S-Norm

![Cohort S-Norm gap reduction](results/readme_figures/08_mitigation.png)

---

## 12. Data availability and ethics

**The dataset is not in this repository and will not be published.** It consists
of photographs and biometric embeddings of identifiable volunteers collected
under informed consent for academic analysis only.

What is committed instead:

- all source code and documentation;
- `metadata/public/` — the metadata CSVs with every source filename replaced by
  a stable SHA-256 token, so the pipeline's behaviour is documented without
  naming anyone (regenerate with `python src/sanitise_metadata.py`);
- aggregate result tables and figures.

`.gitignore` excludes `data/`, `models/`, `results/*.npz` (embeddings are
biometric templates), model checkpoints, and the top-level `metadata/` CSVs.
The link between a de-identified photo and the person it came from lives only in
`metadata/private/` (`id_map.csv`, `annotation.csv`, `photo_angles.csv`), which
is gitignored and must never be published.

Every photo the models see is named `P###_<angle>.jpg`. No filename in
`data/raw/` contains a person's name; `src/materialise_dataset.py` enforces that
and writes the audit trail.

**Ethics:**

- Participation is voluntary, with written consent obtained before image capture.
- Participants are represented only by anonymised IDs (`P001…`); identity
  information is kept separate from research identifiers.
- Data and biometric templates are stored locally and access is restricted to
  the researcher and authorised academic personnel.
- Demographic attributes are self-reported and recorded once, at collection.
- Results are interpreted as observed differences within a small controlled
  sample. No causal claims are made about demographic bias, and the occlusion
  analysis is not treated as proof that any facial region causes bias.
