# A Fairness and Explainability Evaluation of Pretrained Face Verification Models Across Five Nepali Ethnic Groups

A controlled, feasibility-oriented fairness audit of three pretrained face
verification models on a newly collected Nepali facial dataset spanning five
self-identified ethnic groups: **Newar, Madheshi, Brahmin, Chettri, Tamang_Rai**.

The project asks a narrow question: *do measurable demographic performance
differences exist in pretrained face verification models on this sample, and are
those differences consistent across architectures?* It is an academic audit, not
a production biometric system, and it explicitly does **not** claim to estimate
fairness across the population of Nepal.

**Author:** Nancy Mahatha · **Type:** individual academic project · **Duration:** 7 weeks

## Where to look

| If you want to… | Open |
|---|---|
| see the results as charts | [`results/readme_figures/`](results/readme_figures/) or the gallery below |
| read the findings | [`FAIRNESS_REPORT.md`](FAIRNESS_REPORT.md) |
| annotate a new batch of photos | [`ANNOTATE.html`](ANNOTATE.html) |
| understand what every script does and in what order | [`CODE_GUIDE.md`](CODE_GUIDE.md) |
| understand what every *output* file contains | [`OUTPUTS_GUIDE.html`](OUTPUTS_GUIDE.html) (run `python src/build_outputs_guide.py`) |
| read the complete terminating report | [`FINAL_PROJECT_REPORT.html`](FINAL_PROJECT_REPORT.html) |
| read the meeting script | [`MEETING_SCRIPTS.html`](MEETING_SCRIPTS.html) |

---

## What is evaluated

| Model | Role | Checkpoint |
|---|---|---|
| ArcFace | baseline | InsightFace `buffalo_l` (w600k_r50) |
| AdaFace | quality-adaptive | IR-50 / MS1MV2 |
| EdgeFace | lightweight | EdgeFace-S (γ=0.5) |

All three run through an **identical** protocol — same alignment, same pair
construction, same metrics — so any difference between them is attributable to
the model rather than the pipeline.

**Metrics:** FMR, FNMR, TAR/GAR, EER, ROC, DET, and the genuine/impostor
similarity distributions, computed overall and per demographic group, with
subject-clustered bootstrap confidence intervals, effect sizes and a permutation
test.

---

## Pipeline

```
detect -> align -> quality control -> embeddings -> pairs -> metrics -> fairness
```

| Stage | Script | Output |
|---|---|---|
| **Anonymise + file** | `src/materialise_dataset.py --apply` | `data/raw/extracted/<Angle>/P###_*.jpg` |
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

Run everything with `bash run_all.sh`.

### Fairness layer (demographic metadata required)

| Stage | Script | Purpose |
|---|---|---|
| Annotate | `ANNOTATE.html` + `src/build_annotation_html.py` | self-contained page: photos, dropdowns, auto-numbered unique labels |
| Import labels | `src/import_annotation.py --csv <export>` | validates labels → `metadata/participants.csv` |
| Schema | `src/demographics.py` | single source of truth for allowed category values |
| Normalisation | `src/score_normalization.py --model <m>` | cohort S-norm mitigation scores |
| Per-group metrics | `src/fairness_analysis.py` | FR15–FR18 |
| Cross-model | `src/cross_model_fairness.py` | FR19 |
| Report | `src/fairness_report.py` | assembles `FAIRNESS_REPORT.md` |

---

## Demographic metadata

Ethnicity is **self-reported only**. It is never inferred from a surname, from
appearance, or from any other indirect cue — inferring it would invalidate the
comparison the study exists to make, and the project requirement forbids it.

Labels are entered in `ANNOTATE.html`, which shows each person's photos with
their angle, offers constrained dropdowns for ethnicity, sex and age, and
generates a unique label (`newar young girl 1`, `… 2`) so two different people
who share every descriptor never collapse into one identity. The exported CSV is
validated by `src/import_annotation.py` before it becomes
`metadata/participants.csv`.

**Skin tone is self-annotated** on the Monk Skin Tone Scale (1–10) for all 50
participants and binned into `light` (8), `medium` (38), and `dark` (4). Because
the dark group has only 4 participants, skin-tone comparisons involving that
cell are flagged as suggestive.

---

## Results

Measured on the final balanced sample: **50 participants (10 per ethnic group;
25 female, 25 male; 20 young, 20 adult, 10 old), 150 images collected, 150
usable after detection and quality control, 150 genuine / 11,025 impostor
pairs.**

| Model | ROC AUC | EER [95% CI] | TAR @ FMR=1% [95% CI] |
|---|---|---|---|
| ArcFace | 1.0000 | 0.0% [0.0%, 0.1%] | 100.0% [100.0%, 100.0%] |
| AdaFace | 1.0000 | 0.0% [0.0%, 0.0%] | 100.0% [100.0%, 100.0%] |
| EdgeFace | 1.0000 | 0.0% [0.0%, 0.0%] | 100.0% [100.0%, 100.0%] |

Occlusion sensitivity is consistent across all three models — **left eye >
right eye > nose > mouth > cheeks** — which is the expected, interpretable
ordering and a useful cross-model check.

### Fairness

Every group difference is reported with a subject-clustered 95% bootstrap
interval. A difference is called a finding only where that interval excludes the
null value.

- **TAR sits at its ceiling (100.0%)** across all ethnic, gender, age, and
  skin-tone groups in all three models. The permutation tests on TAR return
  `p = 1.0` because there is no measurable room to vary at this sample size —
  this is read as underpowered for TAR, **not** as proof of equal treatment.
- **False-match-rate (FMR) disparities are detected in all three models.** At a
  single global threshold (global FMR = 1%):
  - **Ethnicity:** Chettri has the lowest FMR across all three models (ArcFace
    0.0%, AdaFace 0.2%, EdgeFace 0.2%), whereas **Madheshi** is highest in
    ArcFace (6.7%) and AdaFace (6.4%) and **Newar** is highest in EdgeFace
    (4.0%, with Madheshi at 3.7%). Two-way cluster-robust joint Wald tests
    confirm overall ethnic FMR variation in all three models (p = 0.0198,
    p < 0.0001, p = 0.0096).
  - **Gender:** **Female** participants have a higher FMR than male participants
    in **all three models** (ArcFace: 3.0% vs 0.5%). This is the most consistent
    directional disparity across architectures.
  - **Skin tone & age:** FMR gaps also exclude zero in all three models, though
    the worst group varies by model and the dark skin-tone cell has only 4
    participants.

Full detail, including exact Clopper-Pearson intervals, Holm-corrected effect
sizes, quality-stratified confound checks, cluster-robust regression, and
limitations: [`FAIRNESS_REPORT.md`](FAIRNESS_REPORT.md).

---

## Figures

Every panel below is built from the committed result tables by
`python src/make_readme_figures.py` and lives in
[`results/readme_figures/`](results/readme_figures/). The underlying raw figures
are in [`results/`](results/).

### 01 · Dataset

The dataset panel (ethnicity, sex, age and skin-tone counts) is described in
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
[`results/gradcam/`](results/gradcam/); regenerate the overlays locally with
`python src/gradcam_xai.py`.

### 08 · Mitigation — cohort S-Norm

![Cohort S-Norm gap reduction](results/readme_figures/08_mitigation.png)

---

## Explainability (XAI)

Two complementary methods are used; both are reported per model and per
demographic group in `results/journal_xai_by_ethnicity.csv`.

**Occlusion sensitivity** masks one facial region at a time on the aligned
112×112 crop and measures the drop in genuine-pair similarity. The ordering is
identical in all three models — **left eye > right eye > nose > mouth >
cheeks** — with mean drops of −0.060 / −0.052 / −0.038 / −0.029 / −0.018 for
ArcFace. This is a causal probe: the region is physically removed, not merely
highlighted.

**Grad-CAM** weights the last convolutional feature map by backpropagated
gradients to show where the embedding attends. ArcFace concentrates 44.7% of
its attention mass on the face core, AdaFace 19.8%, EdgeFace 13.9%; only
AdaFace shows a statistically significant difference in core attention across
ethnic groups (Kruskal–Wallis p = 0.0204).

The Grad-CAM overlays themselves are **not committed**: they are images of
identifiable participants, so `.gitignore` excludes `results/gradcam/*.png`.
The attention statistics are committed as CSVs in
[`results/gradcam/`](results/gradcam/); regenerate the overlays locally with
`python src/gradcam_xai.py`.

### Mitigation

Cohort S-Norm rescales each pair score by the mean and standard deviation of
that image's similarity to a cohort of *other* identities. It is post-hoc and
model-agnostic. Applied to all three models it cuts the ethnicity FMR gap by
**37.0%** (ArcFace), **32.0%** (AdaFace) and **6.7%** (EdgeFace), and the sex gap
by **42.4% / 44.8% / 35.7%**, while TAR remains 1.0. Full table:
`results/journal_mitigation_snorm.csv`.

---

## Data availability

The dataset is **not** in this repository and will not be published. It consists
of photographs and biometric embeddings of identifiable volunteers collected
under informed consent for academic analysis only.

What is committed instead:

- all source code and documentation;
- `metadata/public/` — the metadata CSVs with every source filename replaced by
  a stable SHA-256 token, so the pipeline's behaviour is documented without
  naming anyone. Regenerate with `python src/sanitise_metadata.py`;
- aggregate result tables and figures.

`.gitignore` excludes `data/`, `models/`, `results/*.npz` (embeddings are
biometric templates), model checkpoints, and the top-level `metadata/` CSVs.
The link between a de-identified photo and the person it came from lives only in
`metadata/private/` (`id_map.csv`, `annotation.csv`, `photo_angles.csv`), which
is gitignored and must never be published.

Every photo the models see is named `P###_<angle>.jpg`. No filename in
`data/raw/` contains a person's name; `src/materialise_dataset.py` enforces that
and writes the audit trail.

---

## Ethics

- Participation is voluntary, with written consent obtained before image capture.
- Participants are represented only by anonymised IDs (`P001…`); identity
  information is kept separate from research identifiers.
- Data and biometric templates are stored locally and access is restricted to
  the researcher and authorised academic personnel.
- Demographic attributes are self-reported and recorded once, at collection.
- Results are interpreted as observed differences within a small controlled
  sample. No causal claims are made about demographic bias, and the occlusion
  analysis is not treated as proof that any facial region causes bias.

---

## Reproducing

```bash
python -m venv .torchenv
.torchenv/Scripts/pip install -r requirements.txt      # Windows
# source .torchenv/bin/activate && pip install -r requirements.txt   # Linux/macOS

# pretrained weights (not committed):
#   ArcFace   -> ~/.insightface/models/buffalo_l/w600k_r50.onnx
#   AdaFace   -> models/adaface_ir50_ms1mv2.ckpt
#   EdgeFace  -> third_party/edgeface/checkpoints/edgeface_s_gamma_05.pt

bash run_all.sh
```

Model code is vendored under `third_party/` (AdaFace, EdgeFace) and loaded
through `src/model_zoo.py`, so every stage treats the three embedders
identically. Both are git submodules, so fetch them after cloning:

```bash
git submodule update --init --recursive
```

Without that step `third_party/AdaFace` and `third_party/edgeface` are empty and
`model_zoo.py` cannot load the AdaFace or EdgeFace embedders. ArcFace still works,
since it comes from the `insightface` package.
