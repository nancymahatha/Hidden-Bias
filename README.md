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
| read the findings | not yet published — see [Results](#results) |
| annotate a new batch of photos | `ANNOTATE.html` (run `python src/build_annotation_html.py`) |
| understand what every script does and in what order | [`CODE_GUIDE.md`](CODE_GUIDE.md) |
| understand what every *output* file contains | `OUTPUTS_GUIDE.html` (run `python src/build_outputs_guide.py`) |
| see what each file in `results/` is | [`results/README.md`](results/README.md) |
| know what is left to do | [`PROJECT_PLAN.md`](PROJECT_PLAN.md) |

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

**Skin tone is not currently collected**, so that dimension of the fairness
analysis has no data. Adding it requires one more dropdown and a re-annotation
pass; the schema already supports Monk 1–10 and Fitzpatrick I–VI.

---

## Results

**Deliberately withheld from this commit.** The numbers currently on disk were
measured on a 42-participant sample that has since grown to 48, so they are
superseded and would not reproduce from the data in this tree. Publishing a
metric whose underlying pair scores are not in the repository is worse than
publishing no metric, so the whole result set — per-model metrics, bootstrap
intervals, per-group fairness tables, cross-model ranks and the fairness report —
is held back and will be committed in one piece with the final run.

What *is* committed is everything needed to reproduce it: `src/` runs end to end
from raw images to `FAIRNESS_REPORT.md`, and
[`results/README.md`](results/README.md) documents every file the run emits.
`src/validate_metadata.py` and `src/check_collection.py` gate the data before
anything is scored, so the pipeline fails loudly rather than silently scoring a
half-annotated cohort.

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
