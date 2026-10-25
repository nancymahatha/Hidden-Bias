# A Fairness and Explainability Evaluation of Pretrained Face Verification Models Across Five Nepali Ethnic Groups

A controlled, feasibility-oriented fairness audit of three pretrained face
verification models on a newly collected Nepali facial dataset spanning five
self-identified ethnic groups: **Madhesi, Newar, Tharu, Tamang, Bahun**.

The project asks a narrow question: *do measurable demographic performance
differences exist in pretrained face verification models on this sample, and are
those differences consistent across architectures?* It is an academic audit, not
a production biometric system, and it explicitly does **not** claim to estimate
fairness across the population of Nepal.

**Author:** Nancy Mahatha · **Type:** individual academic project · **Duration:** 7 weeks

## Where to look

| If you want to… | Open |
|---|---|
| understand what every script does and in what order | [`CODE_GUIDE.md`](CODE_GUIDE.md) |
| understand what every *output* file contains | [`OUTPUTS_GUIDE.html`](OUTPUTS_GUIDE.html) (run `python src/build_outputs_guide.py --open`) |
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
| Inventory | `src/create_inventory.py` | `metadata/image_inventory.csv` |
| Anonymised IDs | `src/assign_test_ids.py` | participant IDs `P001…` |
| Detection + alignment | `src/preprocess_retinaface.py` | `data/processed/retinaface_aligned/` |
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
| Annotate | `src/make_annotation_sheet.py` | builds the dropdown-validated `metadata/participants_annotation.xlsx` |
| Merge | `src/merge_demographics.py --form <file>` | validates labels → `metadata/participants.csv` |
| Schema | `src/demographics.py` | single source of truth for allowed category values |
| Normalisation | `src/score_normalization.py --model <m>` | cohort S-norm mitigation scores |
| Per-group metrics | `src/fairness_analysis.py` | FR15–FR18 |
| Cross-model | `src/cross_model_fairness.py` | FR19 |

---

## Demographic metadata

Ethnicity is **self-reported only**. It is never inferred from a surname, from
appearance, or from any other indirect cue — inferring it would invalidate the
comparison the study exists to make, and the project requirement forbids it.

Labels are entered by hand into `metadata/participants_annotation.xlsx`, which
constrains every categorical field with an Excel dropdown, then validated by
`src/merge_demographics.py`. See the "How to fill" sheet in that workbook for the
collection rules, including the skin-tone procedure.

**Skin tone:** one documented instrument for the whole dataset — Fitzpatrick I–VI
or Monk Skin Tone 1–10. Monk is preferred here: Fitzpatrick was designed to
describe sunburn response rather than skin colour and compresses the darker end,
which is precisely where bias tends to appear. Either instrument is mapped to
`light / medium / dark` by a fixed published rule, never by inspection.

---

## Results so far

Measured on the current sample (9 participants, 34 usable images, 561 pairs:
48 genuine / 513 impostor):

| Model | ROC AUC | EER | TAR @ FMR=1% | TAR @ FMR=0.1% |
|---|---|---|---|---|
| ArcFace | 0.9939 | 6.24% | 0.896 | 0.813 |
| AdaFace | 0.9392 | 6.24% | 0.833 | 0.813 |
| EdgeFace | 0.9855 | 8.26% | 0.792 | 0.625 |

Occlusion sensitivity is consistent across all three models — **eyes > nose >
mouth > cheeks** — which is the expected, interpretable ordering and a useful
cross-model check.

Subject-clustered 95% bootstrap intervals are wide by construction at this
sample size (ArcFace EER CI `[0.001, 0.115]`); they are reported rather than
hidden, and they are the reason the study is framed as feasibility-oriented.

**Demographic analysis (FR15–FR19) is pending collection of the full
~50-participant cohort.** The machinery is implemented and tested; it reports
`BLOCKED` rather than a number when a group is too small to support one.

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
biometric templates), model checkpoints, and the top-level `metadata/` CSVs,
which contain original upload filenames including participants' real names.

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
identically.
