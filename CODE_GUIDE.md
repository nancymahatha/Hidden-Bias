# Code guide

Every script in this project, in the order you would run them. If you only read
one file to understand the codebase, read this one.

**Rule of thumb:** scripts are stages, not a framework. Each one reads files from
`metadata/` or `results/`, writes new files there, and prints a short summary.
No script imports another script's output at runtime — the CSVs on disk are the
interface. That means you can run any stage alone, re-run one stage after a fix,
or inspect intermediate results by opening a file.

---

## Shared modules (imported, never run directly)

These three hold the logic that must not diverge between stages.

| File | What it is | Used by |
|---|---|---|
| `src/model_zoo.py` | Uniform wrapper over ArcFace / AdaFace / EdgeFace. Handles each model's input convention (BGR vs RGB, scaling) and L2-normalises the output, so cosine similarity is a dot product everywhere. | `extract_embeddings.py`, `score_pairs.py`, `occlusion_sensitivity.py` |
| `src/verification.py` | The metric definitions: `eer()`, `tar_at_fmr()`, `roc_auc()`, `summarise()`. One implementation, so every model is scored identically. | `evaluate_model.py`, `bootstrap_ci.py`, `fairness_analysis.py` |
| `src/demographics.py` | The demographic schema: allowed category values, validation rules, age-banding, skin-tone grouping, and the self-report guard. Single source of truth for what a valid label is. | `merge_demographics.py`, `make_annotation_sheet.py`, `fairness_analysis.py` |

---

## Stage 1 — Data preparation

| Script | Input | Output | Command |
|---|---|---|---|
| `create_inventory.py` | `data/raw/extracted/` | `metadata/image_inventory.csv` | `python src/create_inventory.py` |
| `assign_test_ids.py` | inventory | participant IDs `P001…` | `python src/assign_test_ids.py` |
| `validate_images.py` | raw images | validation report | `python src/validate_images.py` |
| `validate_metadata.py` | inventory | completeness check | `python src/validate_metadata.py` |
| `summarize_metadata.py` | inventory | counts per angle/participant | `python src/summarize_metadata.py` |

## Stage 2 — Detection, alignment, quality

| Script | Input | Output | Command |
|---|---|---|---|
| `preprocess_retinaface.py` | raw images | `data/processed/retinaface_aligned/`, `metadata/retinaface_preprocessing_report.csv` | `python src/preprocess_retinaface.py` |
| `quality_check_aligned.py` | aligned crops | `metadata/aligned_quality_report.csv` | `python src/quality_check_aligned.py` |
| `create_eligible_manifest.py` | the two reports above | `metadata/eligible_aligned_images.csv` | `python src/create_eligible_manifest.py` |

## Stage 3 — Embeddings

| Script | Input | Output | Command |
|---|---|---|---|
| `extract_embeddings.py` | eligible manifest | `results/<model>_embeddings.npz` | `python src/extract_embeddings.py --model arcface` |

## Stage 4 — Pair scoring

| Script | Input | Output | Command |
|---|---|---|---|
| `score_pairs.py` | embeddings | `results/<model>_pair_scores.csv` | `python src/score_pairs.py --model arcface` |
| `score_normalization.py` | embeddings | `results/<model>_pair_scores_znorm.csv`, `<model>_cohort_stats.csv` | `python src/score_normalization.py --model arcface` |

`score_normalization.py` is optional but worth running: it produces the
cohort-normalised scores that let you test whether a group gap is a score-scale
artefact rather than a real difference.

## Stage 5 — Metrics and uncertainty

| Script | Input | Output | Command |
|---|---|---|---|
| `evaluate_model.py` | pair scores | `<model>_metrics.csv`, `<model>_summary.csv`, ROC + DET PNGs | `python src/evaluate_model.py --model arcface` |
| `bootstrap_ci.py` | pair scores | `<model>_bootstrap_ci.csv`, bootstrap distribution PNG | `python src/bootstrap_ci.py --model arcface --n-boot 2000` |

## Stage 6 — Explainability

| Script | Input | Output | Command |
|---|---|---|---|
| `occlusion_sensitivity.py` | aligned crops + models | `occlusion_sensitivity.csv`, `_summary.csv`, 2 PNGs | `python src/occlusion_sensitivity.py --models arcface adaface edgeface` |

## Stage 7 — Demographics (FR2)

| Script | Input | Output | Command |
|---|---|---|---|
| `make_annotation_sheet.py` | current embeddings | `metadata/participants_annotation.xlsx` | `python src/make_annotation_sheet.py` |
| `merge_demographics.py` | the filled sheet **or** a form export | `metadata/participants.csv`, `metadata/demographics_validation_report.csv` | `python src/merge_demographics.py --form metadata/participants_annotation.xlsx` |

## Stage 8 — Fairness analysis (FR15–FR18)

| Script | Input | Output | Command |
|---|---|---|---|
| `fairness_analysis.py` | pair scores + `participants.csv` | `fairness_<model>_<attr>_groups/disparity/effects/permutation.csv` + 3 PNGs | `python src/fairness_analysis.py --all-models --all-attributes` |

## Utilities

| Script | Purpose | Command |
|---|---|---|
| `make_demo_demographics.py` | Fabricates labels so the fairness code can be tested without real data. Everything it produces is tagged `DEMO_SYNTHETIC`. | `python src/make_demo_demographics.py --groups 3` |
| `sanitise_metadata.py` | Writes de-identified copies of the metadata CSVs into `metadata/public/`, replacing upload filenames (which contain participants' real names) with SHA-256 tokens. Run before publishing anything. | `python src/sanitise_metadata.py` |
| `build_outputs_guide.py` | Generates `OUTPUTS_GUIDE.html` — one page explaining every output file. | `python src/build_outputs_guide.py --open` |
| `show_results.py` (project root) | Prints a readable summary of existing results. Recomputes nothing, so it is instant. | `python show_results.py` |

---

## Superseded scripts — `src/legacy/`

These are the original ArcFace-only versions, kept for provenance. They are
**not** part of the current pipeline and nothing imports them. Use the
generalised replacements instead.

| Legacy script | Superseded by |
|---|---|
| `legacy/detect_faces.py` | `preprocess_retinaface.py` |
| `legacy/preprocess_yunet.py` | `preprocess_retinaface.py` (YuNet path abandoned — it missed too many faces) |
| `legacy/extract_arcface_embeddings.py` | `extract_embeddings.py --model arcface` |
| `legacy/score_arcface_pairs.py` | `score_pairs.py --model arcface` |
| `legacy/evaluate_arcface.py` | `evaluate_model.py --model arcface` |
| `legacy/validate_aligned.py` | `quality_check_aligned.py` |
| `legacy/test_torch_input.py` | one-off debugging scratch |

---

## Folder map

```
fusemachine/
├── data/                       images — NEVER commit (gitignored)
│   ├── raw/extracted/          original uploads
│   └── processed/              aligned 112x112 crops
├── metadata/                   participant + processing metadata (private)
│   ├── participants_annotation.xlsx    ← the sheet you fill in
│   ├── participants.csv               ← generated from it
│   └── public/                        ← de-identified, safe to publish
├── models/                     pretrained weights — never commit
├── results/                    computed outputs
│   └── _demo/                  synthetic-label validation run
├── src/                        all code
│   └── legacy/                 superseded ArcFace-only scripts
├── third_party/                vendored AdaFace / EdgeFace model code
├── OUTPUTS_GUIDE.html          generated reading guide (open this)
├── run_all.sh                  runs stages 3–6 end to end
└── show_results.py             terminal summary of results/
```

---

## Running the whole thing

```bash
bash run_all.sh                      # stages 3-6 for all three models
python show_results.py               # what did we get?
python src/build_outputs_guide.py --open   # visual guide to every output
```

Then, once the annotation sheet is filled:

```bash
python src/merge_demographics.py --form metadata/participants_annotation.xlsx
python src/fairness_analysis.py --all-models --all-attributes
```

---

## Reading order if you want to understand the code

1. `src/verification.py` — 105 lines, defines every metric. Start here.
2. `src/model_zoo.py` — how the three models are made interchangeable.
3. `src/score_pairs.py` — how genuine/impostor pairs are built.
4. `src/evaluate_model.py` — how metrics become a table and a curve.
5. `src/bootstrap_ci.py` — why the interval matters more than the number.
6. `src/fairness_analysis.py` — the same metrics, computed per group, with the
   gap treated as the thing that needs an error bar.
