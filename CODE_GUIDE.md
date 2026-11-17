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
| `src/protocol.py` | The collection protocol: which angles are required, which is optional, how many images per participant. **Single source of truth** — never hardcode an angle list anywhere else. `missing_angles()` checks required angles only, which is why an absent *From Top* is not a defect. | `build_roster.py`, `check_collection.py`, `materialise_dataset.py`, `quality_check.py` |
| `src/model_zoo.py` | Uniform wrapper over ArcFace / AdaFace / EdgeFace. Handles each model's input convention (BGR vs RGB, scaling) and L2-normalises the output, so cosine similarity is a dot product everywhere. | `extract_embeddings.py`, `score_pairs.py`, `occlusion_sensitivity.py` |
| `src/verification.py` | The metric definitions: `eer()`, `tar_at_fmr()`, `roc_auc()`, `summarise()`. One implementation, so every model is scored identically. | `evaluate_model.py`, `bootstrap_ci.py`, `fairness_analysis.py` |
| `src/demographics.py` | The demographic schema: allowed category values, validation rules, age-banding, skin-tone grouping, and the self-report guard. Single source of truth for what a valid label is. | `import_annotation.py`, `fairness_analysis.py`, `fairness_report.py` |

---

## Stage 1 — Data preparation

| Script | Input | Output | Command |
|---|---|---|---|
| `assign_ids_from_names.py` | files named `Name_front.jpg` | files renamed `P###_front.jpg`, `metadata/private/id_map.csv` | `python src/assign_ids_from_names.py --apply` — **older, simpler route; `build_roster.py` + `materialise_dataset.py` below is what the current dataset used** |
| `build_roster.py` | `data/raw/extracted/<Angle>/` | one ordered roster across all pools, `metadata/private/person_roster.csv` | `python src/build_roster.py` |
| `create_inventory.py` | `data/raw/extracted/` | `metadata/image_inventory.csv` | `python src/create_inventory.py` |
| `assign_test_ids.py` | inventory | participant IDs `P001…` | `python src/assign_test_ids.py` |
| `check_collection.py` | inventory | readiness verdict, `metadata/collection_readiness.csv` | `python src/check_collection.py` |
| `apply_angle_scope.py` | inventory | drops out-of-scope angles (reversible) | `python src/apply_angle_scope.py` |
| `validate_images.py` | raw images | validation report | `python src/validate_images.py` |
| `validate_metadata.py` | inventory | completeness check | `python src/validate_metadata.py` |
| `summarize_metadata.py` | inventory | counts per angle/participant | `python src/summarize_metadata.py` |

`build_roster.py` is where participant IDs are minted — `record["id"] = f"P{order:03d}"` is the
single place that happens. IDs are **positional**, so deleting a participant renumbers everyone
after them; this is why every downstream join is on **filenames**, never on IDs.

## Stage 1b — Anonymisation

| Script | Input | Output | Command |
|---|---|---|---|
| `materialise_dataset.py` | annotated roster | `data/raw/extracted/<Angle>/P017_left.jpg`, `metadata/private/id_map.csv`; originals moved to `data/_source/` | `python src/materialise_dataset.py` |

After this stage **no filename in `data/raw/` contains a real name**. The pretrained models only
ever see `P###_<angle>.jpg`. The name→ID mapping survives only in `metadata/private/`, which is
gitignored. The script copies, verifies the file count, then moves the originals — it will not
leave you with a half-renamed dataset.

## Stage 2 — Detection, alignment, quality

| Script | Input | Output | Command |
|---|---|---|---|
| `preprocess_faces.py` | raw images | `data/processed/retinaface_aligned/`, `metadata/face_preprocessing_report.csv` | `python src/preprocess_faces.py` |
| `quality_check_aligned.py` | aligned crops | `metadata/aligned_quality_report.csv` | `python src/quality_check_aligned.py` |
| `create_eligible_manifest.py` | the two reports above | `metadata/eligible_aligned_images.csv` | `python src/create_eligible_manifest.py` |

The detector is **SCRFD-10GF** (`det_10g.onnx`) on onnxruntime, aligned with `face_align.norm_crop`
to 112×112. `MIN_CONFIDENCE` is **0.70** and that value is detector-specific: SCRFD scores clean
faces at a median of 0.846, so the 0.90 inherited from RetinaFace rejected good images.
The output folder keeps its old `retinaface_aligned` name for continuity.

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

## Stage 7 — Annotation and demographics (FR2)

The annotator works in a browser, not a spreadsheet. `build_annotation_html.py` produces a
single self-contained HTML file with every photo embedded as a base64 thumbnail, so it opens
anywhere with no path dependencies.

| Script | Input | Output | Command |
|---|---|---|---|
| `build_annotation_html.py` | roster + images | `ANNOTATE.html` (self-contained, ~2.2 MB) | `python src/build_annotation_html.py` |
| `import_annotation.py` | exported `annotation.csv` | `metadata/participants.csv`, `metadata/private/photo_angles.csv` | `python src/import_annotation.py --csv annotation.csv` |

`ANNOTATE.html` gives three dropdowns (ethnicity, sex, age band), one angle dropdown per photo
pre-filled from the filename with an "Exclude" option, autosave to `localStorage`, and
auto-numbered unique labels — `newar young girl 1`, `newar young girl 2` — so two people in the
same category never collapse into one row. `--from-csv` re-loads an earlier export.

`import_annotation.py` matches each annotation row back to its images by **filename set**, not by
ID, so it survives a renumbering. It also writes the annotator's corrected angle per photo into
`metadata/private/photo_angles.csv`.

> `make_annotation_sheet.py` / `merge_demographics.py` are the older xlsx route. They still work,
> but the HTML tool is what the actual dataset was annotated with.

## Stage 8 — Fairness analysis (FR15–FR18)

| Script | Input | Output | Command |
|---|---|---|---|
| `fairness_analysis.py` | pair scores + `participants.csv` | `fairness_<model>_<attr>_groups/disparity/effects/permutation.csv` + 3 PNGs | `python src/fairness_analysis.py --all-models --all-attributes --n-perm 10000` |
| `quality_stratified.py` | pair scores + quality report | `quality_stratified_<model>.csv`, `quality_stratified_summary.csv`, PNG | `python src/quality_stratified.py --models arcface adaface edgeface` |
| `cluster_robust.py` | pair scores + `participants.csv` | `cluster_robust_<model>_<attr>.csv` | `python src/cluster_robust.py --models arcface adaface edgeface` |

Two threshold policies are computed and reported separately: **global** (one threshold for
everyone — the deployment view) and **per-group calibrated** (equalised FMR — isolates whether a
gap is threshold placement or genuine score separation).

Three conventions hold across all three scripts and should not be relaxed:

- **Every rate carries its counts.** `fmr_at_global_thr` is always accompanied by
  `n_false_matches` / `n_impostor_within`, and `fmr_ci_low/high` is the exact Clopper-Pearson
  interval, not a normal approximation. At this sample size the approximation collapses to a
  zero-width interval wherever a group records no errors, which asserts certainty exactly where
  the comparison is being made.
- **Nothing below a 1% false match rate is reported.** TAR at FMR = 0.1% was removed from
  `verification.summarise`, `bootstrap_ci` and the per-group tables: the impostor pair count is an
  order of magnitude short of what that operating point needs.
- **Permutations default to 10,000**, with a fixed seed (`--seed 42`). At 1,000 the p-value
  resolution near 0.05 is too coarse to support a claim either way.

`quality_stratified.py` answers the confound question directly — impostor pairs are scored by the
quality of their worse image, cut into tertiles, and each group's FMR is recomputed inside each
tertile. Its `top_participant_share` column reports how much of a cell's false matches come from
one participant, so a look-alike pair is visible rather than being read as a group rate.

`cluster_robust.py` fits a **linear probability model** with two-way cluster-robust standard
errors (Cameron-Gelbach-Miller, clustered on both participants). It is not logistic regression
because two groups record zero false matches, where the logistic coefficient diverges — dropping
them would destroy the comparison being made. Coefficients are risk differences in percentage
points.

## Stage 9 — Cross-model comparison and report (FR19)

| Script | Input | Output | Command |
|---|---|---|---|
| `cross_model_fairness.py` | the fairness tables | `cross_model_<attr>_ranks/pairs.csv`, `cross_model_summary.csv`, heatmaps | `python src/cross_model_fairness.py` |
| `fairness_report.py` | every table in `results/` | `FAIRNESS_REPORT.md` | `python src/fairness_report.py` |

`cross_model_fairness.py` ranks groups by **EER**, not TAR (`RANK_METRIC = "eer"`): with 178
genuine pairs TAR saturates at 1.000 for most groups, which ties every group and makes the ranking
uninformative. `fairness_report.py` imports that same constant, so the table and the prose can
never disagree about which metric was ranked.

`fairness_report.py` is generated, never hand-edited. Its editorial rule: a difference is only
called a finding when the 95% interval excludes the null — and the null is **0** for `gap_*`
metrics but **1.0** for `ratio_*` metrics. `verdict()` branches on that, so a ratio CI containing
1.0 reads "inconclusive", not "no disparity".

Two threshold policies are computed and reported separately: **global** (one threshold for
everyone — the deployment view) and **per-group calibrated** (equalised FMR — isolates whether a
gap is threshold placement or genuine score separation).

## Stage 9 — Cross-model comparison and report (FR19)

| Script | Input | Output | Command |
|---|---|---|---|
| `cross_model_fairness.py` | the fairness tables | `cross_model_<attr>_ranks/pairs.csv`, `cross_model_summary.csv`, heatmaps | `python src/cross_model_fairness.py` |
| `fairness_report.py` | every table in `results/` | `FAIRNESS_REPORT.md` | `python src/fairness_report.py` |

`cross_model_fairness.py` ranks groups by **EER**, not TAR (`RANK_METRIC = "eer"`): with 178
genuine pairs TAR saturates at 1.000 for most groups, which ties every group and makes the ranking
uninformative. `fairness_report.py` imports that same constant, so the table and the prose can
never disagree about which metric was ranked.

`fairness_report.py` is generated, never hand-edited. Its editorial rule: a difference is only
called a finding when the 95% interval excludes the null — and the null is **0** for `gap_*`
metrics but **1.0** for `ratio_*` metrics. `verdict()` branches on that, so a ratio CI containing
1.0 reads "inconclusive", not "no disparity".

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
| `legacy/detect_faces.py` | `preprocess_faces.py` |
| `legacy/preprocess_yunet.py` | `preprocess_faces.py` (YuNet path abandoned — it missed too many faces) |
| `legacy/preprocess_retinaface.py` | `preprocess_faces.py` (same 5-point template; detector moved from the TensorFlow `retinaface` package to SCRFD on onnxruntime) |
| `legacy/extract_arcface_embeddings.py` | `extract_embeddings.py --model arcface` |
| `legacy/score_arcface_pairs.py` | `score_pairs.py --model arcface` |
| `legacy/evaluate_arcface.py` | `evaluate_model.py --model arcface` |
| `legacy/validate_aligned.py` | `quality_check_aligned.py` |
| `legacy/test_torch_input.py` | one-off debugging scratch |
| `make_annotation_sheet.py` | `build_annotation_html.py` + `import_annotation.py` (xlsx sheet → in-browser annotator) |

---

## Folder map

```
fusemachine/
├── data/                       images — NEVER commit (gitignored)
│   ├── raw/extracted/<Angle>/  anonymised P###_<angle>.jpg
│   ├── _source/                original named uploads, preserved
│   └── processed/              aligned 112x112 crops
├── metadata/                   participant + processing metadata
│   ├── participants.csv        ← generated by import_annotation.py
│   ├── private/                ← GITIGNORED: id_map, photo_angles, annotation, person_roster
│   └── public/                 ← de-identified, safe to publish
├── models/                     pretrained weights — never commit
├── results/                    computed outputs (flat, no subfolders)
├── src/                        all code
│   └── legacy/                 superseded ArcFace-only scripts
├── third_party/                vendored AdaFace / EdgeFace model code
├── ANNOTATE.html               the annotation tool (self-contained)
├── FAIRNESS_REPORT.md          generated report — the primary written output
├── OUTPUTS_GUIDE.html          generated reading guide (open this)
├── run_all.sh                  runs the full pipeline end to end
└── show_results.py             terminal summary of results/
```

`metadata/private/` is the only place a participant's real identity is recoverable. It is
gitignored, and `sanitise_metadata.py` writes the publishable subset to `metadata/public/`.

---

## Running the whole thing

```bash
bash run_all.sh                            # full pipeline, all three models
python show_results.py                     # what did we get?
python src/build_outputs_guide.py --open   # visual guide to every output
```

`run_all.sh` runs preprocessing, embeddings, pairing, metrics, bootstrap, occlusion, and — if
`metadata/participants.csv` exists — the nine fairness runs, cross-model comparison and the report.
If the metadata is missing it skips those stages and tells you to run `import_annotation.py`
first, rather than silently producing a report with no fairness section.

Individual stages, if you need to re-run one after a fix:

```bash
python src/fairness_analysis.py --all-models --all-attributes
python src/cross_model_fairness.py
python src/fairness_report.py
```

---

## Reading order if you want to understand the code

1. `src/verification.py` — 105 lines, defines every metric. Start here.
2. `src/model_zoo.py` — how the three models are made interchangeable.
3. `src/protocol.py` — the collection contract, and why *From Top* is optional.
4. `src/score_pairs.py` — how genuine/impostor pairs are built.
5. `src/evaluate_model.py` — how metrics become a table and a curve.
6. `src/bootstrap_ci.py` — why the interval matters more than the number.
7. `src/fairness_analysis.py` — the same metrics, computed per group, with the
   gap treated as the thing that needs an error bar.
8. `src/cross_model_fairness.py` — whether the gaps survive a change of embedder.
9. `src/fairness_report.py` — how the numbers become sentences without drifting from them.
