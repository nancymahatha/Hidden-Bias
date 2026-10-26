# Project Plan — Fairness & Explainability Evaluation of Pretrained Face Verification Models Across Five Nepali Ethnic Groups

**Author:** Nancy Mahatha · **Type:** Individual academic project · **Duration:** 7 weeks
**Source of truth:** `AIF PROJECT REQUIREMENT.pdf`
**Last updated:** 26 October 2026

**Objective:** Conduct a controlled, feasibility-oriented fairness audit of three pretrained face
verification models (ArcFace, AdaFace, EdgeFace) on a newly collected Nepali facial dataset spanning
five self-identified ethnic groups, and report whether measurable demographic performance
differences exist and whether they are consistent across models.

---

## 1. Where the project stands today

**The full pipeline — collection through fairness report — is complete and has been executed
end-to-end on the real, annotated dataset.** All three models run the identical protocol.

| Component | Evidence |
|---|---|
| Raw dataset collected | 161 images, 42 participants, 3 required + 1 optional angle (`data/raw/extracted/`) |
| Anonymisation | Every filename in `data/raw/` is `P###_<angle>.jpg`; no name survives. Originals in `data/_source/`, audit map in `metadata/private/id_map.csv` |
| Annotation → metadata | 42 rows in `metadata/participants.csv`, 0 fatal issues |
| Face detection + alignment | SCRFD-10GF → 112×112 crops (`data/processed/`) — 141/161 usable |
| Quality control | `metadata/aligned_quality_report.csv` |
| Eligible manifest | `metadata/eligible_aligned_images.csv` (141) |
| Embeddings | `results/<model>_embeddings.npz` — 3 models × 512-d |
| Pairs | 178 genuine + 9,692 impostor, identical across models |
| Verification metrics | EER 1.2% / 2.8% / 1.8% · AUC 0.9995 / 0.9977 / 0.9988 |
| Fairness analysis | 9 runs (ethnicity / sex / age × 3 models); skin tone correctly BLOCKED |
| Cross-model comparison | `results/cross_model_summary.csv` |
| Written report | `FAIRNESS_REPORT.md` (generated, never hand-edited) |

The headline result: **Madheshi has the highest false match rate in all three models, and Female
has the highest in all three models.** No TAR gap reaches significance anywhere.

---

## 2. Gap analysis against the functional requirements (FR1–FR20)

| ID | Requirement | Status |
|----|-------------|--------|
| FR1 | Participant identification (anonymised ID) | ✅ Done |
| FR2 | Demographic recording (ethnicity, gender, age, skin tone) | ⚠️ Partial — 3 of 4 collected; **skin tone absent** |
| FR3 | Image collection, 3–5 usable images per participant | ⚠️ Partial — 42 participants (target ~50), 141 usable images |
| FR4 | Data validation (image + metadata completeness) | ✅ Done |
| FR5 | Face detection | ✅ Done (SCRFD-10GF) |
| FR6 | Face alignment | ✅ Done (`face_align.norm_crop`) |
| FR7 | Quality control | ✅ Done |
| FR8 | ArcFace embeddings | ✅ Done |
| FR9 | AdaFace embeddings | ✅ Done |
| FR10 | EdgeFace embeddings | ✅ Done |
| FR11 | Genuine pair generation | ✅ Done (178) |
| FR12 | Impostor pair generation | ✅ Done (9,692, exhaustive within cohort — documented as exhaustive, not sampled) |
| FR13 | Similarity calculation | ✅ Done (cosine) |
| FR14 | Verification metrics (FMR/FNMR/TAR, ROC, DET) | ✅ Done — all three models |
| FR15 | Ethnicity analysis | ✅ Done |
| FR16 | Gender analysis | ✅ Done |
| FR17 | Age analysis | ✅ Done (3 bands) |
| FR18 | Skin tone analysis | ❌ **Blocked — dimension not recorded** |
| FR19 | Cross-model comparison | ✅ Done |
| FR20 | Occlusion-based sensitivity analysis | ✅ Done |

**Also outstanding (non-functional):** skin-tone dimension (FR18); 8 more participants (FR3);
`git push` to GitHub (repo is committed locally but never pushed).

---

## 2b. Results (all three models, same protocol)

| Model | ROC AUC | EER [95% CI] | TAR @ FMR=1% | TAR @ FMR=0.1% |
|-------|---------|--------------|--------------|----------------|
| ArcFace (baseline) | 0.9995 | 1.2% [0.0%, 2.0%] | 0.983 | 0.978 |
| AdaFace (IR-50 / MS1MV2) | 0.9977 | 2.8% [0.0%, 4.9%] | 0.972 | 0.949 |
| EdgeFace-S (γ=0.5) | 0.9988 | 1.8% [0.1%, 3.5%] | 0.966 | 0.944 |

Fairness — detected differences only (95% interval excludes the null):

| Attribute | Metric | Models flagged | Worst group | Consistent? |
|---|---|---|---|---|
| Ethnicity | FMR gap | 3 of 3 | Madheshi | ✅ yes |
| Sex | FMR gap | 3 of 3 | Female | ✅ yes |
| Age band | FMR gap | 3 of 3 | adult / old / young | ❌ no |
| Sex | EER gap | 1 of 3 (EdgeFace) | Female | — |
| Any | TAR gap | 0 of 9 | — | permutation p 0.27–1.00 |

Occlusion sensitivity (mean similarity change; more negative = more relied upon):

| Region | ArcFace | AdaFace | EdgeFace |
|--------|---------|---------|----------|
| left eye | −0.057 | −0.067 | −0.084 |
| right eye | −0.050 | −0.063 | −0.077 |
| nose | −0.039 | −0.046 | −0.053 |
| mouth | −0.030 | −0.023 | −0.035 |
| cheeks | −0.020 | −0.017 | −0.023 |

All three models show the same ordering — **eyes > nose > mouth > cheeks** — a cross-model
consistency check on *where* the decision comes from. It is sensitivity, not evidence of bias.

---

## 3. Remaining blockers

1. **Skin tone is not recorded.** FR18 has no data. Unblocking it means one more dropdown in
   `ANNOTATE.html` plus re-annotation; the analysis code already exists and will run once the
   column is populated (`fairness_<model>_skin_tone_category_BLOCKED.csv` is the placeholder).
2. **Tamang_Rai n = 2.** Excluded from per-group fairness tables because two people cannot support
   a bootstrap interval. Recruiting 6–8 more would bring it in line with the other four groups.
3. **Dataset scale.** 42 of ~50 participants. Balance is currently Brahmin 11 / Chettri 10 /
   Madheshi 10 / Newar 9 / Tamang_Rai 2 — the imbalance is documented, not hidden.
4. **Not pushed to GitHub.** Committed locally only.

---

## 4. Phases — status

### Phase 0 — Unblock the data ✅ Complete
- Demographic labels recovered through the custom annotation tool, not the original form.
- Group balance report produced; imbalance documented.
- `validate_metadata.py` and `summarize_metadata.py` clean (0 fatal issues).
- ⚠️ Skin-tone categorisation still undecided — see blocker 1.

### Phase 1 — Grow & validate the dataset ⚠️ Substantially complete
- 42 participants collected under the same protocol (target ~50).
- Preprocessing chain runs unchanged:
  `build_roster → materialise_dataset → inventory → preprocess_faces → quality_check → eligible_manifest`.
- *From Top* kept as an **optional** fourth angle: it is the only source of hard genuine pairs, and
  without it every model scores AUC 1.000 and there is no error left to audit. Its absence is not a
  data-quality defect — `missing_angles()` checks required angles only.

### Phase 2 — Add the other two models ✅ Complete
- AdaFace (IR-50 / MS1MV2) and EdgeFace-S (γ=0.5) added behind one interface in `src/model_zoo.py`.
- Identical alignment, pairing and scoring protocol, so results are comparable.

### Phase 3 — Per-demographic verification metrics ✅ Complete
- FMR, FNMR, TAR, EER, ROC, DET per group for ethnicity / sex / age.
- Subject-clustered bootstrap CIs; Cliff's delta and Cohen's d with disagreement flags; Holm–Bonferroni.
- Two threshold policies reported separately: global (deployment) vs per-group calibrated (equalised FMR).
- Cross-model comparison via Kendall's tau-b on EER ranking + sign agreement.

### Phase 4 — Sensitivity & explainability ✅ Complete
- Occlusion sensitivity across eyes / nose / mouth / cheeks on all 178 genuine pairs, all three models.

### Phase 5 — Reporting & reproducibility ⚠️ Nearly complete
- ✅ `FAIRNESS_REPORT.md` generated from the CSVs.
- ✅ `README.md`, `RESULTS_SUMMARY.md`, `CODE_GUIDE.md`, `OUTPUTS_GUIDE.html`.
- ✅ `run_all.sh` reproduces everything in order.
- ✅ Git repo initialised and committed.
- ❌ Not pushed to GitHub.

---

## 5. Immediate actions (in priority order)

1. **Decide the skin-tone scheme and add the dropdown** — the only thing standing between the
   project and full FR coverage. One re-annotation pass.
2. **Recruit 6–8 Tamang_Rai participants** — removes the weakest cell.
3. **Push to GitHub** — the repo is committed but unpublished.
4. **Optional: recruit toward 50** to tighten intervals.

---

## 6. Decisions needed from the project owner

- Skin tone: Monk (1–10) or Fitzpatrick (I–VI)? The code supports both and prefers Monk when both
  are filled, warning when they disagree. Monk is coarser and easier to apply consistently in the
  field; Fitzpatrick is more standard in the literature.
- Whether to re-annotate for skin tone at all, given the 7-week timeline.
- Whether 42 participants is the final N (acceptable if documented) or recruitment continues.
