# Project Plan — Fairness & Explainability Evaluation of Pretrained Face Verification Models Across Five Nepali Ethnic Groups

**Author:** Nancy Mahatha · **Type:** Individual academic project · **Duration:** 7 weeks
**Source of truth:** `AIF PROJECT REQUIREMENT.pdf`

**Objective:** Conduct a controlled, feasibility-oriented fairness audit of three pretrained face
verification models (ArcFace, AdaFace, EdgeFace) on a newly collected Nepali facial dataset spanning
five self-identified ethnic groups (Madhesi, Newar, Tharu, Tamang, Bahun), and report whether
measurable demographic performance differences exist and whether they are consistent across models.

---

## 1. Where the project stands today

The **single-model (ArcFace) baseline pipeline is complete and has been executed end-to-end.**

| Component | Evidence |
|---|---|
| Raw dataset collected | 36 images, 9 participants, 4 pose angles (`data/raw/extracted/`) |
| Image inventory | `metadata/image_inventory.csv` (36 rows) |
| Participant IDs assigned | P001–P009 via `src/assign_test_ids.py` |
| Face detection + alignment | RetinaFace 5-point → `data/processed/retinaface_aligned/` (34/36) |
| Quality control | `metadata/aligned_quality_report.csv` (34/34 pass) |
| Eligible manifest | `metadata/eligible_aligned_images.csv` (34) |
| ArcFace embeddings | `results/arcface_embeddings.npz` (34 × 512-d) |
| Genuine + impostor pairs | `results/arcface_pair_scores.csv` (561 pairs: 48 genuine, 513 impostor) |
| Verification metrics + curves | `results/arcface_metrics.csv`, `arcface_roc_curve.png`, `arcface_det_curve.png` |
| Baseline result | EER ≈ 6.2% @ thr ≈ 0.184 · ROC AUC 0.994 · TAR@FMR=1% ≈ 89.6% |

**2 images excluded:** P001 and P002 *From Top* (`no_face_detected`).

---

## 2. Gap analysis against the functional requirements (FR1–FR20)

| ID | Requirement | Status |
|----|-------------|--------|
| FR1 | Participant identification (anonymised ID) | ✅ Done |
| FR2 | Demographic recording (ethnicity, gender, age, skin tone) | ❌ **Blocked — columns empty** |
| FR3 | Image collection, 3–5 usable images per participant | ⚠️ Partial — 9 participants, 4 angles each |
| FR4 | Data validation (image + metadata completeness) | ✅ Done |
| FR5 | Face detection | ✅ Done |
| FR6 | Face alignment | ✅ Done |
| FR7 | Quality control | ✅ Done |
| FR8 | ArcFace embeddings | ✅ Done |
| FR9 | AdaFace embeddings | ✅ Done |
| FR10 | EdgeFace embeddings | ✅ Done |
| FR11 | Genuine pair generation | ✅ Done |
| FR12 | Impostor pair generation (controlled sampling) | ⚠️ Done but uncontrolled (all 513 pairs) |
| FR13 | Similarity calculation | ✅ Done |
| FR14 | Verification metrics (FMR/FNMR/TAR, ROC, DET) | ✅ Done — ArcFace only |
| FR15 | Ethnicity analysis | ❌ Not started |
| FR16 | Gender analysis | ❌ Not started |
| FR17 | Age analysis | ❌ Not started |
| FR18 | Skin tone analysis | ❌ Not started |
| FR19 | Cross-model comparison | ❌ Not started |
| FR20 | Occlusion-based sensitivity analysis | ✅ Done |

**Also outstanding (non-functional):** per-group fairness analysis is still blocked by missing
demographic labels (FR15–FR18); Git/GitHub version control (currently not a working repo);
reproducibility docs (`requirements.txt`, README); and the final report + presentation.
Bootstrap uncertainty (pair-level and subject-clustered) is now implemented; effect sizes are not.

---

## 2b. Multi-model results (all three models now run the same protocol)

| Model | ROC AUC | EER | TAR @ FMR=1% | TAR @ FMR=0.1% |
|-------|---------|-----|--------------|----------------|
| ArcFace (baseline) | 0.9939 | 6.24% | 0.896 | 0.813 |
| AdaFace (IR-50 / MS1MV2) | 0.9392 | 6.24% | 0.833 | 0.813 |
| EdgeFace-S (γ=0.5) | 0.9855 | 8.26% | 0.792 | 0.625 |

Subject-clustered 95% bootstrap CIs (9 participants, so these are wide by construction):

| Model | EER 95% CI | TAR@FMR=1% 95% CI | ROC AUC 95% CI |
|-------|-----------|-------------------|----------------|
| ArcFace | [0.001, 0.115] | [0.706, 1.000] | [0.980, 1.000] |
| AdaFace | [0.000, 0.188] | [0.689, 1.000] | [0.820, 1.000] |
| EdgeFace | [0.009, 0.138] | [0.588, 0.979] | [0.964, 0.999] |

Occlusion sensitivity (mean similarity change; more negative = more relied upon):

| Region | ArcFace | AdaFace | EdgeFace |
|--------|---------|---------|----------|
| left eye | −0.052 | −0.076 | −0.082 |
| right eye | −0.048 | −0.063 | −0.070 |
| nose | −0.036 | −0.037 | −0.045 |
| mouth | −0.026 | −0.026 | −0.029 |
| cheeks | −0.017 | −0.015 | +0.008 |

All three models show the same ordering — **eyes > nose > mouth > cheeks** — which is the
expected, interpretable pattern and a useful cross-model consistency check.

New code: `src/model_zoo.py`, `src/verification.py`, `src/extract_embeddings.py`,
`src/score_pairs.py`, `src/evaluate_model.py`, `src/bootstrap_ci.py`,
`src/occlusion_sensitivity.py`.

---

## 3. Blockers (resolve before any fairness work)

1. **Demographic metadata is empty.** The inventory has `ethnicity`, `gender`, `age_category`,
   `skin_tone_category` columns but all are blank, and the source zip contains **only images — no
   form responses**. Without self-reported labels, FR2 and FR15–FR18 are impossible.
   → Action: export the Google Form responses (the collection was form-based) and map each row to its
   participant ID; do **not** infer ethnicity from name or appearance (explicit requirement).
2. **Dataset scale.** Target is ~50 participants (~10 per group); only 9 are present and their ethnic
   composition is unknown. The audit is explicitly "feasibility-oriented", so a smaller N is
   acceptable **if** each group has enough genuine pairs, but balance must be documented.
3. **Skin tone procedure undefined.** A documented, consistent categorisation (e.g. Fitzpatrick scale)
   must be chosen and applied uniformly.

---

## 4. Next steps (phased)

### Phase 0 — Unblock the data (do first)
- Recover the demographic form responses and populate the four metadata columns per participant.
- Choose and document the skin tone categorisation procedure.
- Produce a **group balance report**: participants per ethnicity / gender / age band / skin tone.
- Re-run `src/validate_metadata.py` and `src/summarize_metadata.py` to confirm completeness.

### Phase 1 — Grow & validate the dataset (FR3)
- Recruit toward ~50 participants across the 5 groups, 3–5 images each, under the same protocol.
- Re-run the existing preprocessing chain unchanged (it is already modular):
  `create_inventory → assign_test_ids → preprocess_retinaface → quality_check_aligned → create_eligible_manifest`.
- Review the *From Top* detection failures; decide whether to keep or drop that angle.

### Phase 2 — Add the other two models (FR9, FR10)
- Add a **pretrained AdaFace** implementation (quality-adaptive).
- Add a **pretrained EdgeFace** implementation (lightweight).
- Reuse the identical alignment + pairing + scoring protocol so results are comparable.

### Phase 3 — Per-demographic verification metrics (FR14–FR19)
- Compute FMR, FNMR, TAR, ROC and DET **per demographic group** (ethnicity, gender, age, skin tone).
- Report genuine/impostor similarity distributions per group.
- Cross-model comparison: ArcFace vs AdaFace vs EdgeFace on the same protocol.
- Statistical layer: bootstrap confidence intervals + effect sizes; state the small-N caveat and avoid
  causal claims.

### Phase 4 — Sensitivity & explainability (FR20)
- Occlusion-based sensitivity on representative genuine pairs (eyes, nose, mouth, cheeks).
- Recompute similarity; report the change vs original. Interpret cautiously (not as proof of bias).
- Produce explainability visualisations.

### Phase 5 — Reporting & reproducibility
- Final fairness audit report: findings, uncertainty, limitations, ethics/privacy.
- Final visualisations and presentation.
- Initialize Git + GitHub (`nancymahatha`), add `README.md` and `requirements.txt`, document the pipeline.

---

## 5. Immediate actions (this week)

1. Export the demographic form responses and fill the four metadata columns → unblocks FR2.
2. Decide + document the skin tone categorisation scheme.
3. Generate the group-balance report and assess whether recruitment must expand.
4. Install and smoke-test pretrained AdaFace and EdgeFace on the existing 34 aligned images
   (proves the multi-model path before the dataset grows).
5. Initialize the Git repo and commit the current working baseline.

---

## 6. Decisions needed from the project owner

- Where are the raw demographic responses, and what are the exact category values?
- Target final N per ethnic group, and whether the *From Top* angle stays.
- Preferred skin tone scale.
- Preferred AdaFace / EdgeFace checkpoint variants (accuracy vs lightweight trade-off).
