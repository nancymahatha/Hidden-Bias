# Results Summary — Face Verification Fairness Audit

**Project:** A Fairness and Explainability Evaluation of Pretrained Face Verification Models
Across Five Nepali Ethnic Groups
**Author:** Nancy Mahatha
**Date:** 14 October 2026

---

## 1. Status at a glance

The **model-level evaluation pipeline is complete and has been run end-to-end** for all three
pretrained models. The **demographic fairness analysis is not yet possible** because the
demographic metadata (ethnicity, gender, age, skin tone) has not been populated.

| Requirement | Status |
|---|---|
| FR1 Participant IDs | Done |
| FR2 Demographic recording | **Blocked — labels missing** |
| FR3 Image collection | Partial (9 participants; target ~50) |
| FR4 Data validation | Done |
| FR5–FR7 Detection, alignment, quality control | Done |
| FR8 ArcFace embeddings | Done |
| FR9 AdaFace embeddings | Done |
| FR10 EdgeFace embeddings | Done |
| FR11 Genuine pair generation | Done |
| FR12 Impostor pair generation | Done (all pairs; no controlled sampling) |
| FR13 Similarity calculation | Done |
| FR14 Verification metrics + ROC/DET | Done |
| FR15–FR18 Ethnicity / gender / age / skin tone analysis | **Blocked — labels missing** |
| FR19 Cross-model comparison | Partial (model-level done; per-group pending) |
| FR20 Occlusion sensitivity analysis | Done |
| Statistical uncertainty (bootstrap) | Done (effect sizes pending) |

---

## 2. Dataset

| Property | Value |
|---|---|
| Raw images collected | 36 |
| Participants | 9 (P001–P009) |
| Pose angles per participant | 4 (3-4 Left, 3-4 Right, From Top, Front) |
| Images successfully aligned | 34 of 36 |
| Images dropped | 2 (P001, P002 *From Top* — no face detected) |
| Embedding dimension | 512 (all models) |
| Verification pairs | 561 total = 48 genuine + 513 impostor |

Genuine pairs derive from same-person combinations: P001 and P002 contributed 3 images each
(3 pairs each), P003–P009 contributed 4 images each (6 pairs each) → 48 total.
Impostor pairs are all remaining cross-person combinations.

---

## 3. Pipeline

1. Inventory and anonymised participant ID assignment
2. RetinaFace face detection + 5-point alignment to 112×112
3. Quality control (brightness, blur, dimensions) — 34/34 passed
4. Embedding extraction with each pretrained model
5. Genuine / impostor pair construction
6. Cosine similarity scoring
7. Verification metrics, ROC and DET curves
8. Bootstrap confidence intervals (pair-level and subject-clustered)
9. Occlusion-based sensitivity analysis

All three models are processed through the **identical** manifest, alignment and pairing protocol.

---

## 4. Results

### 4.1 Verification metrics by model

| Model | ROC AUC | EER | TAR @ FMR=1% | TAR @ FMR=0.1% |
|---|---|---|---|---|
| ArcFace (baseline) | 0.9939 | 6.24% | 0.8958 | 0.8125 |
| AdaFace (IR-50 / MS1MV2) | 0.9392 | 6.24% | 0.8333 | 0.8125 |
| EdgeFace-S (γ = 0.5) | 0.9855 | 8.26% | 0.7917 | 0.6250 |

### 4.2 Similarity score distributions

| Model | Genuine mean | Impostor mean | Separation gap |
|---|---|---|---|
| ArcFace | 0.5997 | 0.0588 | 0.5409 |
| AdaFace | 0.5386 | 0.0553 | 0.4833 |
| EdgeFace | 0.6271 | 0.0863 | 0.5408 |

### 4.3 Bootstrap 95% confidence intervals (subject-clustered, 2000 resamples)

| Model | Metric | Point | 95% CI |
|---|---|---|---|
| ArcFace | EER | 0.0624 | [0.001, 0.114] |
| ArcFace | TAR @ FMR=1% | 0.8958 | [0.706, 1.000] |
| ArcFace | ROC AUC | 0.9939 | [0.980, 1.000] |
| AdaFace | EER | 0.0624 | [0.000, 0.188] |
| AdaFace | TAR @ FMR=1% | 0.8333 | [0.689, 1.000] |
| AdaFace | ROC AUC | 0.9392 | [0.820, 1.000] |
| EdgeFace | EER | 0.0826 | [0.009, 0.138] |
| EdgeFace | TAR @ FMR=1% | 0.7917 | [0.588, 0.979] |
| EdgeFace | ROC AUC | 0.9855 | [0.964, 0.999] |

### 4.4 Occlusion sensitivity (mean similarity change)

| Region | ArcFace | AdaFace | EdgeFace |
|---|---|---|---|
| Left eye | −0.0518 | −0.0763 | −0.0822 |
| Right eye | −0.0481 | −0.0631 | −0.0699 |
| Nose | −0.0362 | −0.0369 | −0.0455 |
| Mouth | −0.0264 | −0.0259 | −0.0286 |
| Cheeks | −0.0170 | −0.0146 | +0.0084 |

More negative = the model relies on that region more.

---

## 5. Key findings

1. **All three models perform well** on this data; ArcFace is strongest (AUC 0.994), EdgeFace
   is a close second (0.986) despite being roughly five times smaller, and AdaFace is weakest (0.939).
2. **AdaFace ties ArcFace on EER (6.24%) but has a lower AUC** — it matches at the equal-error
   operating point while its score distributions overlap more elsewhere.
3. **The differences are not statistically reliable.** Subject-clustered bootstrap intervals overlap
   almost completely across the three models. With 9 participants, no model can be declared
   reliably better than another.
4. **Occlusion sensitivity is consistent across all three models**: eyes > nose > mouth > cheeks.
   This is an interpretable cross-model agreement, reported as sensitivity only — not as evidence
   that any region causes demographic bias.

---

## 6. Limitations

- Only 34 aligned images from 9 participants; 48 genuine pairs. Results are indicative, not definitive.
- 2 images excluded (*From Top* shots for P001 and P002 failed detection).
- Impostor pairing used all 513 combinations rather than controlled sampling, creating redundancy.
- Bootstrap intervals reflect sampling noise but cannot correct for a non-representative sample.
- **Demographic analysis — the core fairness question — has not been performed**, because the
  demographic labels are not populated.

---

## 7. Output files

Metrics: `<model>_summary.csv`, `<model>_metrics.csv`, `<model>_pair_scores.csv`,
`<model>_embeddings.npz`, `<model>_bootstrap_ci.csv`

Figures: `<model>_roc_curve.png`, `<model>_det_curve.png`, `<model>_bootstrap_distributions.png`,
`occlusion_sensitivity.png`, `occlusion_region_map.png`

Sensitivity: `occlusion_sensitivity.csv`, `occlusion_sensitivity_summary.csv`
