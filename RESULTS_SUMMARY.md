# Results Summary — Face Verification Fairness Audit

**Project:** A Fairness and Explainability Evaluation of Pretrained Face Verification Models
Across Five Nepali Ethnic Groups
**Author:** Nancy Mahatha
**Last run:** 26 October 2026

Every number in this file is generated from a CSV in `results/`. The full narrative report is
`FAIRNESS_REPORT.md`; this file is the one-page version.

---

## 1. Status against the requirement

| Requirement | Status | Where |
|---|---|---|
| FR1 Participant IDs | Done | `metadata/private/id_map.csv` |
| FR2 Demographic recording | **Partial** — ethnicity / sex / age collected, **skin tone absent** | `metadata/participants.csv` |
| FR3 Image collection | **Partial** — 42 participants, target ~50 | `data/raw/` |
| FR4 Data validation | Done | `src/validate_metadata.py` |
| FR5–FR7 Detection, alignment, quality control | Done (SCRFD-10GF) | `src/preprocess_faces.py` |
| FR8 ArcFace embeddings | Done | `results/arcface_embeddings.npz` |
| FR9 AdaFace embeddings | Done | `results/adaface_embeddings.npz` |
| FR10 EdgeFace embeddings | Done | `results/edgeface_embeddings.npz` |
| FR11 Genuine pairs | Done (178) | `results/<model>_pair_scores.csv` |
| FR12 Impostor pairs | Done (9,692, exhaustive within the cohort) | `results/<model>_pair_scores.csv` |
| FR13 Similarity calculation | Done (cosine) | `src/score_pairs.py` |
| FR14 Verification metrics + ROC/DET | Done | `results/<model>_metrics.csv` |
| FR15 Ethnicity analysis | Done | `results/fairness_<model>_ethnicity_*.csv` |
| FR16 Gender analysis | Done | `results/fairness_<model>_gender_*.csv` |
| FR17 Age analysis | Done (3 bands) | `results/fairness_<model>_age_category_*.csv` |
| FR18 Skin tone analysis | **Blocked — dimension not recorded** | `results/fairness_<model>_skin_tone_category_BLOCKED.csv` |
| FR19 Cross-model comparison | Done | `results/cross_model_summary.csv` |
| FR20 Occlusion sensitivity | Done | `results/occlusion_sensitivity_summary.csv` |
| Bootstrap CIs + effect sizes | Done (subject-clustered) | `results/<model>_bootstrap_ci.csv` |

Two gaps remain, both data gaps rather than code gaps: **skin tone** (FR18) and **8 more
participants** (FR3), with **Tamang_Rai at n = 2** being the weakest cell.

---

## 2. Dataset

| Property | Value |
|---|---|
| Participants | 42 |
| Images collected | 161 |
| Images usable after detection + QC | 141 |
| Embedding dimension | 512 (all models) |
| Genuine pairs | 178 |
| Impostor pairs | 9,692 |
| Required angles | Front, 3-4 Left, 3-4 Right |
| Optional angle | From Top (only source of hard genuine pairs) |

| Ethnicity | n | | Sex | n | | Age band | n |
|---|---|---|---|---|---|---|---|
| Brahmin | 11 | | Male | 21 | | adult | 18 |
| Chettri | 10 | | Female | 21 | | young | 16 |
| Madheshi | 10 | | | | | old | 8 |
| Newar | 9 | | | | | | |
| Tamang_Rai | 2 | | | | | | |

Tamang_Rai is excluded from the per-group fairness tables because n = 2 cannot support a
bootstrap interval. It is reported in the dataset table only.

---

## 3. Overall verification performance

| Model | EER [95% CI] | TAR @ FMR 1% [95% CI] | ROC AUC | Genuine mean | Impostor mean |
|---|---|---|---|---|---|
| ArcFace (baseline) | 1.2% [0.0%, 2.0%] | 98.3% [94.8%, 100.0%] | 0.9995 | 0.657 | 0.028 |
| AdaFace (IR-50 / MS1MV2) | 2.8% [0.0%, 4.9%] | 97.2% [92.6%, 100.0%] | 0.9977 | 0.625 | 0.029 |
| EdgeFace-S (γ = 0.5) | 1.8% [0.1%, 3.5%] | 96.6% [91.7%, 100.0%] | 0.9988 | 0.710 | 0.053 |

Intervals are 95% subject-clustered bootstrap intervals (people resampled, not pairs).
All three models are processed through the identical manifest, alignment and pairing protocol.

---

## 4. Fairness findings

A difference is called a finding only when its 95% interval excludes the null value.
The null is **0** for `gap_*` metrics and **1.0** for `ratio_*` metrics.

### 4.1 Detected — ethnicity

| Model | FMR gap [95% CI] | Best | Worst |
|---|---|---|---|
| ArcFace | 0.064 [0.011, 0.201] | Chettri | **Madheshi** |
| AdaFace | 0.062 [0.012, 0.151] | Newar | **Madheshi** |
| EdgeFace | 0.032 [0.009, 0.118] | Chettri | **Madheshi** |

**Consistent across all three architectures: Madheshi has the highest false match rate.**
This is the strongest result in the study, because it does not depend on which embedder is used.

### 4.2 Detected — sex

| Model | FMR gap [95% CI] | Best | Worst |
|---|---|---|---|
| ArcFace | 0.031 [0.003, 0.076] | Male | **Female** |
| AdaFace | 0.026 [0.003, 0.057] | Male | **Female** |
| EdgeFace | 0.024 [0.003, 0.055] | Male | **Female** |

**Consistent across all three architectures: Female has the higher false match rate.**
EdgeFace is the only model whose EER gap by sex also clears zero (0.043 [0.0003, 0.090]).

### 4.3 Detected — age band, but no agreement on who is worst

All three models show an FMR gap by age band, but the worst group differs per model
(ArcFace → adult, AdaFace → young, EdgeFace → old). A disparity that changes direction
with the embedder is a property of the embedder, not of the population, so this is
reported as detected-but-not-replicated.

### 4.4 Not detected — true accept rate

**No TAR gap reaches significance in any model or attribute.** Permutation tests on the
deployment TAR gap give p between 0.27 and 1.00 across all nine model × attribute
combinations. In other words, the models separate genuine from impostor pairs about
equally well for every group; what differs is *where the errors land* (FMR), not the
overall ability to tell people apart.

This is why FMR carries the findings and TAR does not: at 178 genuine pairs TAR
saturates at 1.000 for most groups, so it has almost no room to vary.

### 4.5 Mitigation

Per-group threshold calibration (equalising FMR across groups) does **not** close the TAR
gap. The `share_of_gap_from_threshold` column shows how much of the deployment TAR gap
disappears once FMR is equalised — for ArcFace ethnicity it is 0.000, i.e. none of it.
The disparity is in score separation, not in threshold placement, so re-tuning the
operating point cannot fix it.

---

## 5. Cross-model agreement

Ranked by EER (TAR ties every group). Kendall's tau-b with sign agreement.

| Attribute | Model pair | tau | p | Sign agreement |
|---|---|---|---|---|
| Ethnicity | AdaFace vs EdgeFace | 1.000 | 0.042 | 1.000 |
| Ethnicity | AdaFace vs ArcFace | 0.667 | 0.174 | 1.000 |
| Ethnicity | ArcFace vs EdgeFace | 0.667 | 0.174 | 1.000 |
| Gender | all pairs | — (2 groups) | — | 1.000 |
| Age band | AdaFace vs ArcFace | 1.000 | 0.117 | 1.000 |
| Age band | AdaFace vs EdgeFace | 0.333 | 0.602 | 0.667 |
| Age band | ArcFace vs EdgeFace | 0.333 | 0.602 | 0.667 |

Sign agreement is **1.000 for ethnicity and for sex** — every model orders every pair of
groups the same way. Age band is the only attribute where the models disagree on direction.

---

## 6. Explainability — occlusion sensitivity

Each region occluded in turn; mean change in genuine-pair similarity. More negative = the
model relies on that region more.

| Region | ArcFace | AdaFace | EdgeFace |
|---|---|---|---|
| Left eye | −0.057 | −0.067 | −0.084 |
| Right eye | −0.050 | −0.063 | −0.077 |
| Nose | −0.039 | −0.046 | −0.053 |
| Mouth | −0.030 | −0.023 | −0.035 |
| Cheeks | −0.020 | −0.017 | −0.023 |

**Ordering is identical in all three models: eyes > nose > mouth > cheeks.** This is a
cross-model agreement in *where* the decision comes from. It is reported as sensitivity
only — it is not evidence that any region causes the demographic disparities above.

---

## 7. Limitations

1. **Tamang_Rai n = 2.** Excluded from per-group analysis. Any claim about that group is unsupported.
2. **Skin tone not recorded**, so FR18 has no data. The requirement asks for it.
3. **42 participants, not ~50.** Intervals are wide; group sizes are unequal (11 vs 9).
4. **One session per participant.** No cross-session, cross-camera or cross-lighting claim is supported.
5. **Pair counts are not independent.** A participant with five images contributes ten genuine pairs; the bootstrap resamples subjects for this reason, but raw pair counts overstate the effective sample size.
6. **Ethnicity is self-reported, never inferred.** Group sizes reflect who was recruited, not the population.
7. **Age is a three-band self-report**, not a numeric age, so no age-gradient analysis is possible.

---

## 8. Output files

Metrics: `<model>_summary.csv`, `<model>_metrics.csv`, `<model>_pair_scores.csv`,
`<model>_embeddings.npz`, `<model>_bootstrap_ci.csv`, `<model>_cohort_stats.csv`

Fairness: `fairness_<model>_<attribute>_groups.csv` (per-group metrics),
`_disparity.csv` (gaps + CIs), `_effects.csv` (Cliff's delta / Cohen's d),
`_permutation.csv` (permutation p)

Cross-model: `cross_model_summary.csv`, `cross_model_<attribute>_ranks.csv`,
`cross_model_<attribute>_pairs.csv`, `cross_model_<attribute>.png`

Explainability: `occlusion_sensitivity.csv`, `occlusion_sensitivity_summary.csv`,
`occlusion_sensitivity.png`, `occlusion_region_map.png`

Written report: `FAIRNESS_REPORT.md` · orientation: `OUTPUTS_GUIDE.html`

Private (gitignored, contains the identity mapping): `metadata/private/id_map.csv`,
`photo_angles.csv`, `annotation.csv`, `person_roster.csv`
