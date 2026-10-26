# Fairness and Explainability Evaluation of Pretrained Face Verification Models

_Generated 2026-10-26 18:24 from the tables in `results/`. Every figure below is reproducible by re-running `bash run_all.sh`._

## 1. What was measured

Three pretrained face verification models - ArcFace, AdaFace and EdgeFace - were applied unchanged to a self-collected dataset of Nepali participants. For each model, every pair of images belonging to the same person was scored as a genuine pair and every pair belonging to different people as an impostor pair, using cosine similarity on 512-dimensional L2-normalised embeddings.

Fairness is reported in two ways, because they answer different questions:

- **Deployment view** - one global threshold, the same for everyone. This is what happens if the model is shipped as-is.
- **Equalised-FMR view** - each group is given its own threshold so that every group has a 1% false match rate. Differences that survive this are differences in how well the model *separates* people, not in where the cut was placed.

Uncertainty is a subject-clustered bootstrap (resampling people, not pairs), and every group difference is reported with a 95% interval. A difference is only called a finding when that interval excludes zero.

## 2. Dataset

- **Participants**: 42
- **Images collected**: 161
- **Images usable after detection + quality control**: 141

| Ethnicity | Participants |
|---|---|
| Brahmin | 11 |
| Chettri | 10 |
| Madheshi | 10 |
| Newar | 9 |
| Tamang_Rai | 2 |

| Sex | Participants |
|---|---|
| Male | 21 |
| Female | 21 |

| Age band | Participants |
|---|---|
| adult | 18 |
| young | 16 |
| old | 8 |

## 3. Overall verification performance

| Model | Genuine pairs | Impostor pairs | EER [95% CI] | TAR @ FMR 1% [95% CI] | ROC AUC | Genuine mean | Impostor mean |
|---|---|---|---|---|---|---|---|
| ArcFace | 178 | 9692 | 1.2% [0.0%, 2.0%] | 98.3% [94.8%, 100.0%] | 0.9995 | 0.657 | 0.028 |
| AdaFace | 178 | 9692 | 2.8% [0.0%, 4.9%] | 97.2% [92.6%, 100.0%] | 0.9977 | 0.625 | 0.029 |
| EdgeFace | 178 | 9692 | 1.8% [0.1%, 3.5%] | 96.6% [91.7%, 100.0%] | 0.9988 | 0.710 | 0.053 |

EER is the equal error rate; TAR @ FMR 1% is the true accept rate when the false match rate is held at 1%. Intervals are 95% subject-clustered bootstrap intervals.

## 4. Fairness by attribute

### Ethnicity

**ArcFace** - per-group metrics

| Group | n | Genuine | Impostor (within) | TAR @ global | TAR @ FMR 1% | FMR | EER | AUC | Status |
|---|---|---|---|---|---|---|---|---|---|
| Brahmin | 11 | 45 | 621 | 1.000 | 1.000 | 0.035 | 0.003 | 1.000 |  |
| Chettri | 9 | 36 | 370 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 |  |
| Madheshi | 10 | 49 | 581 | 1.000 | 1.000 | 0.064 | 0.000 | 1.000 |  |
| Newar | 9 | 39 | 426 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 |  |


**ArcFace** - disparity with confidence intervals

| Metric | Value | 95% CI | Best | Worst | Reading |
|---|---|---|---|---|---|
| gap_tar_at_global_thr | 0.000 | [0.000, 0.000] | - | - | no spread - every group scored the same |
| ratio_tar_at_global_thr | 1.000 | [1.000, 1.000] | - | - | inconclusive - CI includes 1.0 |
| gap_tar_at_fmr_1pct | 0.000 | [0.000, 0.133] | - | - | no spread - every group scored the same |
| gap_fmr_at_global_thr | 0.064 | [0.011, 0.201] | Chettri | Madheshi | **detected** - CI excludes 0 |
| ratio_fmr_at_global_thr | 0.000 | [0.000, 0.000] | Chettri | Madheshi | **detected** - CI excludes 1.0 (below the 0.80 adverse-impact floor) |
| gap_eer | 0.003 | [0.000, 0.034] | Chettri | Brahmin | inconclusive - CI includes 0 |
| gap_tar_calibrated | 0.000 | - | - | - | no interval |


**ArcFace** - largest pairwise effect sizes

| Pair | Cliff's delta | Magnitude | p (Holm) | Caution |
|---|---|---|---|---|
| Chettri vs Newar | -0.312 | small | 0.1230 | - |
| Brahmin vs Chettri | 0.238 | small | 0.3365 | Cohen's d (negligible) and Cliff's delta (small) disagree; variance ratio 1.9x - trust the rank-based delta |
| Chettri vs Madheshi | -0.187 | small | 0.5738 | - |
| Madheshi vs Newar | -0.083 | negligible | 1.0000 | - |
| Brahmin vs Madheshi | 0.070 | negligible | 1.0000 | - |


Permutation test on the deployment TAR gap: observed 0.000, p = 1.0000 (1000 permutations).


**AdaFace** - per-group metrics

| Group | n | Genuine | Impostor (within) | TAR @ global | TAR @ FMR 1% | FMR | EER | AUC | Status |
|---|---|---|---|---|---|---|---|---|---|
| Brahmin | 11 | 45 | 621 | 0.956 | 0.933 | 0.023 | 0.045 | 0.997 |  |
| Chettri | 9 | 36 | 370 | 1.000 | 1.000 | 0.003 | 0.000 | 1.000 |  |
| Madheshi | 10 | 49 | 581 | 1.000 | 1.000 | 0.062 | 0.001 | 1.000 |  |
| Newar | 9 | 39 | 426 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 |  |


**AdaFace** - disparity with confidence intervals

| Metric | Value | 95% CI | Best | Worst | Reading |
|---|---|---|---|---|---|
| gap_tar_at_global_thr | 0.044 | [0.000, 0.125] | Newar | Brahmin | inconclusive - CI includes 0 |
| ratio_tar_at_global_thr | 0.956 | [0.875, 1.000] | Newar | Brahmin | inconclusive - CI includes 1.0 |
| gap_tar_at_fmr_1pct | 0.067 | [0.000, 0.229] | Newar | Brahmin | inconclusive - CI includes 0 |
| gap_fmr_at_global_thr | 0.062 | [0.012, 0.151] | Newar | Madheshi | **detected** - CI excludes 0 |
| ratio_fmr_at_global_thr | 0.000 | [0.000, 0.000] | Newar | Madheshi | **detected** - CI excludes 1.0 (below the 0.80 adverse-impact floor) |
| gap_eer | 0.045 | [0.000, 0.123] | Chettri | Brahmin | inconclusive - CI includes 0 |
| gap_tar_calibrated | 0.067 | - | - | - | no interval |
| share_of_gap_from_threshold | -0.500 | - | - | - | no interval |


**AdaFace** - largest pairwise effect sizes

| Pair | Cliff's delta | Magnitude | p (Holm) | Caution |
|---|---|---|---|---|
| Brahmin vs Chettri | 0.285 | small | 0.1708 | Cohen's d (negligible) and Cliff's delta (small) disagree; variance ratio 1.7x - trust the rank-based delta |
| Chettri vs Newar | -0.274 | small | 0.2114 | - |
| Brahmin vs Madheshi | 0.186 | small | 0.4830 | Cohen's d (negligible) and Cliff's delta (small) disagree; variance ratio 1.5x - trust the rank-based delta |
| Madheshi vs Newar | -0.148 | small | 0.7088 | - |
| Chettri vs Madheshi | -0.122 | negligible | 0.7088 | - |


Permutation test on the deployment TAR gap: observed 0.044, p = 0.6334 (1000 permutations).


**EdgeFace** - per-group metrics

| Group | n | Genuine | Impostor (within) | TAR @ global | TAR @ FMR 1% | FMR | EER | AUC | Status |
|---|---|---|---|---|---|---|---|---|---|
| Brahmin | 11 | 45 | 621 | 0.933 | 0.911 | 0.023 | 0.045 | 0.995 |  |
| Chettri | 9 | 36 | 370 | 1.000 | 1.000 | 0.003 | 0.000 | 1.000 |  |
| Madheshi | 10 | 49 | 581 | 1.000 | 1.000 | 0.034 | 0.015 | 1.000 |  |
| Newar | 9 | 39 | 426 | 1.000 | 1.000 | 0.012 | 0.000 | 1.000 |  |


**EdgeFace** - disparity with confidence intervals

| Metric | Value | 95% CI | Best | Worst | Reading |
|---|---|---|---|---|---|
| gap_tar_at_global_thr | 0.067 | [0.000, 0.188] | Newar | Brahmin | inconclusive - CI includes 0 |
| ratio_tar_at_global_thr | 0.933 | [0.812, 1.000] | Newar | Brahmin | inconclusive - CI includes 1.0 |
| gap_tar_at_fmr_1pct | 0.089 | [0.000, 0.292] | Newar | Brahmin | inconclusive - CI includes 0 |
| gap_fmr_at_global_thr | 0.032 | [0.009, 0.118] | Chettri | Madheshi | **detected** - CI excludes 0 |
| ratio_fmr_at_global_thr | 0.079 | [0.000, 0.351] | Chettri | Madheshi | **detected** - CI excludes 1.0 (below the 0.80 adverse-impact floor) |
| gap_eer | 0.045 | [0.000, 0.126] | Chettri | Brahmin | inconclusive - CI includes 0 |
| gap_tar_calibrated | 0.089 | - | - | - | no interval |
| share_of_gap_from_threshold | -0.333 | - | - | - | no interval |


**EdgeFace** - largest pairwise effect sizes

| Pair | Cliff's delta | Magnitude | p (Holm) | Caution |
|---|---|---|---|---|
| Chettri vs Newar | -0.336 | medium | 0.0751 | - |
| Madheshi vs Newar | -0.291 | small | 0.0977 | Cohen's d (medium) and Cliff's delta (small) disagree; variance ratio 1.6x - trust the rank-based delta |
| Brahmin vs Chettri | 0.273 | small | 0.1444 | Cohen's d (negligible) and Cliff's delta (small) disagree; variance ratio 2.2x - trust the rank-based delta |
| Brahmin vs Madheshi | 0.194 | small | 0.3208 | - |
| Chettri vs Madheshi | 0.015 | negligible | 1.0000 | - |


Permutation test on the deployment TAR gap: observed 0.067, p = 0.5504 (1000 permutations).


### Gender

**ArcFace** - per-group metrics

| Group | n | Genuine | Impostor (within) | TAR @ global | TAR @ FMR 1% | FMR | EER | AUC | Status |
|---|---|---|---|---|---|---|---|---|---|
| Female | 20 | 92 | 2323 | 0.967 | 0.967 | 0.035 | 0.033 | 0.998 |  |
| Male | 21 | 86 | 2329 | 1.000 | 1.000 | 0.003 | 0.000 | 1.000 |  |


**ArcFace** - disparity with confidence intervals

| Metric | Value | 95% CI | Best | Worst | Reading |
|---|---|---|---|---|---|
| gap_tar_at_global_thr | 0.033 | [0.000, 0.102] | Male | Female | inconclusive - CI includes 0 |
| ratio_tar_at_global_thr | 0.967 | [0.898, 1.000] | Male | Female | inconclusive - CI includes 1.0 |
| gap_tar_at_fmr_1pct | 0.033 | [0.000, 0.112] | Male | Female | inconclusive - CI includes 0 |
| gap_fmr_at_global_thr | 0.031 | [0.003, 0.076] | Male | Female | **detected** - CI excludes 0 |
| ratio_fmr_at_global_thr | 0.099 | [0.000, 0.643] | Male | Female | **detected** - CI excludes 1.0 (below the 0.80 adverse-impact floor) |
| gap_eer | 0.033 | [0.000, 0.061] | Male | Female | inconclusive - CI includes 0 |
| gap_tar_calibrated | 0.033 | - | - | - | no interval |
| share_of_gap_from_threshold | 0.000 | - | - | - | no interval |


**ArcFace** - largest pairwise effect sizes

| Pair | Cliff's delta | Magnitude | p (Holm) | Caution |
|---|---|---|---|---|
| Female vs Male | -0.117 | negligible | 0.1763 | Cohen's d (small) and Cliff's delta (negligible) disagree; variance ratio 1.8x - trust the rank-based delta |


Permutation test on the deployment TAR gap: observed 0.033, p = 0.6144 (1000 permutations).


**AdaFace** - per-group metrics

| Group | n | Genuine | Impostor (within) | TAR @ global | TAR @ FMR 1% | FMR | EER | AUC | Status |
|---|---|---|---|---|---|---|---|---|---|
| Female | 20 | 92 | 2323 | 0.946 | 0.913 | 0.032 | 0.054 | 0.992 |  |
| Male | 21 | 86 | 2329 | 1.000 | 1.000 | 0.006 | 0.000 | 1.000 |  |


**AdaFace** - disparity with confidence intervals

| Metric | Value | 95% CI | Best | Worst | Reading |
|---|---|---|---|---|---|
| gap_tar_at_global_thr | 0.054 | [0.000, 0.137] | Male | Female | inconclusive - CI includes 0 |
| ratio_tar_at_global_thr | 0.946 | [0.863, 1.000] | Male | Female | inconclusive - CI includes 1.0 |
| gap_tar_at_fmr_1pct | 0.087 | [0.000, 0.191] | Male | Female | inconclusive - CI includes 0 |
| gap_fmr_at_global_thr | 0.026 | [0.003, 0.057] | Male | Female | **detected** - CI excludes 0 |
| ratio_fmr_at_global_thr | 0.175 | [0.000, 0.703] | Male | Female | **detected** - CI excludes 1.0 (below the 0.80 adverse-impact floor) |
| gap_eer | 0.054 | [0.000, 0.113] | Male | Female | inconclusive - CI includes 0 |
| gap_tar_calibrated | 0.087 | - | - | - | no interval |
| share_of_gap_from_threshold | -0.600 | - | - | - | no interval |


**AdaFace** - largest pairwise effect sizes

| Pair | Cliff's delta | Magnitude | p (Holm) | Caution |
|---|---|---|---|---|
| Female vs Male | -0.072 | negligible | 0.4092 | Cohen's d (small) and Cliff's delta (negligible) disagree; variance ratio 1.6x - trust the rank-based delta |


Permutation test on the deployment TAR gap: observed 0.054, p = 0.2717 (1000 permutations).


**EdgeFace** - per-group metrics

| Group | n | Genuine | Impostor (within) | TAR @ global | TAR @ FMR 1% | FMR | EER | AUC | Status |
|---|---|---|---|---|---|---|---|---|---|
| Female | 20 | 92 | 2323 | 0.935 | 0.924 | 0.028 | 0.043 | 0.995 |  |
| Male | 21 | 86 | 2329 | 1.000 | 1.000 | 0.004 | 0.000 | 1.000 |  |


**EdgeFace** - disparity with confidence intervals

| Metric | Value | 95% CI | Best | Worst | Reading |
|---|---|---|---|---|---|
| gap_tar_at_global_thr | 0.065 | [0.000, 0.167] | Male | Female | inconclusive - CI includes 0 |
| ratio_tar_at_global_thr | 0.935 | [0.833, 1.000] | Male | Female | inconclusive - CI includes 1.0 |
| gap_tar_at_fmr_1pct | 0.076 | [0.000, 0.202] | Male | Female | inconclusive - CI includes 0 |
| gap_fmr_at_global_thr | 0.024 | [0.003, 0.055] | Male | Female | **detected** - CI excludes 0 |
| ratio_fmr_at_global_thr | 0.138 | [0.000, 0.659] | Male | Female | **detected** - CI excludes 1.0 (below the 0.80 adverse-impact floor) |
| gap_eer | 0.043 | [0.000, 0.090] | Male | Female | **detected** - CI excludes 0 |
| gap_tar_calibrated | 0.076 | - | - | - | no interval |
| share_of_gap_from_threshold | -0.167 | - | - | - | no interval |


**EdgeFace** - largest pairwise effect sizes

| Pair | Cliff's delta | Magnitude | p (Holm) | Caution |
|---|---|---|---|---|
| Female vs Male | -0.155 | small | 0.0741 | - |


Permutation test on the deployment TAR gap: observed 0.065, p = 0.3007 (1000 permutations).


### Age band

**ArcFace** - per-group metrics

| Group | n | Genuine | Impostor (within) | TAR @ global | TAR @ FMR 1% | FMR | EER | AUC | Status |
|---|---|---|---|---|---|---|---|---|---|
| adult | 17 | 76 | 1635 | 1.000 | 1.000 | 0.010 | 0.002 | 1.000 |  |
| old | 8 | 36 | 342 | 1.000 | 1.000 | 0.006 | 0.000 | 1.000 |  |
| young | 16 | 66 | 1312 | 0.955 | 0.985 | 0.007 | 0.015 | 0.999 |  |


**ArcFace** - disparity with confidence intervals

| Metric | Value | 95% CI | Best | Worst | Reading |
|---|---|---|---|---|---|
| gap_tar_at_global_thr | 0.045 | [0.000, 0.143] | old | young | inconclusive - CI includes 0 |
| ratio_tar_at_global_thr | 0.955 | [0.857, 1.000] | old | young | inconclusive - CI includes 1.0 |
| gap_tar_at_fmr_1pct | 0.015 | [0.000, 0.122] | old | young | inconclusive - CI includes 0 |
| gap_fmr_at_global_thr | 0.005 | [0.001, 0.042] | old | adult | **detected** - CI excludes 0 |
| ratio_fmr_at_global_thr | 0.562 | [0.000, 0.594] | old | adult | **detected** - CI excludes 1.0 (below the 0.80 adverse-impact floor) |
| gap_eer | 0.015 | [0.000, 0.048] | old | young | inconclusive - CI includes 0 |
| gap_tar_calibrated | 0.015 | - | - | - | no interval |
| share_of_gap_from_threshold | 0.667 | - | - | - | no interval |


**ArcFace** - largest pairwise effect sizes

| Pair | Cliff's delta | Magnitude | p (Holm) | Caution |
|---|---|---|---|---|
| old vs young | 0.085 | negligible | 1.0000 | Cohen's d (small) and Cliff's delta (negligible) disagree; variance ratio 2.3x - trust the rank-based delta |
| adult vs old | -0.059 | negligible | 1.0000 | Cohen's d (small) and Cliff's delta (negligible) disagree; variance ratio 2.1x - trust the rank-based delta |
| adult vs young | 0.034 | negligible | 1.0000 | - |


Permutation test on the deployment TAR gap: observed 0.045, p = 0.3107 (1000 permutations).


**AdaFace** - per-group metrics

| Group | n | Genuine | Impostor (within) | TAR @ global | TAR @ FMR 1% | FMR | EER | AUC | Status |
|---|---|---|---|---|---|---|---|---|---|
| adult | 17 | 76 | 1635 | 0.974 | 0.961 | 0.015 | 0.026 | 0.998 |  |
| old | 8 | 36 | 342 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 |  |
| young | 16 | 66 | 1312 | 0.955 | 0.955 | 0.018 | 0.046 | 0.994 |  |


**AdaFace** - disparity with confidence intervals

| Metric | Value | 95% CI | Best | Worst | Reading |
|---|---|---|---|---|---|
| gap_tar_at_global_thr | 0.045 | [0.000, 0.143] | old | young | inconclusive - CI includes 0 |
| ratio_tar_at_global_thr | 0.955 | [0.857, 1.000] | old | young | inconclusive - CI includes 1.0 |
| gap_tar_at_fmr_1pct | 0.045 | [0.000, 0.167] | old | young | inconclusive - CI includes 0 |
| gap_fmr_at_global_thr | 0.018 | [0.007, 0.050] | old | young | **detected** - CI excludes 0 |
| ratio_fmr_at_global_thr | 0.000 | [0.000, 0.000] | old | young | **detected** - CI excludes 1.0 (below the 0.80 adverse-impact floor) |
| gap_eer | 0.046 | [0.000, 0.101] | old | young | inconclusive - CI includes 0 |
| gap_tar_calibrated | 0.045 | - | - | - | no interval |
| share_of_gap_from_threshold | 0.000 | - | - | - | no interval |


**AdaFace** - largest pairwise effect sizes

| Pair | Cliff's delta | Magnitude | p (Holm) | Caution |
|---|---|---|---|---|
| old vs young | 0.069 | negligible | 1.0000 | Cohen's d (small) and Cliff's delta (negligible) disagree; variance ratio 1.8x - trust the rank-based delta |
| adult vs young | 0.039 | negligible | 1.0000 | - |
| adult vs old | -0.016 | negligible | 1.0000 | - |


Permutation test on the deployment TAR gap: observed 0.045, p = 0.7163 (1000 permutations).


**EdgeFace** - per-group metrics

| Group | n | Genuine | Impostor (within) | TAR @ global | TAR @ FMR 1% | FMR | EER | AUC | Status |
|---|---|---|---|---|---|---|---|---|---|
| adult | 17 | 76 | 1635 | 0.961 | 0.961 | 0.013 | 0.028 | 0.998 |  |
| old | 8 | 36 | 342 | 1.000 | 1.000 | 0.020 | 0.000 | 1.000 |  |
| young | 16 | 66 | 1312 | 0.955 | 0.955 | 0.012 | 0.016 | 0.999 |  |


**EdgeFace** - disparity with confidence intervals

| Metric | Value | 95% CI | Best | Worst | Reading |
|---|---|---|---|---|---|
| gap_tar_at_global_thr | 0.045 | [0.000, 0.152] | old | young | inconclusive - CI includes 0 |
| ratio_tar_at_global_thr | 0.955 | [0.848, 1.000] | old | young | inconclusive - CI includes 1.0 |
| gap_tar_at_fmr_1pct | 0.045 | [0.000, 0.192] | old | young | inconclusive - CI includes 0 |
| gap_fmr_at_global_thr | 0.008 | [0.003, 0.062] | young | old | **detected** - CI excludes 0 |
| ratio_fmr_at_global_thr | 0.596 | [0.000, 0.682] | young | old | **detected** - CI excludes 1.0 (below the 0.80 adverse-impact floor) |
| gap_eer | 0.028 | [0.000, 0.082] | old | adult | inconclusive - CI includes 0 |
| gap_tar_calibrated | 0.045 | - | - | - | no interval |
| share_of_gap_from_threshold | 0.000 | - | - | - | no interval |


**EdgeFace** - largest pairwise effect sizes

| Pair | Cliff's delta | Magnitude | p (Holm) | Caution |
|---|---|---|---|---|
| adult vs old | -0.064 | negligible | 1.0000 | Cohen's d (small) and Cliff's delta (negligible) disagree; variance ratio 2.0x - trust the rank-based delta |
| old vs young | 0.063 | negligible | 1.0000 | Cohen's d (small) and Cliff's delta (negligible) disagree; variance ratio 1.9x - trust the rank-based delta |
| adult vs young | -0.021 | negligible | 1.0000 | - |


Permutation test on the deployment TAR gap: observed 0.045, p = 0.7722 (1000 permutations).


## 5. Headline findings

A result is listed here only if its 95% interval excludes the null value. The right-hand columns ask whether the same pattern appears in the other models, because a disparity that exists in one embedder and not the others is a property of that embedder.

| Attribute | Metric | Models flagged | Which models | Worst group | Same group? |
|---|---|---|---|---|---|
| Ethnicity | gap_fmr_at_global_thr | 3 of 3 | ArcFace, AdaFace, EdgeFace | Madheshi | yes |
| Ethnicity | ratio_fmr_at_global_thr | 3 of 3 | ArcFace, AdaFace, EdgeFace | Madheshi | yes |
| Gender | gap_eer | 1 of 3 | EdgeFace | Female | no |
| Gender | gap_fmr_at_global_thr | 3 of 3 | ArcFace, AdaFace, EdgeFace | Female | yes |
| Gender | ratio_fmr_at_global_thr | 3 of 3 | ArcFace, AdaFace, EdgeFace | Female | yes |
| Age band | gap_fmr_at_global_thr | 3 of 3 | ArcFace, AdaFace, EdgeFace | adult; old; young | no |
| Age band | ratio_fmr_at_global_thr | 3 of 3 | ArcFace, AdaFace, EdgeFace | adult; old; young | no |

- Ethnicity: **Madheshi** is the worst-performing group on `gap_fmr_at_global_thr` in every model where the interval excludes zero.
- Gender: **Female** is the worst-performing group on `gap_fmr_at_global_thr` in every model where the interval excludes zero.

## 6. Cross-model agreement

A group difference is only a property of the population if it survives a change of embedder. Kendall's tau compares the ordering of groups by EER between two models; sign agreement is the fraction of group pairs ordered the same way by both. EER is used for the ranking because TAR saturates at 1.000 for most groups at this sample size, which ties every group and makes the ranking uninformative.

| Attribute | Model pair | Groups | Kendall tau | p | Sign agreement |
|---|---|---|---|---|---|
| Ethnicity | AdaFace vs ArcFace | 4 | 0.667 | 0.1742 | 1.000 |
| Ethnicity | AdaFace vs EdgeFace | 4 | 1.000 | 0.0415 | 1.000 |
| Ethnicity | ArcFace vs EdgeFace | 4 | 0.667 | 0.1742 | 1.000 |
| Gender | AdaFace vs ArcFace | 2 | - | - | 1.000 |
| Gender | AdaFace vs EdgeFace | 2 | - | - | 1.000 |
| Gender | ArcFace vs EdgeFace | 2 | - | - | 1.000 |
| Age band | AdaFace vs ArcFace | 3 | 1.000 | 0.1172 | 1.000 |
| Age band | AdaFace vs EdgeFace | 3 | 0.333 | 0.6015 | 0.667 |
| Age band | ArcFace vs EdgeFace | 3 | 0.333 | 0.6015 | 0.667 |


## 7. Explainability: occlusion sensitivity

Each facial region was occluded in turn and the genuine-pair similarity re-measured. A larger negative change means the model relies on that region more.

- **ArcFace**: most to least damaging - left_eye (-0.057) > right_eye (-0.050) > nose (-0.039) > mouth (-0.030) > cheeks (-0.020)
- **AdaFace**: most to least damaging - left_eye (-0.067) > right_eye (-0.063) > nose (-0.046) > mouth (-0.023) > cheeks (-0.017)
- **EdgeFace**: most to least damaging - left_eye (-0.084) > right_eye (-0.077) > nose (-0.053) > mouth (-0.035) > cheeks (-0.023)


## 8. What this analysis cannot show

- **Smallest group is Tamang_Rai with 2 participants.** Confidence intervals for that group will be wide; any comparison involving it should be read as suggestive at best.
- **Skin tone is not recorded**, so that fairness dimension has no data. The requirement asks for it; the report cannot supply it.
- **Age is a three-band self-report** (young / adult / old), not a numeric age, so no age-gradient analysis is possible.
- **One session per participant.** No cross-session or cross-camera claim is supported.
- **Pair counts are not independent** - a participant with five images contributes ten genuine pairs. The bootstrap resamples at the subject level for this reason, but the raw pair counts in the tables overstate the effective sample size.
- **Ethnicity is self-reported and not inferred.** Group sizes reflect who was recruited, not the population.


## 9. Where the numbers live

| Question | File |
|---|---|
| Per-group metrics | `results/fairness_<model>_<attribute>_groups.csv` |
| Group differences with CIs | `results/fairness_<model>_<attribute>_disparity.csv` |
| Pairwise effect sizes | `results/fairness_<model>_<attribute>_effects.csv` |
| Permutation test | `results/fairness_<model>_<attribute>_permutation.csv` |
| Cross-model agreement | `results/cross_model_summary.csv` |
| Overall performance | `results/<model>_summary.csv` |
| Bootstrap intervals | `results/<model>_bootstrap_ci.csv` |
| Occlusion sensitivity | `results/occlusion_sensitivity_summary.csv` |
| Participant labels | `metadata/participants.csv` |


---

*42 participants, 141 usable images. Generated by `src/fairness_report.py`.*
