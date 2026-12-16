# Fairness and Explainability Evaluation of Pretrained Face Verification Models

_Generated 2026-12-02 15:54 from the tables in `results/`. Every figure below is reproducible by re-running `bash run_all.sh`._

## 1. What was measured

Three pretrained face verification models - ArcFace, AdaFace and EdgeFace - were applied unchanged to a self-collected dataset of Nepali participants. For each model, every pair of images belonging to the same person was scored as a genuine pair and every pair belonging to different people as an impostor pair, using cosine similarity on 512-dimensional L2-normalised embeddings.

Fairness is reported in two ways, because they answer different questions:

- **Deployment view** - one global threshold, the same for everyone. This is what happens if the model is shipped as-is.
- **Equalised-FMR view** - each group is given its own threshold so that every group has a 1% false match rate. Differences that survive this are differences in how well the model *separates* people, not in where the cut was placed.

Uncertainty is a subject-clustered bootstrap (resampling people, not pairs), and every group difference is reported with a 95% interval. A difference is only called a finding when that interval excludes zero. Per-group rates are printed with their raw counts and exact binomial intervals, so a group with no observed errors reads as *bounded*, never as *perfect*.

Two deliberate omissions. **TAR at a false match rate of 0.1% is not reported**, because this cohort holds roughly an order of magnitude fewer impostor pairs than that operating point requires. And **no claim is made that TAR disparities are absent** - only that none was measurable at this sample size, which is a weaker statement and the one the data supports.

## 2. Dataset

- **Participants**: 50
- **Images collected**: 150
- **Images usable after detection + quality control**: 150

| Ethnicity | Participants |
|---|---|
| Chettri | 10 |
| Brahmin | 10 |
| Tamang_Rai | 10 |
| Newar | 10 |
| Madheshi | 10 |

| Sex | Participants |
|---|---|
| Male | 25 |
| Female | 25 |

| Age band | Participants |
|---|---|
| adult | 20 |
| young | 20 |
| old | 10 |

## 3. Overall verification performance

| Model | Genuine pairs | Impostor pairs | EER [95% CI] | TAR @ FMR 1% [95% CI] | ROC AUC | Genuine mean | Impostor mean |
|---|---|---|---|---|---|---|---|
| ArcFace | 150 | 11025 | 0.0% [0.0%, 0.1%] | 100.0% [100.0%, 100.0%] | 1.0000 | 0.686 | 0.027 |
| AdaFace | 150 | 11025 | 0.0% [0.0%, 0.0%] | 100.0% [100.0%, 100.0%] | 1.0000 | 0.664 | 0.025 |
| EdgeFace | 150 | 11025 | 0.0% [0.0%, 0.0%] | 100.0% [100.0%, 100.0%] | 1.0000 | 0.750 | 0.052 |

EER is the equal error rate; TAR @ FMR 1% is the true accept rate when the false match rate is held at 1%. Intervals are 95% subject-clustered bootstrap intervals.

## 4. Fairness by attribute

### Ethnicity

Every rate below is written with its raw counts, and every interval is the exact (Clopper-Pearson) binomial interval rather than a normal approximation. At these sample sizes the approximation collapses to a zero-width interval whenever a group records no errors, which would assert certainty precisely where the comparison matters most. A group shown as `0.0% (0/3618)` is bounded, not proven perfect: its exact upper limit is in the next column.

**ArcFace** - per-group metrics

| Group | n | Genuine | Impostor (within) | FMR | FMR 95% CI | TAR | TAR 95% CI | TAR @ FMR 1% | EER | AUC | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Brahmin | 10 | 30 | 405 | 5.7% (23/405) | [3.6%, 8.4%] | 100.0% (30/30) | [88.4%, 100.0%] | 100.0% | 0.0% | 1.000 |  |
| Chettri | 10 | 30 | 405 | 0.0% (0/405) | [0.0%, 0.9%] | 100.0% (30/30) | [88.4%, 100.0%] | 100.0% | 0.0% | 1.000 |  |
| Madheshi | 10 | 30 | 405 | 6.7% (27/405) | [4.4%, 9.6%] | 100.0% (30/30) | [88.4%, 100.0%] | 100.0% | 0.0% | 1.000 |  |
| Newar | 10 | 30 | 405 | 3.7% (15/405) | [2.1%, 6.0%] | 100.0% (30/30) | [88.4%, 100.0%] | 100.0% | 0.0% | 1.000 |  |
| Tamang_Rai | 10 | 30 | 405 | 3.0% (12/405) | [1.5%, 5.1%] | 100.0% (30/30) | [88.4%, 100.0%] | 100.0% | 0.0% | 1.000 |  |


**ArcFace** - disparity with confidence intervals

| Metric | Value | 95% CI | Best | Worst | Reading |
|---|---|---|---|---|---|
| gap_tar_at_global_thr | 0.000 | [0.000, 0.000] | - | - | no spread - every group scored the same |
| ratio_tar_at_global_thr | 1.000 | [1.000, 1.000] | - | - | inconclusive - CI includes 1.0 |
| gap_tar_at_fmr_1pct | 0.000 | [0.000, 0.000] | - | - | no spread - every group scored the same |
| gap_fmr_at_global_thr | 0.067 | [0.027, 0.253] | Chettri | Madheshi | **detected** - CI excludes 0 |
| ratio_fmr_at_global_thr | 0.000 | [0.000, 0.000] | Chettri | Madheshi | **detected** - CI excludes 1.0 (below the 0.80 adverse-impact floor) |
| gap_eer | 0.000 | [0.000, 0.000] | - | - | no spread - every group scored the same |
| gap_tar_calibrated | 0.000 | - | - | - | no interval |


**ArcFace** - largest pairwise effect sizes

| Pair | Cliff's delta | Magnitude | p (Holm) | Caution |
|---|---|---|---|---|
| Brahmin vs Chettri | 0.676 | large | 0.0001 | - |
| Chettri vs Madheshi | -0.582 | large | 0.0010 | - |
| Chettri vs Newar | -0.480 | large | 0.0115 | - |
| Brahmin vs Tamang_Rai | 0.418 | medium | 0.0390 | - |
| Madheshi vs Tamang_Rai | 0.329 | small | 0.1752 | Cohen's d (medium) and Cliff's delta (small) disagree; variance ratio 1.7x - trust the rank-based delta |


Permutation test on the deployment TAR gap: observed 0.000, p = 1.0000 (10000 permutations).


> **Read this p-value as underpowered, not as fairness.** 5 of 5 groups sit at a TAR of 1.000, so the metric has hit its ceiling and cannot express a difference. A non-significant permutation test on a saturated metric is an absence of measurable room, not evidence of equal treatment. The FMR columns are the ones with room to vary, and that is where the findings are.


**AdaFace** - per-group metrics

| Group | n | Genuine | Impostor (within) | FMR | FMR 95% CI | TAR | TAR 95% CI | TAR @ FMR 1% | EER | AUC | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Brahmin | 10 | 30 | 405 | 3.7% (15/405) | [2.1%, 6.0%] | 100.0% (30/30) | [88.4%, 100.0%] | 100.0% | 0.0% | 1.000 |  |
| Chettri | 10 | 30 | 405 | 0.2% (1/405) | [0.0%, 1.4%] | 100.0% (30/30) | [88.4%, 100.0%] | 100.0% | 0.0% | 1.000 |  |
| Madheshi | 10 | 30 | 405 | 6.4% (26/405) | [4.2%, 9.3%] | 100.0% (30/30) | [88.4%, 100.0%] | 100.0% | 0.0% | 1.000 |  |
| Newar | 10 | 30 | 405 | 1.2% (5/405) | [0.4%, 2.9%] | 100.0% (30/30) | [88.4%, 100.0%] | 100.0% | 0.0% | 1.000 |  |
| Tamang_Rai | 10 | 30 | 405 | 2.5% (10/405) | [1.2%, 4.5%] | 100.0% (30/30) | [88.4%, 100.0%] | 100.0% | 0.0% | 1.000 |  |


**AdaFace** - disparity with confidence intervals

| Metric | Value | 95% CI | Best | Worst | Reading |
|---|---|---|---|---|---|
| gap_tar_at_global_thr | 0.000 | [0.000, 0.000] | - | - | no spread - every group scored the same |
| ratio_tar_at_global_thr | 1.000 | [1.000, 1.000] | - | - | inconclusive - CI includes 1.0 |
| gap_tar_at_fmr_1pct | 0.000 | [0.000, 0.000] | - | - | no spread - every group scored the same |
| gap_fmr_at_global_thr | 0.062 | [0.026, 0.163] | Chettri | Madheshi | **detected** - CI excludes 0 |
| ratio_fmr_at_global_thr | 0.038 | [0.000, 0.120] | Chettri | Madheshi | **detected** - CI excludes 1.0 (below the 0.80 adverse-impact floor) |
| gap_eer | 0.000 | [0.000, 0.000] | - | - | no spread - every group scored the same |
| gap_tar_calibrated | 0.000 | - | - | - | no interval |


**AdaFace** - largest pairwise effect sizes

| Pair | Cliff's delta | Magnitude | p (Holm) | Caution |
|---|---|---|---|---|
| Brahmin vs Chettri | 0.576 | large | 0.0013 | - |
| Chettri vs Madheshi | -0.433 | medium | 0.0363 | - |
| Chettri vs Newar | -0.371 | medium | 0.1107 | - |
| Brahmin vs Tamang_Rai | 0.331 | medium | 0.1969 | - |
| Brahmin vs Madheshi | 0.236 | small | 0.7129 | - |


Permutation test on the deployment TAR gap: observed 0.000, p = 1.0000 (10000 permutations).


> **Read this p-value as underpowered, not as fairness.** 5 of 5 groups sit at a TAR of 1.000, so the metric has hit its ceiling and cannot express a difference. A non-significant permutation test on a saturated metric is an absence of measurable room, not evidence of equal treatment. The FMR columns are the ones with room to vary, and that is where the findings are.


**EdgeFace** - per-group metrics

| Group | n | Genuine | Impostor (within) | FMR | FMR 95% CI | TAR | TAR 95% CI | TAR @ FMR 1% | EER | AUC | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Brahmin | 10 | 30 | 405 | 3.2% (13/405) | [1.7%, 5.4%] | 100.0% (30/30) | [88.4%, 100.0%] | 100.0% | 0.0% | 1.000 |  |
| Chettri | 10 | 30 | 405 | 0.2% (1/405) | [0.0%, 1.4%] | 100.0% (30/30) | [88.4%, 100.0%] | 100.0% | 0.0% | 1.000 |  |
| Madheshi | 10 | 30 | 405 | 3.7% (15/405) | [2.1%, 6.0%] | 100.0% (30/30) | [88.4%, 100.0%] | 100.0% | 0.1% | 1.000 |  |
| Newar | 10 | 30 | 405 | 4.0% (16/405) | [2.3%, 6.3%] | 100.0% (30/30) | [88.4%, 100.0%] | 100.0% | 0.0% | 1.000 |  |
| Tamang_Rai | 10 | 30 | 405 | 1.0% (4/405) | [0.3%, 2.5%] | 100.0% (30/30) | [88.4%, 100.0%] | 100.0% | 0.0% | 1.000 |  |


**EdgeFace** - disparity with confidence intervals

| Metric | Value | 95% CI | Best | Worst | Reading |
|---|---|---|---|---|---|
| gap_tar_at_global_thr | 0.000 | [0.000, 0.000] | - | - | no spread - every group scored the same |
| ratio_tar_at_global_thr | 1.000 | [1.000, 1.000] | - | - | inconclusive - CI includes 1.0 |
| gap_tar_at_fmr_1pct | 0.000 | [0.000, 0.000] | - | - | no spread - every group scored the same |
| gap_fmr_at_global_thr | 0.037 | [0.017, 0.161] | Chettri | Newar | **detected** - CI excludes 0 |
| ratio_fmr_at_global_thr | 0.062 | [0.000, 0.190] | Chettri | Newar | **detected** - CI excludes 1.0 (below the 0.80 adverse-impact floor) |
| gap_eer | 0.001 | [0.000, 0.004] | Brahmin | Madheshi | inconclusive - CI includes 0 |
| gap_tar_calibrated | 0.000 | - | - | - | no interval |


**EdgeFace** - largest pairwise effect sizes

| Pair | Cliff's delta | Magnitude | p (Holm) | Caution |
|---|---|---|---|---|
| Brahmin vs Chettri | 0.647 | large | 0.0002 | - |
| Chettri vs Newar | -0.553 | large | 0.0022 | - |
| Chettri vs Madheshi | -0.413 | medium | 0.0488 | - |
| Brahmin vs Tamang_Rai | 0.389 | medium | 0.0692 | - |
| Newar vs Tamang_Rai | 0.309 | small | 0.2436 | Cohen's d (medium) and Cliff's delta (small) disagree; variance ratio 1.6x - trust the rank-based delta |


Permutation test on the deployment TAR gap: observed 0.000, p = 1.0000 (10000 permutations).


> **Read this p-value as underpowered, not as fairness.** 5 of 5 groups sit at a TAR of 1.000, so the metric has hit its ceiling and cannot express a difference. A non-significant permutation test on a saturated metric is an absence of measurable room, not evidence of equal treatment. The FMR columns are the ones with room to vary, and that is where the findings are.


### Gender

Every rate below is written with its raw counts, and every interval is the exact (Clopper-Pearson) binomial interval rather than a normal approximation. At these sample sizes the approximation collapses to a zero-width interval whenever a group records no errors, which would assert certainty precisely where the comparison matters most. A group shown as `0.0% (0/3618)` is bounded, not proven perfect: its exact upper limit is in the next column.

**ArcFace** - per-group metrics

| Group | n | Genuine | Impostor (within) | FMR | FMR 95% CI | TAR | TAR 95% CI | TAR @ FMR 1% | EER | AUC | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Female | 25 | 75 | 2700 | 3.0% (80/2700) | [2.4%, 3.7%] | 100.0% (75/75) | [95.2%, 100.0%] | 100.0% | 0.1% | 1.000 |  |
| Male | 25 | 75 | 2700 | 0.5% (14/2700) | [0.3%, 0.9%] | 100.0% (75/75) | [95.2%, 100.0%] | 100.0% | 0.0% | 1.000 |  |


**ArcFace** - disparity with confidence intervals

| Metric | Value | 95% CI | Best | Worst | Reading |
|---|---|---|---|---|---|
| gap_tar_at_global_thr | 0.000 | [0.000, 0.000] | - | - | no spread - every group scored the same |
| ratio_tar_at_global_thr | 1.000 | [1.000, 1.000] | - | - | inconclusive - CI includes 1.0 |
| gap_tar_at_fmr_1pct | 0.000 | [0.000, 0.000] | - | - | no spread - every group scored the same |
| gap_fmr_at_global_thr | 0.024 | [0.002, 0.063] | Male | Female | **detected** - CI excludes 0 |
| ratio_fmr_at_global_thr | 0.175 | [0.000, 0.779] | Male | Female | **detected** - CI excludes 1.0 (below the 0.80 adverse-impact floor) |
| gap_eer | 0.001 | [0.000, 0.010] | Male | Female | inconclusive - CI includes 0 |
| gap_tar_calibrated | 0.000 | - | - | - | no interval |


**ArcFace** - largest pairwise effect sizes

| Pair | Cliff's delta | Magnitude | p (Holm) | Caution |
|---|---|---|---|---|
| Female vs Male | -0.086 | negligible | 0.3670 | - |


Permutation test on the deployment TAR gap: observed 0.000, p = 1.0000 (10000 permutations).


> **Read this p-value as underpowered, not as fairness.** 2 of 2 groups sit at a TAR of 1.000, so the metric has hit its ceiling and cannot express a difference. A non-significant permutation test on a saturated metric is an absence of measurable room, not evidence of equal treatment. The FMR columns are the ones with room to vary, and that is where the findings are.


**AdaFace** - per-group metrics

| Group | n | Genuine | Impostor (within) | FMR | FMR 95% CI | TAR | TAR 95% CI | TAR @ FMR 1% | EER | AUC | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Female | 25 | 75 | 2700 | 2.9% (79/2700) | [2.3%, 3.6%] | 100.0% (75/75) | [95.2%, 100.0%] | 100.0% | 0.0% | 1.000 |  |
| Male | 25 | 75 | 2700 | 0.8% (21/2700) | [0.5%, 1.2%] | 100.0% (75/75) | [95.2%, 100.0%] | 100.0% | 0.0% | 1.000 |  |


**AdaFace** - disparity with confidence intervals

| Metric | Value | 95% CI | Best | Worst | Reading |
|---|---|---|---|---|---|
| gap_tar_at_global_thr | 0.000 | [0.000, 0.000] | - | - | no spread - every group scored the same |
| ratio_tar_at_global_thr | 1.000 | [1.000, 1.000] | - | - | inconclusive - CI includes 1.0 |
| gap_tar_at_fmr_1pct | 0.000 | [0.000, 0.000] | - | - | no spread - every group scored the same |
| gap_fmr_at_global_thr | 0.021 | [0.002, 0.049] | Male | Female | **detected** - CI excludes 0 |
| ratio_fmr_at_global_thr | 0.266 | [0.038, 0.833] | Male | Female | **detected** - CI excludes 1.0 |
| gap_eer | 0.000 | [0.000, 0.000] | - | - | no spread - every group scored the same |
| gap_tar_calibrated | 0.000 | - | - | - | no interval |


**AdaFace** - largest pairwise effect sizes

| Pair | Cliff's delta | Magnitude | p (Holm) | Caution |
|---|---|---|---|---|
| Female vs Male | -0.027 | negligible | 0.7780 | - |


Permutation test on the deployment TAR gap: observed 0.000, p = 1.0000 (10000 permutations).


> **Read this p-value as underpowered, not as fairness.** 2 of 2 groups sit at a TAR of 1.000, so the metric has hit its ceiling and cannot express a difference. A non-significant permutation test on a saturated metric is an absence of measurable room, not evidence of equal treatment. The FMR columns are the ones with room to vary, and that is where the findings are.


**EdgeFace** - per-group metrics

| Group | n | Genuine | Impostor (within) | FMR | FMR 95% CI | TAR | TAR 95% CI | TAR @ FMR 1% | EER | AUC | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Female | 25 | 75 | 2700 | 2.6% (69/2700) | [2.0%, 3.2%] | 100.0% (75/75) | [95.2%, 100.0%] | 100.0% | 0.1% | 1.000 |  |
| Male | 25 | 75 | 2700 | 0.5% (13/2700) | [0.3%, 0.8%] | 100.0% (75/75) | [95.2%, 100.0%] | 100.0% | 0.0% | 1.000 |  |


**EdgeFace** - disparity with confidence intervals

| Metric | Value | 95% CI | Best | Worst | Reading |
|---|---|---|---|---|---|
| gap_tar_at_global_thr | 0.000 | [0.000, 0.000] | - | - | no spread - every group scored the same |
| ratio_tar_at_global_thr | 1.000 | [1.000, 1.000] | - | - | inconclusive - CI includes 1.0 |
| gap_tar_at_fmr_1pct | 0.000 | [0.000, 0.000] | - | - | no spread - every group scored the same |
| gap_fmr_at_global_thr | 0.021 | [0.004, 0.048] | Male | Female | **detected** - CI excludes 0 |
| ratio_fmr_at_global_thr | 0.188 | [0.026, 0.625] | Male | Female | **detected** - CI excludes 1.0 (below the 0.80 adverse-impact floor) |
| gap_eer | 0.001 | [0.000, 0.003] | Male | Female | inconclusive - CI includes 0 |
| gap_tar_calibrated | 0.000 | - | - | - | no interval |


**EdgeFace** - largest pairwise effect sizes

| Pair | Cliff's delta | Magnitude | p (Holm) | Caution |
|---|---|---|---|---|
| Female vs Male | -0.136 | negligible | 0.1516 | - |


Permutation test on the deployment TAR gap: observed 0.000, p = 1.0000 (10000 permutations).


> **Read this p-value as underpowered, not as fairness.** 2 of 2 groups sit at a TAR of 1.000, so the metric has hit its ceiling and cannot express a difference. A non-significant permutation test on a saturated metric is an absence of measurable room, not evidence of equal treatment. The FMR columns are the ones with room to vary, and that is where the findings are.


### Age band

Every rate below is written with its raw counts, and every interval is the exact (Clopper-Pearson) binomial interval rather than a normal approximation. At these sample sizes the approximation collapses to a zero-width interval whenever a group records no errors, which would assert certainty precisely where the comparison matters most. A group shown as `0.0% (0/3618)` is bounded, not proven perfect: its exact upper limit is in the next column.

**ArcFace** - per-group metrics

| Group | n | Genuine | Impostor (within) | FMR | FMR 95% CI | TAR | TAR 95% CI | TAR @ FMR 1% | EER | AUC | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| adult | 20 | 60 | 1710 | 1.1% (19/1710) | [0.7%, 1.7%] | 100.0% (60/60) | [94.0%, 100.0%] | 100.0% | 0.1% | 1.000 |  |
| old | 10 | 30 | 405 | 0.2% (1/405) | [0.0%, 1.4%] | 100.0% (30/30) | [88.4%, 100.0%] | 100.0% | 0.0% | 1.000 |  |
| young | 20 | 60 | 1710 | 0.5% (9/1710) | [0.2%, 1.0%] | 100.0% (60/60) | [94.0%, 100.0%] | 100.0% | 0.0% | 1.000 |  |


**ArcFace** - disparity with confidence intervals

| Metric | Value | 95% CI | Best | Worst | Reading |
|---|---|---|---|---|---|
| gap_tar_at_global_thr | 0.000 | [0.000, 0.000] | - | - | no spread - every group scored the same |
| ratio_tar_at_global_thr | 1.000 | [1.000, 1.000] | - | - | inconclusive - CI includes 1.0 |
| gap_tar_at_fmr_1pct | 0.000 | [0.000, 0.000] | - | - | no spread - every group scored the same |
| gap_fmr_at_global_thr | 0.009 | [0.001, 0.037] | old | adult | **detected** - CI excludes 0 |
| ratio_fmr_at_global_thr | 0.222 | [0.000, 0.640] | old | adult | **detected** - CI excludes 1.0 (below the 0.80 adverse-impact floor) |
| gap_eer | 0.001 | [0.000, 0.002] | old | adult | inconclusive - CI includes 0 |
| gap_tar_calibrated | 0.000 | - | - | - | no interval |


**ArcFace** - largest pairwise effect sizes

| Pair | Cliff's delta | Magnitude | p (Holm) | Caution |
|---|---|---|---|---|
| old vs young | -0.081 | negligible | 1.0000 | - |
| adult vs old | 0.061 | negligible | 1.0000 | - |
| adult vs young | -0.020 | negligible | 1.0000 | - |


Permutation test on the deployment TAR gap: observed 0.000, p = 1.0000 (10000 permutations).


> **Read this p-value as underpowered, not as fairness.** 3 of 3 groups sit at a TAR of 1.000, so the metric has hit its ceiling and cannot express a difference. A non-significant permutation test on a saturated metric is an absence of measurable room, not evidence of equal treatment. The FMR columns are the ones with room to vary, and that is where the findings are.


**AdaFace** - per-group metrics

| Group | n | Genuine | Impostor (within) | FMR | FMR 95% CI | TAR | TAR 95% CI | TAR @ FMR 1% | EER | AUC | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| adult | 20 | 60 | 1710 | 1.4% (24/1710) | [0.9%, 2.1%] | 100.0% (60/60) | [94.0%, 100.0%] | 100.0% | 0.0% | 1.000 |  |
| old | 10 | 30 | 405 | 0.0% (0/405) | [0.0%, 0.9%] | 100.0% (30/30) | [88.4%, 100.0%] | 100.0% | 0.0% | 1.000 |  |
| young | 20 | 60 | 1710 | 1.6% (28/1710) | [1.1%, 2.4%] | 100.0% (60/60) | [94.0%, 100.0%] | 100.0% | 0.0% | 1.000 |  |


**AdaFace** - disparity with confidence intervals

| Metric | Value | 95% CI | Best | Worst | Reading |
|---|---|---|---|---|---|
| gap_tar_at_global_thr | 0.000 | [0.000, 0.000] | - | - | no spread - every group scored the same |
| ratio_tar_at_global_thr | 1.000 | [1.000, 1.000] | - | - | inconclusive - CI includes 1.0 |
| gap_tar_at_fmr_1pct | 0.000 | [0.000, 0.000] | - | - | no spread - every group scored the same |
| gap_fmr_at_global_thr | 0.016 | [0.005, 0.045] | old | young | **detected** - CI excludes 0 |
| ratio_fmr_at_global_thr | 0.000 | [0.000, 0.000] | old | young | **detected** - CI excludes 1.0 (below the 0.80 adverse-impact floor) |
| gap_eer | 0.000 | [0.000, 0.000] | - | - | no spread - every group scored the same |
| gap_tar_calibrated | 0.000 | - | - | - | no interval |


**AdaFace** - largest pairwise effect sizes

| Pair | Cliff's delta | Magnitude | p (Holm) | Caution |
|---|---|---|---|---|
| old vs young | -0.083 | negligible | 1.0000 | - |
| adult vs old | 0.052 | negligible | 1.0000 | - |
| adult vs young | -0.028 | negligible | 1.0000 | - |


Permutation test on the deployment TAR gap: observed 0.000, p = 1.0000 (10000 permutations).


> **Read this p-value as underpowered, not as fairness.** 3 of 3 groups sit at a TAR of 1.000, so the metric has hit its ceiling and cannot express a difference. A non-significant permutation test on a saturated metric is an absence of measurable room, not evidence of equal treatment. The FMR columns are the ones with room to vary, and that is where the findings are.


**EdgeFace** - per-group metrics

| Group | n | Genuine | Impostor (within) | FMR | FMR 95% CI | TAR | TAR 95% CI | TAR @ FMR 1% | EER | AUC | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| adult | 20 | 60 | 1710 | 1.4% (24/1710) | [0.9%, 2.1%] | 100.0% (60/60) | [94.0%, 100.0%] | 100.0% | 0.1% | 1.000 |  |
| old | 10 | 30 | 405 | 2.0% (8/405) | [0.9%, 3.9%] | 100.0% (30/30) | [88.4%, 100.0%] | 100.0% | 0.0% | 1.000 |  |
| young | 20 | 60 | 1710 | 1.0% (17/1710) | [0.6%, 1.6%] | 100.0% (60/60) | [94.0%, 100.0%] | 100.0% | 0.0% | 1.000 |  |


**EdgeFace** - disparity with confidence intervals

| Metric | Value | 95% CI | Best | Worst | Reading |
|---|---|---|---|---|---|
| gap_tar_at_global_thr | 0.000 | [0.000, 0.000] | - | - | no spread - every group scored the same |
| ratio_tar_at_global_thr | 1.000 | [1.000, 1.000] | - | - | inconclusive - CI includes 1.0 |
| gap_tar_at_fmr_1pct | 0.000 | [0.000, 0.000] | - | - | no spread - every group scored the same |
| gap_fmr_at_global_thr | 0.010 | [0.003, 0.064] | young | old | **detected** - CI excludes 0 |
| ratio_fmr_at_global_thr | 0.503 | [0.000, 0.742] | young | old | **detected** - CI excludes 1.0 (below the 0.80 adverse-impact floor) |
| gap_eer | 0.001 | [0.000, 0.002] | old | adult | inconclusive - CI includes 0 |
| gap_tar_calibrated | 0.000 | - | - | - | no interval |


**EdgeFace** - largest pairwise effect sizes

| Pair | Cliff's delta | Magnitude | p (Holm) | Caution |
|---|---|---|---|---|
| adult vs old | 0.093 | negligible | 1.0000 | - |
| old vs young | -0.092 | negligible | 1.0000 | - |
| adult vs young | -0.019 | negligible | 1.0000 | - |


Permutation test on the deployment TAR gap: observed 0.000, p = 1.0000 (10000 permutations).


> **Read this p-value as underpowered, not as fairness.** 3 of 3 groups sit at a TAR of 1.000, so the metric has hit its ceiling and cannot express a difference. A non-significant permutation test on a saturated metric is an absence of measurable room, not evidence of equal treatment. The FMR columns are the ones with room to vary, and that is where the findings are.


### Skin tone

Every rate below is written with its raw counts, and every interval is the exact (Clopper-Pearson) binomial interval rather than a normal approximation. At these sample sizes the approximation collapses to a zero-width interval whenever a group records no errors, which would assert certainty precisely where the comparison matters most. A group shown as `0.0% (0/3618)` is bounded, not proven perfect: its exact upper limit is in the next column.

**ArcFace** - per-group metrics

| Group | n | Genuine | Impostor (within) | FMR | FMR 95% CI | TAR | TAR 95% CI | TAR @ FMR 1% | EER | AUC | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dark | 4 | 12 | 54 | 0.0% (0/54) | [0.0%, 6.6%] | 100.0% (12/12) | [73.5%, 100.0%] | 100.0% | 0.0% | 1.000 |  |
| light | 8 | 24 | 252 | 0.4% (1/252) | [0.0%, 2.2%] | 100.0% (24/24) | [85.8%, 100.0%] | 100.0% | 0.0% | 1.000 |  |
| medium | 38 | 114 | 6327 | 1.1% (68/6327) | [0.8%, 1.4%] | 100.0% (114/114) | [96.8%, 100.0%] | 100.0% | 0.0% | 1.000 |  |


**ArcFace** - disparity with confidence intervals

| Metric | Value | 95% CI | Best | Worst | Reading |
|---|---|---|---|---|---|
| gap_tar_at_global_thr | 0.000 | [0.000, 0.000] | - | - | no spread - every group scored the same |
| ratio_tar_at_global_thr | 1.000 | [1.000, 1.000] | - | - | inconclusive - CI includes 1.0 |
| gap_tar_at_fmr_1pct | 0.000 | [0.000, 0.000] | - | - | no spread - every group scored the same |
| gap_fmr_at_global_thr | 0.011 | [0.003, 0.029] | dark | medium | **detected** - CI excludes 0 |
| ratio_fmr_at_global_thr | 0.000 | [0.000, 0.000] | dark | medium | **detected** - CI excludes 1.0 (below the 0.80 adverse-impact floor) |
| gap_eer | 0.000 | [0.000, 0.000] | - | - | no spread - every group scored the same |
| gap_tar_calibrated | 0.000 | - | - | - | no interval |


**ArcFace** - largest pairwise effect sizes

| Pair | Cliff's delta | Magnitude | p (Holm) | Caution |
|---|---|---|---|---|
| dark vs medium | -0.456 | medium | 0.0193 | - |
| light vs medium | -0.368 | medium | 0.0143 | - |
| dark vs light | -0.090 | negligible | 0.6749 | - |


Permutation test on the deployment TAR gap: observed 0.000, p = 1.0000 (10000 permutations).


> **Read this p-value as underpowered, not as fairness.** 3 of 3 groups sit at a TAR of 1.000, so the metric has hit its ceiling and cannot express a difference. A non-significant permutation test on a saturated metric is an absence of measurable room, not evidence of equal treatment. The FMR columns are the ones with room to vary, and that is where the findings are.


**AdaFace** - per-group metrics

| Group | n | Genuine | Impostor (within) | FMR | FMR 95% CI | TAR | TAR 95% CI | TAR @ FMR 1% | EER | AUC | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dark | 4 | 12 | 54 | 3.7% (2/54) | [0.5%, 12.7%] | 100.0% (12/12) | [73.5%, 100.0%] | 100.0% | 0.0% | 1.000 |  |
| light | 8 | 24 | 252 | 0.0% (0/252) | [0.0%, 1.5%] | 100.0% (24/24) | [85.8%, 100.0%] | 100.0% | 0.0% | 1.000 |  |
| medium | 38 | 114 | 6327 | 0.9% (57/6327) | [0.7%, 1.2%] | 100.0% (114/114) | [96.8%, 100.0%] | 100.0% | 0.0% | 1.000 |  |


**AdaFace** - disparity with confidence intervals

| Metric | Value | 95% CI | Best | Worst | Reading |
|---|---|---|---|---|---|
| gap_tar_at_global_thr | 0.000 | [0.000, 0.000] | - | - | no spread - every group scored the same |
| ratio_tar_at_global_thr | 1.000 | [1.000, 1.000] | - | - | inconclusive - CI includes 1.0 |
| gap_tar_at_fmr_1pct | 0.000 | [0.000, 0.000] | - | - | no spread - every group scored the same |
| gap_fmr_at_global_thr | 0.037 | [0.003, 0.222] | light | dark | **detected** - CI excludes 0 |
| ratio_fmr_at_global_thr | 0.000 | [0.000, 0.000] | light | dark | **detected** - CI excludes 1.0 (below the 0.80 adverse-impact floor) |
| gap_eer | 0.000 | [0.000, 0.000] | - | - | no spread - every group scored the same |
| gap_tar_calibrated | 0.000 | - | - | - | no interval |


**AdaFace** - largest pairwise effect sizes

| Pair | Cliff's delta | Magnitude | p (Holm) | Caution |
|---|---|---|---|---|
| dark vs medium | -0.507 | large | 0.0119 | - |
| light vs medium | -0.365 | medium | 0.0119 | - |
| dark vs light | -0.125 | negligible | 0.5570 | - |


Permutation test on the deployment TAR gap: observed 0.000, p = 1.0000 (10000 permutations).


> **Read this p-value as underpowered, not as fairness.** 3 of 3 groups sit at a TAR of 1.000, so the metric has hit its ceiling and cannot express a difference. A non-significant permutation test on a saturated metric is an absence of measurable room, not evidence of equal treatment. The FMR columns are the ones with room to vary, and that is where the findings are.


**EdgeFace** - per-group metrics

| Group | n | Genuine | Impostor (within) | FMR | FMR 95% CI | TAR | TAR 95% CI | TAR @ FMR 1% | EER | AUC | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dark | 4 | 12 | 54 | 3.7% (2/54) | [0.5%, 12.7%] | 100.0% (12/12) | [73.5%, 100.0%] | 100.0% | 0.0% | 1.000 |  |
| light | 8 | 24 | 252 | 0.4% (1/252) | [0.0%, 2.2%] | 100.0% (24/24) | [85.8%, 100.0%] | 100.0% | 0.0% | 1.000 |  |
| medium | 38 | 114 | 6327 | 1.2% (77/6327) | [1.0%, 1.5%] | 100.0% (114/114) | [96.8%, 100.0%] | 100.0% | 0.0% | 1.000 |  |


**EdgeFace** - disparity with confidence intervals

| Metric | Value | 95% CI | Best | Worst | Reading |
|---|---|---|---|---|---|
| gap_tar_at_global_thr | 0.000 | [0.000, 0.000] | - | - | no spread - every group scored the same |
| ratio_tar_at_global_thr | 1.000 | [1.000, 1.000] | - | - | inconclusive - CI includes 1.0 |
| gap_tar_at_fmr_1pct | 0.000 | [0.000, 0.000] | - | - | no spread - every group scored the same |
| gap_fmr_at_global_thr | 0.033 | [0.006, 0.222] | light | dark | **detected** - CI excludes 0 |
| ratio_fmr_at_global_thr | 0.107 | [0.000, 0.229] | light | dark | **detected** - CI excludes 1.0 (below the 0.80 adverse-impact floor) |
| gap_eer | 0.000 | [0.000, 0.001] | dark | medium | inconclusive - CI includes 0 |
| gap_tar_calibrated | 0.000 | - | - | - | no interval |


**EdgeFace** - largest pairwise effect sizes

| Pair | Cliff's delta | Magnitude | p (Holm) | Caution |
|---|---|---|---|---|
| dark vs medium | -0.464 | medium | 0.0171 | - |
| light vs medium | -0.453 | medium | 0.0015 | - |
| dark vs light | -0.062 | negligible | 0.7755 | - |


Permutation test on the deployment TAR gap: observed 0.000, p = 1.0000 (10000 permutations).


> **Read this p-value as underpowered, not as fairness.** 3 of 3 groups sit at a TAR of 1.000, so the metric has hit its ceiling and cannot express a difference. A non-significant permutation test on a saturated metric is an absence of measurable room, not evidence of equal treatment. The FMR columns are the ones with room to vary, and that is where the findings are.


## 5. Headline findings

A result is listed here only if its 95% interval excludes the null value. The right-hand columns ask whether the same pattern appears in the other models, because a disparity that exists in one embedder and not the others is a property of that embedder.

| Attribute | Metric | Models flagged | Which models | Worst group | Same group? |
|---|---|---|---|---|---|
| Ethnicity | gap_fmr_at_global_thr | 3 of 3 | ArcFace, AdaFace, EdgeFace | Madheshi; Newar | no |
| Ethnicity | ratio_fmr_at_global_thr | 3 of 3 | ArcFace, AdaFace, EdgeFace | Madheshi; Newar | no |
| Gender | gap_fmr_at_global_thr | 3 of 3 | ArcFace, AdaFace, EdgeFace | Female | yes |
| Gender | ratio_fmr_at_global_thr | 3 of 3 | ArcFace, AdaFace, EdgeFace | Female | yes |
| Age band | gap_fmr_at_global_thr | 3 of 3 | ArcFace, AdaFace, EdgeFace | adult; old; young | no |
| Age band | ratio_fmr_at_global_thr | 3 of 3 | ArcFace, AdaFace, EdgeFace | adult; old; young | no |
| Skin tone | gap_fmr_at_global_thr | 3 of 3 | ArcFace, AdaFace, EdgeFace | dark; medium | no |
| Skin tone | ratio_fmr_at_global_thr | 3 of 3 | ArcFace, AdaFace, EdgeFace | dark; medium | no |

- Gender: **Female** is the worst-performing group on `gap_fmr_at_global_thr` in every model where the interval excludes zero.

## 6. Cross-model agreement

A group difference is only a property of the population if it survives a change of embedder. Kendall's tau compares the ordering of groups by FMR at the global threshold between two models; sign agreement is the fraction of group pairs ordered the same way by both. FMR at the global threshold is used for the ranking because both TAR (1.000) and EER (0.0%) saturate for almost every group at this sample size, which ties the groups and makes rankings on those metrics uninformative.

| Attribute | Model pair | Groups | Kendall tau | p | Sign agreement |
|---|---|---|---|---|---|
| Ethnicity | AdaFace vs ArcFace | 5 | 0.800 | 0.0500 | 0.900 |
| Ethnicity | AdaFace vs EdgeFace | 5 | 0.400 | 0.3272 | 0.700 |
| Ethnicity | ArcFace vs EdgeFace | 5 | 0.600 | 0.1416 | 0.800 |
| Gender | AdaFace vs ArcFace | 2 | - | - | 1.000 |
| Gender | AdaFace vs EdgeFace | 2 | - | - | 1.000 |
| Gender | ArcFace vs EdgeFace | 2 | - | - | 1.000 |
| Age band | AdaFace vs ArcFace | 3 | 0.333 | 0.6015 | 0.667 |
| Age band | AdaFace vs EdgeFace | 3 | -1.000 | 0.1172 | 0.000 |
| Age band | ArcFace vs EdgeFace | 3 | -0.333 | 0.6015 | 0.333 |


## 7. Is the disparity a quality artefact?

The first objection to any demographic false-match disparity is that it is really an image-quality disparity in disguise. This section tests that directly: impostor pairs are scored by the quality of their *worse* image, cut into three quality tertiles, and each group's false match rate is recomputed **inside each tertile**. If the ordering survives within tertiles, quality is not the explanation.

**ArcFace** - gap by quality tertile

| Tertile | Blur range | Impostor pairs | Worst group | Gap | 95% CI | Verdict |
|---|---|---|---|---|---|---|
| 1 | 67-522 | 689 | Tamang_Rai | 2.2% | [0.0%, 4.1%] | survives some tertiles, not all; false matches concentrated in one participant in some strata |
| 2 | 522-923 | 670 | Madheshi | 11.9% | [6.5%, 19.8%] | survives some tertiles, not all; false matches concentrated in one participant in some strata |
| 3 | 923-3413 | 666 | Brahmin | 14.8% | [3.7%, 24.3%] | survives some tertiles, not all; false matches concentrated in one participant in some strata |

**AdaFace** - gap by quality tertile

| Tertile | Blur range | Impostor pairs | Worst group | Gap | 95% CI | Verdict |
|---|---|---|---|---|---|---|
| 1 | 67-522 | 689 | Tamang_Rai | 2.2% | [0.0%, 5.4%] | survives some tertiles, not all; false matches concentrated in one participant in some strata |
| 2 | 522-923 | 670 | Madheshi | 10.6% | [4.4%, 15.3%] | survives some tertiles, not all; false matches concentrated in one participant in some strata |
| 3 | 923-3413 | 666 | Brahmin | 9.7% | [3.4%, 15.8%] | survives some tertiles, not all; false matches concentrated in one participant in some strata |

**EdgeFace** - gap by quality tertile

| Tertile | Blur range | Impostor pairs | Worst group | Gap | 95% CI | Verdict |
|---|---|---|---|---|---|---|
| 1 | 67-522 | 689 | Newar | 3.4% | [0.4%, 6.5%] | survives some tertiles, not all; false matches concentrated in one participant in some strata |
| 2 | 522-923 | 670 | Madheshi | 6.6% | [2.8%, 13.9%] | survives some tertiles, not all; false matches concentrated in one participant in some strata |
| 3 | 923-3413 | 666 | Brahmin | 7.7% | [1.9%, 14.8%] | survives some tertiles, not all; false matches concentrated in one participant in some strata |


**How to read the verdict.** A gap that survives every tertile with the same worst group is evidence that quality does not explain it. A gap that appears in only some tertiles, or whose worst group changes between tertiles, means the disparity is **unstable** - it should be reported as suggestive and the paper should say so. Cells here are small (a handful of participants each), so a single look-alike pair can move a cell; `results/quality_stratified_<model>.csv` records the share of false matches contributed by the single most-affected participant, and a value near 1.0 means that cell is measuring one person rather than a group.


## 8. Cluster-robust model of the group effect

The tables above compare one rate against another. This section asks whether the group coefficient survives once the dependence between pairs is accounted for, because an impostor pair involves two people and is not independent of other pairs sharing either of them. The model is a linear probability model on the 0/1 false-match outcome with **two-way cluster-robust standard errors** (clustered on both participants, Cameron-Gelbach-Miller). Coefficients are risk differences in percentage points.

A linear probability model is used rather than logistic regression because two groups record zero false matches, and a logistic coefficient for a zero-event group does not exist - the likelihood has no finite maximum. Dropping those groups would destroy exactly the comparison being made, so the risk-difference model is used and declared.

**ArcFace** - risk difference vs Brahmin

| Adjustment | Contrast | Risk difference | 95% CI | p |
|---|---|---|---|---|
| unadjusted | group[Chettri] vs Brahmin | -5.7% | [-13.6%, 2.2%] | 0.1604 |
| unadjusted | group[Madheshi] vs Brahmin | 1.0% | [-8.7%, 10.7%] | 0.8415 |
| unadjusted | group[Newar] vs Brahmin | -2.0% | [-11.6%, 7.6%] | 0.6865 |
| unadjusted | group[Tamang_Rai] vs Brahmin | -2.7% | [-11.5%, 6.1%] | 0.5444 |
| quality adjusted | group[Chettri] vs Brahmin | -5.0% | [-11.7%, 1.6%] | 0.1398 |
| quality adjusted | group[Madheshi] vs Brahmin | 1.4% | [-7.4%, 10.2%] | 0.7549 |
| quality adjusted | group[Newar] vs Brahmin | -1.3% | [-9.9%, 7.4%] | 0.7761 |
| quality adjusted | group[Tamang_Rai] vs Brahmin | -1.5% | [-8.9%, 5.8%] | 0.6794 |

Joint Wald test that all group coefficients are zero: chi2 = 11.69, df = 4, p = 0.0198. Clusters: 45 first participants, 45 second.

**AdaFace** - risk difference vs Brahmin

| Adjustment | Contrast | Risk difference | 95% CI | p |
|---|---|---|---|---|
| unadjusted | group[Chettri] vs Brahmin | -3.5% | [-8.8%, 1.9%] | 0.2058 |
| unadjusted | group[Madheshi] vs Brahmin | 2.7% | [-3.0%, 8.4%] | 0.3517 |
| unadjusted | group[Newar] vs Brahmin | -2.5% | [-8.1%, 3.2%] | 0.3913 |
| unadjusted | group[Tamang_Rai] vs Brahmin | -1.2% | [-7.1%, 4.7%] | 0.6816 |
| quality adjusted | group[Chettri] vs Brahmin | -3.1% | [-7.7%, 1.5%] | 0.1903 |
| quality adjusted | group[Madheshi] vs Brahmin | 3.0% | [-2.2%, 8.1%] | 0.2594 |
| quality adjusted | group[Newar] vs Brahmin | -2.1% | [-7.0%, 2.9%] | 0.4165 |
| quality adjusted | group[Tamang_Rai] vs Brahmin | -0.6% | [-5.7%, 4.5%] | 0.8278 |

Joint Wald test that all group coefficients are zero: chi2 = 37.01, df = 4, p = 0.0000. Clusters: 45 first participants, 45 second.

**EdgeFace** - risk difference vs Brahmin

| Adjustment | Contrast | Risk difference | 95% CI | p |
|---|---|---|---|---|
| unadjusted | group[Chettri] vs Brahmin | -3.0% | [-7.5%, 1.6%] | 0.2013 |
| unadjusted | group[Madheshi] vs Brahmin | 0.5% | [-4.9%, 5.9%] | 0.8581 |
| unadjusted | group[Newar] vs Brahmin | 0.7% | [-4.5%, 6.0%] | 0.7836 |
| unadjusted | group[Tamang_Rai] vs Brahmin | -2.2% | [-7.1%, 2.6%] | 0.3694 |
| quality adjusted | group[Chettri] vs Brahmin | -2.8% | [-6.9%, 1.3%] | 0.1787 |
| quality adjusted | group[Madheshi] vs Brahmin | 0.6% | [-4.6%, 5.7%] | 0.8239 |
| quality adjusted | group[Newar] vs Brahmin | 0.9% | [-4.1%, 5.9%] | 0.7248 |
| quality adjusted | group[Tamang_Rai] vs Brahmin | -2.0% | [-6.2%, 2.3%] | 0.3645 |

Joint Wald test that all group coefficients are zero: chi2 = 13.37, df = 4, p = 0.0096. Clusters: 45 first participants, 45 second.


The `quality adjusted` rows add standardised blur as a covariate, so the group coefficient there is the difference that remains after image sharpness is held constant. If the group coefficients barely move between the two rows, quality is not driving them.


## 9. Explainability: occlusion sensitivity

Each facial region was occluded in turn and the genuine-pair similarity re-measured. A larger negative change means the model relies on that region more.

- **ArcFace**: most to least damaging - left_eye (-0.060) > right_eye (-0.052) > nose (-0.038) > mouth (-0.029) > cheeks (-0.018)
- **AdaFace**: most to least damaging - left_eye (-0.074) > right_eye (-0.064) > nose (-0.039) > mouth (-0.028) > cheeks (-0.015)
- **EdgeFace**: most to least damaging - left_eye (-0.083) > right_eye (-0.075) > nose (-0.042) > mouth (-0.036) > cheeks (-0.029)


## 10. What this analysis cannot show

- **Every ethnic group has 10 participants** (balanced design, n = 50 total). Confidence intervals per group remain wide; per-group comparisons should be read as a controlled pilot rather than a population-level estimate.
- **Skin tone is now self-annotated on the Monk Skin Tone Scale (1-10) for all 50 participants** (light 8 / medium 38 / dark 4), and FR18 (skin-tone fairness) has a full section below. A significant false-match-rate gap by skin tone appears in all three models (dark is worst for AdaFace and EdgeFace at ~3.7 pp; medium is worst for ArcFace at ~1.1 pp), while the true-accept gap is 0 everywhere and the permutation test (p = 1.0) is underpowered because every skin-tone group sits at TAR 1.000. The dark group has only 4 participants, so its cells are flagged as having too few impostor pairs; treat that comparison as suggestive. The tones are a coarse self-report - a dermatometric ITA proxy was explored but did not track the self-annotation (Spearman -0.34, p = 0.016, weak), so the analysis uses the self-annotated Monk labels.
- **Age is a three-band self-report** (young / adult / old), not a numeric age, so no age-gradient analysis is possible.
- **One session per participant.** No cross-session or cross-camera claim is supported.
- **Pair counts are not independent** - a participant with five images contributes ten genuine pairs. The bootstrap resamples at the subject level for this reason, but the raw pair counts in the tables overstate the effective sample size.
- **Ethnicity is self-reported and not inferred.** Group sizes reflect who was recruited, not the population.
- **The study is underpowered for TAR.** With a few hundred genuine pairs in total, and most groups already at a TAR of 1.000, a true accept disparity would have to be very large to be detected. The absence of a significant TAR gap is a statement about this sample, not about the models.
- **No metric below a 1% false match rate is reported.** TAR at FMR = 0.1% is omitted because the impostor pair count is roughly an order of magnitude short of what that operating point needs to be estimated stably.
- **The three models are not independent replications.** They were scored on the same images, so their errors are correlated. Cross-model agreement shows a pattern is not a quirk of one architecture; it is not independent confirmation.
- **One device and one session** also makes the absolute numbers optimistic: same-session genuine pairs are easier than the cross-session pairs used in benchmark evaluations.


## 11. Ethics

> **To be completed before submission.** The approval fields below are placeholders. An ethics statement carrying an invented reference number is worse than no statement, so they are left explicitly blank for the author to fill in.

| Item | Value |
|---|---|
| Reviewing body | _TO FILL: institution / ethics committee_ |
| Approval reference | _TO FILL: reference number_ |
| Date of approval | _TO FILL: date_ |
| Consent instrument | _TO FILL: written or verbal, version_ |

**What can be stated about this dataset** - each line should be checked against the actual consent form before it is signed off:

- Participation was voluntary and each participant gave informed consent covering the use of their photographs for academic face-verification research.
- Every demographic label - ethnicity, sex, age band - was **self-reported by the participant**. No attribute was inferred from pixels, and no participant was assigned to a group by the software.
- Ethnic group membership is a self-identification, not an official or legal category.
- Photographs and embeddings are **not published** and are absent from the version-controlled repository. Only aggregate tables are released.
- A participant may withdraw their images on request; withdrawal is actioned by removing their identity from the private mapping and re-running the pipeline.


## 12. Data availability

**The dataset is not available, and that is a deliberate restriction rather than an omission.** It consists of facial photographs and 512-dimensional embeddings of identifiable volunteers. Embeddings are not anonymised data - they can be matched back to a face - so releasing them would defeat the consent under which they were collected. No subset is released either: a small subset of a cohort this size is re-identifiable by anyone who knows the participants.

**What is released**, and what is enough to reproduce every number in this report given the images:

- the full pipeline in `src/`, with fixed seeds and the exact model checkpoints named in `README.md`;
- `metadata/participants.csv` - demographic labels only, no images;
- every result table in `results/`, including the per-pair similarity scores;
- the collection protocol in `DATA_COLLECTION.md`, so the cohort can be re-collected.

**Access for verification.** An examiner or reviewer who needs to check the analysis against the images can be given supervised access to the local dataset under the original consent terms. Requests requiring images to be transferred off-site cannot be granted.


## 13. Where the numbers live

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

*50 participants, 150 usable images. Generated by `src/fairness_report.py`.*
