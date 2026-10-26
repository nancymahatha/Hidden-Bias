"""Shared verification metric helpers (FMR, FNMR, TAR, EER, AUC).

Used by the evaluation and bootstrap scripts so that every model is scored with
exactly the same protocol.
"""

from pathlib import Path

import numpy as np
from scipy import stats as scipy_stats

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"


def clopper_pearson(successes: int, trials: int, alpha: float = 0.05):
    """Exact (Clopper-Pearson) interval for a binomial proportion.

    The normal approximation is unusable at the sample sizes this audit runs at:
    several groups record 0 false matches out of ~3,500 impostor comparisons,
    where the Wald interval collapses to a zero-width point at 0 and reports
    impossible certainty - precisely where the between-group comparison is being
    made. The exact interval gives an honest upper bound instead.
    """
    if trials <= 0:
        return float("nan"), float("nan")
    successes = int(successes)
    trials = int(trials)
    if successes <= 0:
        low = 0.0
    else:
        low = float(scipy_stats.beta.ppf(alpha / 2.0, successes, trials - successes + 1))
    if successes >= trials:
        high = 1.0
    else:
        high = float(scipy_stats.beta.ppf(1.0 - alpha / 2.0, successes + 1, trials - successes))
    return low, high


def load_pair_scores(model: str):
    """Return (genuine_scores, impostor_scores) as float arrays for a model."""
    import csv

    scores_file = RESULTS_DIR / f"{model}_pair_scores.csv"
    if not scores_file.exists():
        raise FileNotFoundError(
            f"Missing {scores_file}. Run src/score_pairs.py --model {model} first."
        )

    genuine = []
    impostor = []
    with scores_file.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            score = float(row["cosine_similarity"])
            if row["pair_type"] == "genuine":
                genuine.append(score)
            elif row["pair_type"] == "impostor":
                impostor.append(score)

    return np.asarray(genuine, dtype=np.float32), np.asarray(
        impostor, dtype=np.float32
    )


def eer(genuine: np.ndarray, impostor: np.ndarray):
    """Equal Error Rate and the threshold where FMR ~= FNMR.

    Vectorised (via ``searchsorted``) so it is fast enough to call thousands of
    times inside the bootstrap loop.
    """
    thresholds = np.unique(np.concatenate([genuine, impostor]))
    impostor_sorted = np.sort(impostor)
    genuine_sorted = np.sort(genuine)

    fmr = (len(impostor) - np.searchsorted(impostor_sorted, thresholds, "left")) / len(
        impostor
    )
    fnmr = np.searchsorted(genuine_sorted, thresholds, "left") / len(genuine)

    differences = np.abs(fmr - fnmr)
    best = int(np.argmin(differences))

    return {
        "threshold": float(thresholds[best]),
        "fmr": float(fmr[best]),
        "fnmr": float(fnmr[best]),
        "tar": float(1.0 - fnmr[best]),
        "difference": float(differences[best]),
    }


def tar_at_fmr(genuine: np.ndarray, impostor: np.ndarray, target_fmr: float):
    """True Acceptance Rate at a fixed False Match Rate."""
    threshold = float(np.quantile(impostor, 1.0 - target_fmr))
    return float(np.mean(genuine >= threshold)), threshold


def roc_auc(genuine: np.ndarray, impostor: np.ndarray) -> float:
    from sklearn.metrics import auc, roc_curve

    scores = np.concatenate([genuine, impostor])
    labels = np.concatenate(
        [np.ones(len(genuine), dtype=np.int32), np.zeros(len(impostor), dtype=np.int32)]
    )
    fpr, tpr, _ = roc_curve(labels, scores)
    return float(auc(fpr, tpr))


def summarise(genuine: np.ndarray, impostor: np.ndarray) -> dict:
    """Compact metric bundle for a single (genuine, impostor) score pair."""
    eer_stats = eer(genuine, impostor)
    tar_1, _ = tar_at_fmr(genuine, impostor, 0.01)
    # No TAR @ FMR=0.1% is produced. At ~10,000 impostor pairs that operating
    # point is set by about ten pairs, so the estimate swings several points
    # between resamples and cannot support a claim. Only FMR >= 1% is reported.
    return {
        "genuine_pairs": int(len(genuine)),
        "impostor_pairs": int(len(impostor)),
        "eer": eer_stats["fmr"] / 2.0 + eer_stats["fnmr"] / 2.0,
        "eer_threshold": eer_stats["threshold"],
        "fmr_at_eer": eer_stats["fmr"],
        "fnmr_at_eer": eer_stats["fnmr"],
        "tar_at_fmr_1pct": tar_1,
        "roc_auc": roc_auc(genuine, impostor),
        "genuine_mean": float(np.mean(genuine)),
        "impostor_mean": float(np.mean(impostor)),
        "genuine_min": float(np.min(genuine)),
        "genuine_max": float(np.max(genuine)),
        "impostor_min": float(np.min(impostor)),
        "impostor_max": float(np.max(impostor)),
    }
