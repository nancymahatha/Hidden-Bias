"""Quantify the impact of ONE duplicated photograph on the fairness results.

P045's 3-4 Right and P046's 3-4 Right are the SAME photograph
(NCC = 0.959 on the aligned crops). They were filed under two different
participant IDs, so the pipeline treats 9 impostor pairs as genuine
comparisons between two people.

This script re-runs the fairness numbers under three conditions:
  A. as-is (the current results)
  B. the P045/P046 impostor pairs removed
  C. P046's entire record removed

It uses the SAME definition as the pipeline: FMR is computed over
within-group impostor pairs only.
"""
import csv
import collections
import numpy as np

meta = {r["participant_id"]: r for r in csv.DictReader(open("metadata/participants.csv"))}
ETH = ["Chettri", "Brahmin", "Madheshi", "Newar", "Tamang_Rai"]
LABEL = {"arcface": "ArcFace", "adaface": "AdaFace", "edgeface": "EdgeFace"}
DUP_A, DUP_B = "P045", "P046"


def load(model):
    thr = float(list(csv.DictReader(
        open(f"results/fairness_{model}_ethnicity_groups.csv")))[0]["global_threshold"])
    return list(csv.DictReader(open(f"results/{model}_pair_scores.csv"))), thr


def analyse(rows, thr, exclude_dup=False, drop=()):
    """FMR per ethnicity over within-group impostor pairs; TAR over genuine."""
    imp = collections.defaultdict(list)
    gen = collections.defaultdict(list)
    for r in rows:
        a, b = r["first_participant_id"], r["second_participant_id"]
        if a in drop or b in drop:
            continue
        ea, eb = meta[a]["ethnicity"], meta[b]["ethnicity"]
        s = float(r["cosine_similarity"])
        if r["pair_type"] == "genuine":
            gen[ea].append(s)
        else:
            if exclude_dup and {a, b} == {DUP_A, DUP_B}:
                continue
            if ea == eb:            # within-group impostor pair
                imp[ea].append(s >= thr)
    fmr = {e: (100 * np.mean(imp[e]) if imp[e] else float("nan")) for e in ETH}
    nfm = {e: int(np.sum(imp[e])) if imp[e] else 0 for e in ETH}
    npairs = {e: len(imp[e]) for e in ETH}
    return fmr, nfm, npairs


summary_rows = []
for model in ["arcface", "adaface", "edgeface"]:
    rows, thr = load(model)

    base_fmr, base_nfm, base_n = analyse(rows, thr)
    ex_fmr, ex_nfm, _ = analyse(rows, thr, exclude_dup=True)
    dr_fmr, dr_nfm, _ = analyse(rows, thr, drop=(DUP_B,))

    print("=" * 96)
    print(f"{LABEL[model]}   (global threshold {thr:.4f}, within-group impostor pairs)")
    print("-" * 96)
    print(f'{"group":<12}{"nPairs":>8}{"FMR% A: as-is":>16}{"nFM":>5}'
          f'{"FMR% B: -dupPair":>17}{"nFM":>5}{"FMR% C: -P046":>15}{"nFM":>5}')
    for e in ETH:
        print(f'{e:<12}{base_n[e]:8d}{base_fmr[e]:16.2f}{base_nfm[e]:5d}'
              f'{ex_fmr[e]:17.2f}{ex_nfm[e]:5d}{dr_fmr[e]:15.2f}{dr_nfm[e]:5d}')
    gap_a = max(base_fmr.values()) - min(base_fmr.values())
    gap_b = max(ex_fmr.values()) - min(ex_fmr.values())
    gap_c = max(dr_fmr.values()) - min(dr_fmr.values())
    print(f'{"GAP":<12}{"":8}{gap_a:16.2f}{"":5}{gap_b:17.2f}{"":5}{gap_c:15.2f}')
    worst_a = max(base_fmr, key=base_fmr.get)
    worst_b = max(ex_fmr, key=ex_fmr.get)
    worst_c = max(dr_fmr, key=dr_fmr.get)
    print(f'  worst group:  as-is {worst_a}   |   without the duplicate {worst_b}   |   without P046 {worst_c}')
    share = 100 * (base_nfm["Tamang_Rai"] - ex_nfm["Tamang_Rai"]) / base_nfm["Tamang_Rai"]
    print(f'  Tamang_Rai FMR: {base_fmr["Tamang_Rai"]:.2f}% -> {ex_fmr["Tamang_Rai"]:.2f}% '
          f'({share:.0f}% of its false matches were the duplicated photo)')
    print()
    summary_rows.append((model, base_fmr, ex_fmr, base_nfm, ex_nfm, gap_a, gap_b,
                         worst_a, worst_b, base_n["Tamang_Rai"], ex_nfm["Tamang_Rai"]))

print("=" * 96)
print("SUMMARY — does the headline ethnic FMR gap survive removing one duplicated photo?")
print("-" * 96)
print(f'{"model":<10}{"gap as-is":>12}{"gap -dup":>12}{"change":>10}   {"worst as-is":<13}{"worst -dup":<13}')
for model, bf, ef, bn, en, ga, gb, wa, wb, ntr, etr in summary_rows:
    print(f'{LABEL[model]:<10}{ga:12.2f}{gb:12.2f}{gb-ga:+10.2f}   {wa:<13}{wb:<13}')
print()
print("The GAP is computed on within-group impostor pairs, so removing the P045/P046")
print("pairs only changes Tamang_Rai's cell. Every other group is untouched.")
