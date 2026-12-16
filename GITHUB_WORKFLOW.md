# GitHub workflow for this project

This file explains how to finish publishing the work and how to make the
repository look professional to a reviewer or evaluator.

## 1. Push the work (do this first)

The local branch has 15 commits that GitHub does not have yet. The working tree
is clean, and all files that embed identifiable faces are ignored.

In your own authenticated PowerShell:

```powershell
cd C:\Users\nancy\Desktop\fusemachine
git fetch origin
git status -sb
git push origin main
```

After the push, `git status -sb` should say `## main...origin/main` with no
"ahead" number.

## 2. Why the history has 25 commits

The project started with 10 commits. This round added 15 small, single-purpose
commits instead of one large one. Each commit changes one thing:

| Area | Commits |
|---|---|
| Privacy and hygiene | harden gitignore; stop tracking face-embedding heatmaps |
| Documentation | update README and code guide; regenerate fairness report |
| Figures | refresh four result figures; correct ethnicity chart title |
| Engines | fairness report engine; cross-model engine; figure generator |
| Presentation | demo dashboard builder; dataset viewer builder; deck builder |
| Journal work | metrics script; three result tables |
| Metadata | anonymized roster and tone labels; refreshed public CSVs |

Small commits are considered good practice because a reviewer can see what
changed and why. Never use `git add .` blindly in this project: it would stage
reports that contain participant faces.

## 3. Open three issues

Open the repository on GitHub, click **Issues**, then **New issue** for each
of these. Paste the text below. This shows that the research questions were
tracked as work items.

### Issue 1

Title: `Quantify ethnicity false-match disparity across three pretrained models`

Body:
```
Goal: measure whether false-match rate differs across the five Nepali ethnic
groups in ArcFace, AdaFace and EdgeFace.

Done:
- 50 participants, 150 aligned crops, 405 within-group impostor pairs per group
- Exact Clopper-Pearson intervals per group
- Participant-level bootstrap of the worst-to-best gap in all three models
- Two-way cluster-robust test for joint group effect

Finding: the gap is real in all three models. Madheshi is worst in ArcFace and
AdaFace. EdgeFace has a near-tie between Newar and Madheshi.
```

### Issue 2

Title: `Determine whether skin-tone disparity is robust to measurement method`

Body:
```
Goal: test skin-tone fairness using self-annotated Monk labels.

Done:
- Self-annotated Monk scale for all 50 participants
- Compared with pixel-measured ITA; the two did not agree
- Reported tone groups: light 8, medium 38, dark 4

Finding: dark tone shows elevated FMR in AdaFace and EdgeFace, but only four
people and 54 pairs. Reported as suggestive only.
```

### Issue 3

Title: `Compare causal XAI evidence with gradient-based attention`

Body:
```
Goal: check whether visual attention explains the fairness gap.

Done:
- Occlusion sensitivity over eyes, nose, mouth and cheeks on 150 genuine pairs
- Grad-CAM over all 150 photos for all three models, 450 heatmaps, zero blank

Finding: eyes are the most causally important region in all models. Grad-CAM
attention differs by architecture but does not track the FMR gaps, so it is
reported as descriptive only.
```

## 4. Pull requests and review

A pull request needs a branch. For a solo project with all work on `main`, PRs
are optional; a clean commit history plus issues is enough.

If a supervisor or teammate can review, use this flow for any future change:

```powershell
git checkout -b docs/final-polish
# make changes
git add -A
git commit -m "Describe the single change"
git push -u origin docs/final-polish
```

Then open **Pull requests → New pull request** on GitHub, choose
`docs/final-polish` into `main`, and paste:

```
Summary
- Describe the change in one or two sentences.

Evidence
- Which result CSV or script supports the change?

Checklist
- [ ] No participant faces or names added
- [ ] Results regenerate from src/
- [ ] FAIRNESS_REPORT.md regenerated if numbers changed
```

Assign the reviewer, then merge after they approve.

## 5. Privacy rule to remember

Never push `data/`, `models/`, `metadata/private/`, raw `metadata/*.csv`,
`results/*.npz`, or any HTML/PNG that embeds participant photos. The
`.gitignore` file lists the exact paths. Rebuild those files locally from the
scripts in `src/` when needed.
