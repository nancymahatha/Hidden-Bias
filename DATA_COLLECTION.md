# Collecting and annotating the data

A one-page procedure. Follow it in order and the pipeline will accept the data
without manual repair.

Two things have to be true for a participant to count: **the photos exist and are
detectable**, and **the labels exist and are self-reported**. Nothing else.

---

## Part 0 — before the first session (30 minutes, once)

1. **Assign the IDs.** P001–P049 are taken. Start new participants at **P050**.
   Write the ID on a slip and hand it to the participant, or keep a paper list.
   The ID is what ties photos to labels, so it has to be decided *before* the
   camera comes out.
2. **Print the consent form.** One per participant. If consent is not recorded,
   the row is excluded from the analysis — that is enforced in code, not a
   suggestion.
3. **Test one shot.** Take a Front photo, drop it in `data/raw/extracted/Front/`,
   run `python src/check_collection.py` and confirm the ID shows up. Two minutes
   now saves a reshoot later.

---

## Part 1 — the session (about 3 minutes per person)

Four shots. Three are required, one is optional.

| Shot | How to take it | Required? |
|---|---|---|
| **Front** | Face the camera square on. Neutral expression, mouth closed, eyes open. | Yes |
| **3-4 Left** | Turn the head about 30–45° to the participant's left. Shoulders stay still. | Yes |
| **3-4 Right** | Same turn, other direction. | Yes |
| **From Top** | Camera above forehead height, tilted down ~30°. Chin level. | No — optional |

**Why the fourth one is optional.** It is the only shot that produces genuinely
hard matches. With the three required angles alone, every model in this study
scores perfectly (AUC 1.000, EER 0.00%) and there is no error left to compare
across groups — which is the entire point of the study. So: take it when you can,
do not force it, and do not be surprised when it fails.

In the pilot, 3 of 9 From Top shots survived detection. The other six were
rejected for low confidence, no face, or two faces in frame. That is expected.

### Capture rules

- **Back camera, no beauty filter, no portrait-mode blur.** Those modes alter the
  face and quietly invalidate the comparison.
- **Even light on the face.** No window directly behind the head, no single hard
  lamp on one side.
- **Plain background** if possible. A busy background does not break anything,
  but it makes the crop harder to inspect by eye.
- **50–70 cm away.** Closer than that and the nose distorts; further and the face
  gets small.
- **One person in frame.** The detector rejects any image with two faces — one
  pilot shot was lost this way.
- **Hair off the forehead and eyes.** No sunglasses, no mask, no cap brim.
- **Two shots per angle if you can.** Keep the sharper one, delete the other.
- **Same glasses on or off for everyone.** Pick one and note it in `notes`.

---

## Part 2 — naming and filing

The filename carries the identity and the angle. Get this right and everything
downstream is automatic.

**Layout B — one folder per ethnic group (recommended for the 50-person batch)**

```
data/raw/extracted/Newar/P043_front.jpg
data/raw/extracted/Newar/P043_left.jpg
data/raw/extracted/Newar/P043_right.jpg
data/raw/extracted/Newar/P043_top.jpg
data/raw/extracted/Tamang_Rai/P044_front.jpg
```

The folder gives the ethnicity, the filename gives the ID and the angle. This is
the least typing and the fewest folders.

**Layout C — group folder, then angle folder**

```
data/raw/extracted/Newar/Front/P043.jpg
data/raw/extracted/Newar/3-4 Left/P043.jpg
```

**Layout A — angle folder only (the original Google Drive export)**

```
data/raw/extracted/Front/IMG_2026... - Sita Sharma.jpg
```

**If your files still carry names**

```
data/raw/extracted/Newar/Kiran Basnet_front.jpg
data/raw/extracted/Newar/Kiran Basnet_left.jpg
data/raw/extracted/Newar/Kiran Basnet_right.jpg
```

You do **not** need to rename these by hand. The tooling does it in two steps:

```bash
python src/build_roster.py          # one ordered roster; mints the next free IDs
python src/materialise_dataset.py   # copies to P043_left.jpg etc., moves originals to data/_source/
```

`build_roster.py` understands `front / straight / sfront`, `left / ledt`, `right`,
`top / fromtop`, and tolerates an angle word in the middle of a name
(`brahmin adult front male.jpeg`). It assigns the next free IDs continuing after
P042, and flags only two things: a filename naming two angles at once, and a
person missing Front, Left or Right. A repeated angle is reported as a bonus, not
an error.

`materialise_dataset.py` copies each file to `P###_<angle>.jpg`, verifies the count,
then moves the originals to `data/_source/`. It writes the only name → ID record
to `metadata/private/id_map.csv`. That file is gitignored and must never be
committed or shared — it re-links every de-identified photo to a real person.

The preview also flags any name that has two images at the same angle. That is
either two different people sharing a name or one person submitting twice, and
it cannot be resolved automatically. Check the cross-pair similarities before
merging two same-named people into one ID: in the pilot, two same-name pairs
scored 0.12 and 0.17 (impostor-like), which proved they were different people.

Rules that apply to all three:

- **The filename starts with the participant ID.** `P043_front.jpg` is read as
  participant P043. This is why the ID is assigned before the session.
- **The angle is a folder name or the first word after the ID.** `front`,
  `left`, `right`, `top` are understood, as are the folder names `Front`,
  `3-4 Left`, `3-4 Right`, `From Top`.
- **Never reuse an ID.** Two different people under one ID silently become one
  identity, and the pairs between them get scored as a match.
- **The ethnicity folder is a record, not a guess.** Name it after what the
  participant said. It is pre-filled into the annotator for you, but check it.
- **IDs are positional.** Deleting a participant renumbers everyone after them.
  Every join downstream is therefore on **filenames**, never on IDs — so a
  renumbering cannot corrupt the analysis.

---

## Part 3 — annotate in the browser

Build the annotator and open it:

```bash
python src/build_annotation_html.py     # writes ANNOTATE.html
```

Open `ANNOTATE.html` in any browser. It is a single self-contained file — every photo is
embedded as a thumbnail, so it works offline, from a USB stick, or on a different machine.

For each person you get:

- a **thumbnail strip** of their photos, with the angle pre-filled from the filename
- four dropdowns: **ethnicity**, **sex**, **age band**, and an optional **Monk skin tone**
- a **per-photo angle dropdown** pre-filled from the filename, with an **Exclude** option
  for a photo that should not be used
- an **auto-numbered unique label** — `newar young girl 1`, then `newar young girl 2` —
  so two different people in the same category never collapse into one row

Everything autosaves to browser storage as you type. Press **Export** at the end to download
`annotation.csv`, then import it:

```bash
python src/import_annotation.py --csv annotation.csv
```

That writes `metadata/participants.csv` (the file the fairness analysis needs) plus
`metadata/private/photo_angles.csv`, which records your angle corrections per photo.

**Why the labels are auto-numbered.** The analysis needs to know that `newar young girl 1`
and `newar young girl 2` are two different people. If both were just "newar young girl", the
pairs between them would be scored as genuine matches and the false match rate would collapse.
The number in the label is what keeps them distinct.

**Ethnicity must be self-reported.** The requirement forbids inference. The annotator offers
Newar, Madheshi, Brahmin, Chettri and Tamang_Rai. If a participant identifies with a group
outside those five, do not force them into the nearest category — leave the row out and note it.

**Age band.** Pick one of three: `young`, `adult`, `old`. If you type a numeric age instead,
the band is derived: under 25 → `young`, under 55 → `adult`, otherwise `old`. Those cutoffs are
an assumption, not a published standard, so prefer recording the band directly.

**Correcting an angle.** If the filename says `left` but the photo is actually a right-profile,
change it in the per-photo dropdown. The correction is stored and used as the label; it does
not rename the file. Angle is a label only — it never decides which pairs get compared — so a
corrected angle cannot change any metric.

### Skin tone — collected from now on

The annotation page now has a **Monk skin tone** dropdown (1–10, plus *not recorded*). The
cohort collected before the field existed has no values, which is why FR18 is still reported as
BLOCKED for the current data — but it is now one pass of annotation away from being unblocked,
not a missing feature.

**Monk is recorded from what the participant says about themselves.** It is never judged from
the photograph by the annotator, for the same reason ethnicity is not: the requirement forbids
inferring demographic attributes, and a judgement made by looking at a face is exactly that. If
a participant would rather not answer, leave it as *not recorded* rather than guessing — a blank
is honest, a guess is data contamination that nobody can later detect.

The dropdown is deliberately **optional**: it does not gate the "done" state on a card. A
required field would mark all 48 existing participants incomplete and invite the annotator to
fill them in from the photos.

| You record | Group used |
|---|---|
| Monk 1, 2, 3 | `light` |
| Monk 4, 5, 6 | `medium` |
| Monk 7, 8, 9, 10 | `dark` |
| Fitzpatrick I, II | `light` |
| Fitzpatrick III, IV | `medium` |
| Fitzpatrick V, VI | `dark` |

Fill **one** instrument, not both. If both are filled, **Monk wins** — ten levels against
Fitzpatrick's six, and the extra resolution sits at the darker end where Fitzpatrick flattens.
If the two disagree, the validation report flags the row rather than resolving it silently.

Monk is the better choice for this study: Fitzpatrick was designed to describe sunburn
response and compresses darker tones into V–VI, which is exactly the range that matters here.
Show the participant a printed Monk chart in neutral daylight, once, and have the same person
administer it to everyone.

**How much work is it.** One pass over 48 participants in `ANNOTATE.html`, then
`python src/import_annotation.py --csv annotation.csv`. Note that a full import re-derives
`skin_tone_category` for every row, so run it before the final pipeline run, not after.

---

## Part 4 — run the checks

```bash
python src/check_collection.py                    # are the photos complete and sane?
python src/import_annotation.py --csv annotation.csv   # writes metadata/participants.csv
python src/validate_metadata.py                   # are the labels valid and complete?
```

The first tells you whether the images are usable. The second converts your annotation export
into the participant table. The third validates the labels against the schema and names any row
that will be rejected.

Then:

```bash
bash run_all.sh
```

---

## What "good" looks like

| Check | Target | Current |
|---|---|---|
| Participants | ~10 per ethnic group, 50 total | 42 |
| Required angles per participant | 3 of 3 | met |
| From Top per participant | optional, 1 in 3 is normal | 21 of 42 |
| Images passing detection | 90%+ of the required three | 141 of 161 (88%) |
| Images passing quality control | 100% of detected | met |
| Group balance | roughly equal; note any imbalance in the report | Brahmin 11 / Chettri 10 / Madheshi 10 / Newar 9 / Tamang_Rai 2 |

If a participant is missing a required angle, `check_collection.py` names them.
Fix those before running the analysis, not after.
