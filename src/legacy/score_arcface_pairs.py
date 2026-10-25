import csv
from itertools import combinations
from pathlib import Path

import numpy as np


EMBEDDINGS_FILE = Path("results/arcface_embeddings.npz")
MANIFEST_FILE = Path("metadata/eligible_aligned_images.csv")
OUTPUT_FILE = Path("results/arcface_pair_scores.csv")

data = np.load(EMBEDDINGS_FILE)

raw_embeddings = data["embeddings"]
image_names = data["image_names"].astype(str)

# Converts either (34, 512) or (34, 1, 512) into (34, 512).
embeddings = raw_embeddings.reshape(raw_embeddings.shape[0], -1)

if embeddings.shape[1] != 512:
    raise ValueError(
        f"Expected 512-dimensional embeddings, got {embeddings.shape}"
    )

if len(image_names) != len(embeddings):
    raise ValueError(
        "The number of image names does not match the number of embeddings."
    )

with MANIFEST_FILE.open(newline="", encoding="utf-8") as file:
    manifest_rows = list(csv.DictReader(file))

participant_by_image = {
    row["aligned_file"]: row["participant_id"].strip()
    for row in manifest_rows
}

angle_by_image = {
    row["aligned_file"]: row["angle"].strip()
    for row in manifest_rows
}

rows = []

for first_index, second_index in combinations(range(len(image_names)), 2):
    first_image = image_names[first_index]
    second_image = image_names[second_index]

    if first_image not in participant_by_image:
        raise KeyError(f"Missing manifest row for {first_image}")

    if second_image not in participant_by_image:
        raise KeyError(f"Missing manifest row for {second_image}")

    first_participant = participant_by_image[first_image]
    second_participant = participant_by_image[second_image]

    similarity = float(
        np.dot(embeddings[first_index], embeddings[second_index])
    )

    pair_type = (
        "genuine"
        if first_participant == second_participant
        else "impostor"
    )

    rows.append(
        {
            "pair_type": pair_type,
            "first_participant_id": first_participant,
            "second_participant_id": second_participant,
            "first_angle": angle_by_image[first_image],
            "second_angle": angle_by_image[second_image],
            "first_image": first_image,
            "second_image": second_image,
            "cosine_similarity": round(similarity, 6),
        }
    )

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT_FILE.open("w", newline="", encoding="utf-8") as file:
    fieldnames = list(rows[0].keys())
    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

genuine_scores = [
    row["cosine_similarity"]
    for row in rows
    if row["pair_type"] == "genuine"
]

impostor_scores = [
    row["cosine_similarity"]
    for row in rows
    if row["pair_type"] == "impostor"
]

print(f"Embedding array shape: {embeddings.shape}")
print(f"Images compared: {len(image_names)}")
print(f"Total pairs: {len(rows)}")
print(f"Genuine pairs: {len(genuine_scores)}")
print(f"Impostor pairs: {len(impostor_scores)}")
print(f"Saved scores to: {OUTPUT_FILE}")

if genuine_scores:
    print(
        f"Genuine similarity range: "
        f"{min(genuine_scores):.4f} to {max(genuine_scores):.4f}"
    )

if impostor_scores:
    print(
        f"Impostor similarity range: "
        f"{min(impostor_scores):.4f} to {max(impostor_scores):.4f}"
    )