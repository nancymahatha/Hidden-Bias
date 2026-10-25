"""Generate face embeddings for the eligible aligned images.

Generalises the original ArcFace-only script so that ArcFace, AdaFace and
EdgeFace all run through the identical manifest and preprocessing contract.

Usage:
    python src/extract_embeddings.py --model arcface
    python src/extract_embeddings.py --model adaface
    python src/extract_embeddings.py --model edgeface
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from model_zoo import AVAILABLE_MODELS, load_embedder

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_FILE = PROJECT_ROOT / "metadata" / "eligible_aligned_images.csv"
IMAGE_ROOT = PROJECT_ROOT / "data" / "processed" / "retinaface_aligned"
RESULTS_DIR = PROJECT_ROOT / "results"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=AVAILABLE_MODELS)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output_file = RESULTS_DIR / f"{args.model}_embeddings.npz"

    with MANIFEST_FILE.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    images = []
    participant_ids = []
    angles = []
    image_names = []

    for row in rows:
        image_path = IMAGE_ROOT / row["aligned_file"]
        image = cv2.imread(str(image_path))

        if image is None:
            print(f"Skipping unreadable image: {row['aligned_file']}")
            continue

        images.append(image)
        participant_ids.append(row["participant_id"])
        angles.append(row["angle"])
        image_names.append(row["aligned_file"])

    embedder = load_embedder(args.model)
    embeddings = embedder.embed(images)

    np.savez(
        output_file,
        participant_ids=np.array(participant_ids),
        angles=np.array(angles),
        image_names=np.array(image_names),
        embeddings=embeddings.astype(np.float32),
    )

    print(f"Model: {args.model}")
    print(f"Embeddings created: {len(embeddings)}")
    print(f"Embedding shape: {embeddings.shape}")
    print(f"Saved to: {output_file}")


if __name__ == "__main__":
    main()
