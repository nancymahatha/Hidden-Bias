import csv
from pathlib import Path

import cv2
import numpy as np
from insightface.model_zoo import get_model


MANIFEST_FILE = Path("metadata/eligible_aligned_images.csv")
IMAGE_ROOT = Path("data/processed/retinaface_aligned")
OUTPUT_FILE = Path("results/arcface_embeddings.npz")

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

model_path = Path.home() / ".insightface" / "models" / "buffalo_l" / "w600k_r50.onnx"

model = get_model(str(model_path))
model.prepare(ctx_id=-1)

with MANIFEST_FILE.open(newline="", encoding="utf-8") as file:
    rows = list(csv.DictReader(file))

participant_ids = []
angles = []
image_names = []
embeddings = []

for row in rows:
    image_path = IMAGE_ROOT / row["aligned_file"]
    image = cv2.imread(str(image_path))

    if image is None:
        print(f"Skipping unreadable image: {row['aligned_file']}")
        continue

    embedding = model.get_feat(image).reshape(-1)
    embedding = embedding / np.linalg.norm(embedding)

    participant_ids.append(row["participant_id"])
    angles.append(row["angle"])
    image_names.append(row["aligned_file"])
    embeddings.append(embedding.astype(np.float32))

np.savez(
    OUTPUT_FILE,
    participant_ids=np.array(participant_ids),
    angles=np.array(angles),
    image_names=np.array(image_names),
    embeddings=np.stack(embeddings),
)

print(f"Embeddings created: {len(embeddings)}")
print(f"Embedding shape: {np.stack(embeddings).shape}")
print(f"Saved to: {OUTPUT_FILE}")