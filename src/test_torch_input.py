import csv
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms


MANIFEST_FILE = Path("metadata/eligible_aligned_images.csv")
IMAGE_ROOT = Path("data/processed/retinaface_aligned")

transform = transforms.Compose(
    [
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.5, 0.5, 0.5],
            std=[0.5, 0.5, 0.5],
        ),
    ]
)

with MANIFEST_FILE.open(newline="", encoding="utf-8") as file:
    rows = list(csv.DictReader(file))

tensors = []

for row in rows:
    image_path = IMAGE_ROOT / row["aligned_file"]
    image = Image.open(image_path).convert("RGB")
    tensors.append(transform(image))

batch = torch.stack(tensors)

print(f"Images loaded: {len(tensors)}")
print(f"Tensor shape: {tuple(batch.shape)}")
print(f"Tensor dtype: {batch.dtype}")
print(f"Minimum value: {batch.min().item():.3f}")
print(f"Maximum value: {batch.max().item():.3f}")