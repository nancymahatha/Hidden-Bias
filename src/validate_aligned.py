from collections import Counter
from pathlib import Path

import cv2


ALIGNED_ROOT = Path("data/processed/retinaface_aligned")

image_paths = sorted(ALIGNED_ROOT.glob("*.jpg"))
sizes = Counter()

for image_path in image_paths:
    image = cv2.imread(str(image_path))

    if image is None:
        sizes["unreadable"] += 1
        continue

    height, width = image.shape[:2]
    sizes[f"{width}x{height}"] += 1

print(f"Aligned files found: {len(image_paths)}")

for size, count in sorted(sizes.items()):
    print(f"- {size}: {count}")