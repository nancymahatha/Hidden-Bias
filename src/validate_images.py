from pathlib import Path
from collections import Counter

from PIL import Image


DATA_ROOT = Path("data/raw/extracted")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

image_paths = [
    path
    for path in DATA_ROOT.rglob("*")
    if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
]

valid_count = 0
invalid_count = 0
angle_counts = Counter()

for image_path in image_paths:
    try:
        with Image.open(image_path) as image:
            image.verify()

        valid_count += 1
        angle_counts[image_path.parent.name] += 1

    except Exception:
        invalid_count += 1

print(f"Total images found: {len(image_paths)}")
print(f"Valid images: {valid_count}")
print(f"Invalid images: {invalid_count}")
print()
print("Images by collection folder:")

for angle, count in sorted(angle_counts.items()):
    print(f"- {angle}: {count}")