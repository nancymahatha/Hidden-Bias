from collections import Counter
from pathlib import Path

import cv2


DATA_ROOT = Path("data/raw/extracted")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

image_paths = [
    path
    for path in DATA_ROOT.rglob("*")
    if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
]

detected_count = 0
not_detected_count = 0
detections_by_folder = Counter()
not_detected_by_folder = Counter()

for image_path in image_paths:
    image = cv2.imread(str(image_path))

    if image is None:
        not_detected_count += 1
        not_detected_by_folder[image_path.parent.name] += 1
        continue

    grayscale_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    faces = face_detector.detectMultiScale(
        grayscale_image,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(60, 60),
    )

    if len(faces) > 0:
        detected_count += 1
        detections_by_folder[image_path.parent.name] += 1
    else:
        not_detected_count += 1
        not_detected_by_folder[image_path.parent.name] += 1


print(f"Total images checked: {len(image_paths)}")
print(f"Images with a detected face: {detected_count}")
print(f"Images without a detected face: {not_detected_count}")
print()
print("Detected faces by collection folder:")

for folder_name, count in sorted(detections_by_folder.items()):
    print(f"- {folder_name}: {count}")

print()
print("Images without detected faces by collection folder:")

for folder_name, count in sorted(not_detected_by_folder.items()):
    print(f"- {folder_name}: {count}")