import cv2
from pathlib import Path

img_path = Path("helmet_app/data/evidence/ade7882eb810/sub_1_best.jpg")
if img_path.exists():
    img = cv2.imread(str(img_path))
    print("Found sub_1_best.jpg in ade7882eb810, size:", img.shape)
else:
    print("Not found:", img_path)

img_path2 = Path("helmet_app/data/evidence/fed1e0ad7736/sub_1_best.jpg")
if img_path2.exists():
    img2 = cv2.imread(str(img_path2))
    print("Found sub_1_best.jpg in fed1e0ad7736, size:", img2.shape)
else:
    print("Not found:", img_path2)
