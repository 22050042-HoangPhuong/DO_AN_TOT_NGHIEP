import sys
from pathlib import Path
sys.path.insert(0, str(Path("helmet_app").resolve()))
import cv2
from rapidocr_onnxruntime import RapidOCR

r = RapidOCR()
p_crops = list(Path('helmet_app/data/evidence').glob('**/*plate*.jpg'))
for p in p_crops:
    img = cv2.imread(str(p))
    if img is not None:
        res, elapse = r(img)
        print(f"{p.name} ({img.shape}): {res}")
