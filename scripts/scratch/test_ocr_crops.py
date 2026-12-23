import sys
from pathlib import Path
sys.path.insert(0, str(Path("helmet_app").resolve()))
import cv2
from core import ocr

p_crops = list(Path('helmet_app/data/evidence').glob('**/*plate*.jpg'))
print(f'Found {len(p_crops)} plate crops:')
for p in p_crops:
    img = cv2.imread(str(p))
    if img is not None:
        t, c = ocr.read_plate(img)
        print(f'{p.name} ({img.shape}): text="{t}", conf={c:.2f}')
