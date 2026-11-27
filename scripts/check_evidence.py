import cv2
import json
from pathlib import Path

# Check evidence images in ade7882eb810 and fed1e0ad7736
ev_dir = Path("helmet_app/data/evidence")
for aid in ["ade7882eb810", "fed1e0ad7736"]:
    aid_dir = ev_dir / aid
    if aid_dir.exists():
        print(f"=== Files in {aid} ===")
        for f in sorted(aid_dir.glob("*.jpg")):
            img = cv2.imread(str(f))
            h, w = img.shape[:2] if img is not None else (0, 0)
            print(f"  {f.name}: {w}x{h}")
