import cv2
import sys
from pathlib import Path
sys.path.append('helmet_app')
from core import reid

ev_dir = Path('helmet_app/data/evidence/c17662daca85')
snaps = sorted(list(ev_dir.glob("sub_1_snap_*.jpg")))
print(f"Found {len(snaps)} snaps:")
for p in snaps:
    print(f" - {p.name}")

crops = []
for p in snaps:
    img = cv2.imread(str(p))
    feat = reid.extract_feature(img)
    crops.append((p.name, feat))

for i in range(len(crops)):
    for j in range(i+1, len(crops)):
        sim = reid.compute_similarity(crops[i][1], crops[j][1])
        print(f"Sim({crops[i][0]} <-> {crops[j][0]}) = {sim:.4f}")
