import cv2
from pathlib import Path
import sys
sys.path.append('helmet_app')
from core import reid

ev_dir = Path('helmet_app/data/evidence/9f88d80f932d')
snaps = sorted(list(ev_dir.glob("sub_1_snap_*.jpg")))
print(f"Found {len(snaps)} snapshots for sub 1:")

feats = []
for p in snaps:
    img = cv2.imread(str(p))
    feat = reid.extract_feature(img)
    feats.append((p.name, feat))

for i in range(len(feats)):
    for j in range(i + 1, len(feats)):
        sim = reid.compute_similarity(feats[i][1], feats[j][1])
        print(f"Similarity between {feats[i][0]} and {feats[j][0]}: {sim:.4f}")
