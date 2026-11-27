import sys
from pathlib import Path
sys.path.insert(0, str(Path("helmet_app").resolve()))
import cv2
from core.pipeline import Analyzer

cap = cv2.VideoCapture("helmet_app/data/videos/4fef8817cda0.mp4")
fps = cap.get(cv2.CAP_PROP_FPS) or 30
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

an = Analyzer("test_flexible_cap", "both", 0.8)
idx = 0
stride = 2
while True:
    ok, frame = cap.read()
    if not ok:
        break
    if idx % stride == 0:
        an.process(frame, idx / fps, idx)
    idx += 1
cap.release()
n = an.finish()

print(f"\n==========================================")
print(f"Result at conf=0.8, stride=2: Violations={n}")
print(f"Finished tracks: {len(an.finished_tracks)}")
for i, t in enumerate(an.finished_tracks):
    print(f"Track {i}: t=[{t.start_t:.2f}s - {t.end_t:.2f}s], hits={t.hits}, best_conf={t.best.get('conf') if t.best else None}")
