import sys
from pathlib import Path
sys.path.insert(0, str(Path("helmet_app").resolve()))
import cv2
from core.pipeline import Analyzer

cap = cv2.VideoCapture("helmet_app/data/videos/28523e7c6dab.mp4")
fps = cap.get(cv2.CAP_PROP_FPS) or 25
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

an = Analyzer("test_run_pedestrian", "both", 0.5)
idx = 0
stride = 3
while True:
    ok, frame = cap.read()
    if not ok:
        break
    if idx % stride == 0:
        an.process(frame, idx / fps, idx)
    idx += 1
cap.release()
an._flush(final=True)

print(f"Finished tracks: {len(an.finished_tracks)}")
for t in an.finished_tracks:
    print(f"Track #{t.id}: t=[{t.start_t:.2f}s - {t.end_t:.2f}s], hits={t.hits}")
count = an._cluster_and_save_subjects()
print(f"Final subjects count: {count}")
