import sys
from pathlib import Path
sys.path.insert(0, str(Path("helmet_app").resolve()))
import cv2
from ultralytics import YOLO

model = YOLO("helmet_app/models/yolo11n.pt")
cap = cv2.VideoCapture("helmet_app/data/videos/28523e7c6dab.mp4")
fps = cap.get(cv2.CAP_PROP_FPS) or 25

frame_indices = [50, 100, 250, 350]
for idx in frame_indices:
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    if not ok:
        continue
    # Run YOLO11n for motorcycle (3), bicycle (1), person (0)
    res = model.predict(frame, classes=[0, 1, 3], conf=0.35, verbose=False)[0]
    print(f"\nFrame {idx} ({idx/fps:.2f}s): found {len(res.boxes)} objects:")
    for b in res.boxes:
        c = int(b.cls[0])
        conf = float(b.conf[0])
        xyxy = [round(float(v), 1) for v in b.xyxy[0]]
        print(f"  - {model.names[c]} ({conf:.2f}): {xyxy}")
cap.release()
