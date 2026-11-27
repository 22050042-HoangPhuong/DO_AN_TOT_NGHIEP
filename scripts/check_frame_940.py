import sys
from pathlib import Path
sys.path.insert(0, str(Path("helmet_app").resolve()))
import cv2
from ultralytics import YOLO

cap = cv2.VideoCapture("helmet_app/data/videos/4fef8817cda0.mp4")
cap.set(cv2.CAP_PROP_POS_FRAMES, 940)
ok, frame = cap.read()
cap.release()

if ok:
    m = YOLO("helmet_app/models/yolo11n.pt")
    res = m.predict(frame, conf=0.15, verbose=False)[0]
    print(f"Frame 940 detections (conf >= 0.15): {len(res.boxes)} objects:")
    for b in res.boxes:
        cls_id = int(b.cls[0])
        conf_val = float(b.conf[0])
        name = m.names[cls_id]
        print(f"  {name} ({conf_val:.2f}): {[round(float(v),1) for v in b.xyxy[0]]}")
