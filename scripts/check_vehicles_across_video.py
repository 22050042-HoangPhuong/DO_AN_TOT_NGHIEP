import cv2
from ultralytics import YOLO

cap = cv2.VideoCapture('helmet_app/data/videos/676a70a0b0ce.mp4')
fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
model = YOLO('helmet_app/models/yolo11n.pt')

f_idx = 0
while True:
    ret, frame = cap.read()
    if not ret: break
    if f_idx % 2 == 0:
        res = model.predict(frame, classes=[1, 3], conf=0.10, verbose=False)[0]
        if res.boxes and len(res.boxes) > 0:
            boxes = [[round(float(x), 1) for x in b.xyxy[0]] for b in res.boxes]
            confs = [round(float(b.conf[0]), 2) for b in res.boxes]
            if 120 <= f_idx <= 140 or 300 <= f_idx <= 315:
                print(f"Frame {f_idx} (t={f_idx/fps:.2f}s): vehicles={len(boxes)}, confs={confs}, boxes={boxes}")
    f_idx += 1
cap.release()
