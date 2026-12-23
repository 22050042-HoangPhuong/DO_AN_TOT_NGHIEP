import cv2
from ultralytics import YOLO

cap = cv2.VideoCapture('helmet_app/data/videos/676a70a0b0ce.mp4')
cap.set(cv2.CAP_PROP_POS_FRAMES, 130)
ret, frame = cap.read()
cap.release()

model = YOLO('helmet_app/models/yolo11n.pt')
res = model.predict(frame, conf=0.05, verbose=False)[0]

print("All detections in frame 130 with conf >= 0.05:")
for b in res.boxes:
    c = int(b.cls[0])
    conf = float(b.conf[0])
    box = [round(float(x), 1) for x in b.xyxy[0]]
    if c in [0, 1, 2, 3, 5, 7]:
        print(f"  {model.names[c]} ({c}) conf={conf:.3f}: {box}")
