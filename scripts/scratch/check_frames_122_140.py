import cv2, sys
sys.path.append('helmet_app')
from core import rider_detector

cap = cv2.VideoCapture('helmet_app/data/videos/676a70a0b0ce.mp4')
model = rider_detector.get_traffic_model()
for f in range(122, 142, 2):
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    _, frame = cap.read()
    res = model.predict(frame, conf=0.08, imgsz=640, verbose=False)[0]
    motos = [b for b in res.boxes if int(b.cls[0]) == 3]
    if motos:
        print(f"Frame {f}: found {len(motos)} motos: {[[round(x,1) for x in b.xyxy[0].tolist()] for b in motos]}")
    else:
        print(f"Frame {f}: NO moto")
cap.release()
