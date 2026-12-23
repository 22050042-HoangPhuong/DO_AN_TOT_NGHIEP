import cv2, sys
sys.path.append('helmet_app')
from core import rider_detector

cap = cv2.VideoCapture('helmet_app/data/videos/676a70a0b0ce.mp4')
for f_num in [130, 306]:
    cap.set(cv2.CAP_PROP_POS_FRAMES, f_num)
    _, frame = cap.read()
    model = rider_detector.get_traffic_model()
    res = model.predict(frame, conf=0.08, imgsz=640, verbose=False)[0]
    print(f"\n--- Frame {f_num} ---")
    for b in res.boxes:
        c = int(b.cls[0])
        name = model.names[c]
        print(f"  {name} (cls {c}): conf={float(b.conf[0]):.2f}, box={[round(x,1) for x in b.xyxy[0].tolist()]}")
cap.release()
