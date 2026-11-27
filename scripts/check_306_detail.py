import cv2, sys
sys.path.append('helmet_app')
import config
from core import detector, rider_detector

cap = cv2.VideoCapture('helmet_app/data/videos/676a70a0b0ce.mp4')
cap.set(cv2.CAP_PROP_POS_FRAMES, 306)
ret, frame = cap.read()
cap.release()

if ret:
    h, w = frame.shape[:2]
    print(f"Frame 306 shape: {w}x{h}")
    model = rider_detector.get_traffic_model()
    res = model.predict(frame, conf=0.10, imgsz=640, verbose=False)[0]
    for b in res.boxes:
        c = int(b.cls[0])
        name = model.names[c]
        conf = float(b.conf[0])
        box = [round(x, 1) for x in b.xyxy[0].tolist()]
        print(f"  {name} (cls {c}): conf={conf:.2f}, box={box}")

    raw_heads = detector.detect(frame, mode="both", conf=0.6)
    print("Detected heads:")
    for d in raw_heads:
        print(f"  cls={d['cls']}, conf={d['conf']:.2f}, box={[round(x,1) for x in d['box']]}")
