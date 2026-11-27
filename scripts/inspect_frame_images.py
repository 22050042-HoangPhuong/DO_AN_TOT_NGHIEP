import cv2
from ultralytics import YOLO

cap = cv2.VideoCapture('helmet_app/data/videos/676a70a0b0ce.mp4')
yolo_coco = YOLO('helmet_app/models/yolo11n.pt')

for f_idx in [130, 306]:
    cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
    ret, frame = cap.read()
    if ret:
        cv2.imwrite(f'scripts/frame_{f_idx}.jpg', frame)
        res = yolo_coco.predict(frame, conf=0.15, verbose=False)[0]
        print(f"\n--- Frame {f_idx} COCO Detections (conf >= 0.15) ---")
        for b in res.boxes:
            c = int(b.cls[0])
            name = yolo_coco.names[c]
            conf = float(b.conf[0])
            box = [round(float(x), 1) for x in b.xyxy[0]]
            print(f"  {name} ({c}): conf={conf:.2f}, box={box}")

cap.release()
