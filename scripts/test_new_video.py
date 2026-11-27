import sys
sys.path.insert(0, 'd:/PhanTichVideoNganPhatHienPhatNguoiKhongDoiNon/helmet_app')
import cv2
from ultralytics import YOLO
import config
from core import cap_classifier, detector

vpath = 'd:/PhanTichVideoNganPhatHienPhatNguoiKhongDoiNon/helmet_app/data/videos/nguy_hiem_test.mp4'
cap = cv2.VideoCapture(vpath)
fps = cap.get(cv2.CAP_PROP_FPS) or 25
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
dur = total / fps

print(f"Video: {w}x{h}, {total} frames, {fps} fps, {dur:.1f}s")

# Test raw models on 5 sample frames
sample_times = [2.0, 5.0, 8.0, 12.0, 15.0, 20.0]
models_to_test = {
    "best_cap_plate.pt": "d:/PhanTichVideoNganPhatHienPhatNguoiKhongDoiNon/helmet_app/models/best_cap_plate.pt",
    "yolo11s (Drive)": "d:/PhanTichVideoNganPhatHienPhatNguoiKhongDoiNon/helmet_app/models/best_helmet_plate_yolo11s_DATA_1P2_OK.pt",
    "yolov8s (Drive)": "d:/PhanTichVideoNganPhatHienPhatNguoiKhongDoiNon/helmet_app/models/best_helmet_plate_yolov8s.pt",
    "original best.pt": "d:/PhanTichVideoNganPhatHienPhatNguoiKhongDoiNon/helmet_app/models/best.pt"
}

for sec in sample_times:
    if sec * fps >= total: continue
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(sec * fps))
    ok, frame = cap.read()
    if not ok: continue
    print(f"\n==================== FRAME AT {sec}s (idx {int(sec*fps)}) ====================")
    for mname, mpath in models_to_test.items():
        m = YOLO(mpath)
        res = m.predict(frame, imgsz=640, conf=0.25, verbose=False)[0]
        dets = []
        if res.boxes:
            for b, s, c in zip(res.boxes.xyxy.cpu(), res.boxes.conf.cpu(), res.boxes.cls.cpu().long()):
                dets.append({"cls": int(c), "name": m.names[int(c)], "conf": float(s), "box": [float(x) for x in b]})
        print(f"[{mname}] raw: {[(d['name'], round(d['conf'],2)) for d in dets]}")
        refined = cap_classifier.refine_detections(frame, dets)
        print(f"[{mname}] after cap_classifier: {[(d['name'], round(d['conf'],2)) for d in refined]}")
cap.release()
