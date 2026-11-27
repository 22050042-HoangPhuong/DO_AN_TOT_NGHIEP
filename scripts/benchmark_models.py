import sys
sys.path.insert(0, 'd:/PhanTichVideoNganPhatHienPhatNguoiKhongDoiNon/helmet_app')
import cv2
import time
from ultralytics import YOLO
from core import cap_classifier

vpath = 'd:/PhanTichVideoNganPhatHienPhatNguoiKhongDoiNon/helmet_app/data/videos/4fef8817cda0.mp4'
cap = cv2.VideoCapture(vpath)
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

# Extract 3 key frames: 10.5s, 28.0s, 30.0s
test_frames = {}
for sec in [10.5, 28.0, 30.0]:
    tf = int(sec * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, tf)
    ok, frame = cap.read()
    if ok:
        test_frames[sec] = frame
cap.release()

models = {
    "YOLO11s (Drive)": "d:/PhanTichVideoNganPhatHienPhatNguoiKhongDoiNon/helmet_app/models/best_helmet_plate_yolo11s_DATA_1P2_OK.pt",
    "YOLOv8s (Drive)": "d:/PhanTichVideoNganPhatHienPhatNguoiKhongDoiNon/helmet_app/models/best_helmet_plate_yolov8s.pt",
    "YOLOv8n-Cap (Ours)": "d:/PhanTichVideoNganPhatHienPhatNguoiKhongDoiNon/helmet_app/models/best_cap_plate.pt"
}

print("================ BENCHMARKING MODELS ================")
for m_name, m_path in models.items():
    print(f"\n--- Testing Model: {m_name} ---")
    model = YOLO(m_path)
    total_time = 0
    for sec, frame in test_frames.items():
        t0 = time.time()
        res = model.predict(frame, imgsz=640, conf=0.25, verbose=False)[0]
        dt = (time.time() - t0) * 1000
        total_time += dt
        dets = []
        if res.boxes:
            for b, s, c in zip(res.boxes.xyxy.cpu(), res.boxes.conf.cpu(), res.boxes.cls.cpu().long()):
                dets.append({"cls": int(c), "name": model.names[int(c)], "conf": float(s), "box": [float(x) for x in b]})
        # Also test with cap classifier refinement
        refined = cap_classifier.refine_detections(frame, dets)
        print(f" Frame at {sec}s ({dt:.1f}ms): {len(dets)} raw dets -> {len(refined)} refined dets")
        for d in refined:
            print(f"    * {d['name']} (cls {d['cls']}) conf={d['conf']:.2f} box={[round(x,1) for x in d['box']]}")
    print(f" Average speed: {total_time/len(test_frames):.1f}ms per frame")
