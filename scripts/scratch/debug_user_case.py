import sys
from pathlib import Path
sys.path.insert(0, str(Path("helmet_app").resolve()))
import cv2
import config
from core import detector, rider_detector

vpath = "helmet_app/data/videos/4fef8817cda0.mp4"
cap = cv2.VideoCapture(vpath)
fps = cap.get(cv2.CAP_PROP_FPS) or 30
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"Total frames: {total}, FPS: {fps}")

idx = 0
stride = 2
conf = 0.8 # exactly what user used
raw_viol_count = 0
passed_stage2_count = 0

while True:
    ok, frame = cap.read()
    if not ok:
        break
    if idx % stride == 0:
        t_sec = idx / fps
        dets = detector.detect(frame, "both", conf)
        raw_heads = [d for d in dets if d["cls"] in (config.CLS_NO_HELMET, config.CLS_INVALID_HELMET)]
        plates = [d for d in dets if d["cls"] == config.CLS_PLATE]
        if raw_heads:
            raw_viol_count += len(raw_heads)
            vehicle_boxes = rider_detector.detect_vehicles(frame)
            plate_boxes = [p["box"] for p in plates]
            for h in raw_heads:
                is_rider, reason = rider_detector.is_riding_vehicle(h["box"], vehicle_boxes, plate_boxes)
                print(f"Frame {idx} ({t_sec:.2f}s): {h['name']} conf={h['conf']:.2f} box={h['box']} -> is_rider={is_rider} ({reason})")
                if is_rider:
                    passed_stage2_count += 1
    idx += 1

cap.release()
print(f"\nSummary at conf=0.8, stride=2:")
print(f"Raw viol detections: {raw_viol_count}")
print(f"Passed Stage 2: {passed_stage2_count}")
