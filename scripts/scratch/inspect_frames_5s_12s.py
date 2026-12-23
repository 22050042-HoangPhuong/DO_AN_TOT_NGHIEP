import cv2
import sys
from pathlib import Path

sys.path.append('helmet_app')
import config
from core import detector, rider_detector

video_path = r'helmet_app/data/videos/676a70a0b0ce.mp4'
cap = cv2.VideoCapture(video_path)
fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
print(f"Video FPS: {fps}")

# Let's inspect frames around 5.2s (frame 130) and 12.2s (frame 306)
test_frames = [126, 128, 130, 132, 134, 300, 302, 304, 306, 308, 310]

for f_idx in test_frames:
    cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
    ret, frame = cap.read()
    if not ret:
        print(f"Could not read frame {f_idx}")
        continue
    t_sec = f_idx / fps
    dets = detector.detect(frame, mode="both", conf=0.8)
    heads = [d for d in dets if d["cls"] in (0, 1, 2)]
    plates = [d["box"] for d in dets if d["cls"] == 3]
    raw_violators = [d for d in dets if d["cls"] in (1, 2)] # no_helmet, cap

    vh_boxes, person_boxes = rider_detector.detect_traffic_objects(frame, conf=0.25)
    valid_violators = []
    for h in raw_violators:
        is_r, reason = rider_detector.is_riding_vehicle(h["box"], vh_boxes, plates, frame.shape, person_boxes=person_boxes)
        valid_violators.append((h, is_r, reason))

    print(f"\nFrame {f_idx} (t={t_sec:.2f}s): dets={len(dets)}, heads={len(heads)}, raw_violators={len(raw_violators)}")
    for h, is_r, reason in valid_violators:
        cls_name = {1: "no_helmet", 2: "cap"}[h["cls"]]
        print(f"  -> {cls_name} conf={h['conf']:.2f}, box={[round(x,1) for x in h['box']]}, is_rider={is_r} ({reason})")

cap.release()
