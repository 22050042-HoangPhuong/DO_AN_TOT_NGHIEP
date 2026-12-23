import cv2
import sys
from pathlib import Path
from ultralytics import YOLO

sys.path.append('helmet_app')
from core import detector, rider_detector

video_path = r'C:\Users\PC\Downloads\Tình trạng không đội mũ bảo hiểm khi tham gia giao thông còn phổ biến.mp4'
cap = cv2.VideoCapture(video_path)
fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print(f"Scanning video ({total_frames} frames, {total_frames/fps:.1f}s)...")

# Sample every 10 frames
stride = 10
frame_idx = 0

events = []

while True:
    ret, frame = cap.read()
    if not ret:
        break
    if frame_idx % stride != 0:
        frame_idx += 1
        continue
    t_sec = frame_idx / fps
    dets = detector.detect(frame, conf=0.6)
    heads = [d for d in dets if d["cls"] in (0, 1, 2)]
    plates = [d["box"] for d in dets if d["cls"] == 3]

    if heads:
        # Check vehicles and pedestrians
        vh_boxes, person_boxes = rider_detector.detect_traffic_objects(frame, conf=0.25)
        for h in heads:
            is_rider, reason = rider_detector.is_riding_vehicle_v2(h["box"], vh_boxes, person_boxes, plates, frame.shape)
            cls_name = {0: "helmet", 1: "no_helmet", 2: "cap"}[h["cls"]]
            if cls_name != "helmet":
                events.append({
                    "t": t_sec,
                    "frame": frame_idx,
                    "cls": cls_name,
                    "conf": h["conf"],
                    "box": h["box"],
                    "is_rider": is_rider,
                    "reason": reason
                })
    frame_idx += 1

cap.release()
print(f"Found {len(events)} violator head events across video")
