import cv2
import sys
from pathlib import Path
from ultralytics import YOLO
sys.path.append('helmet_app')
from core import detector, reid

video_path = r'C:\Users\PC\Downloads\Tình trạng không đội mũ bảo hiểm khi tham gia giao thông còn phổ biến.mp4'
cap = cv2.VideoCapture(video_path)

# Sample times where violators appear
times = [20.0, 20.8, 50.0, 50.5, 108.0, 134.0, 134.8]
crops = []
labels = []

for t in times:
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ret, frame = cap.read()
    if not ret:
        continue
    dets = detector.detect(frame, conf=0.5)
    violators = [d for d in dets if d["cls"] in (1, 2)] # no_helmet, cap
    for i, v in enumerate(violators):
        hx1, hy1, hx2, hy2 = map(int, v["box"])
        hh, hw = hy2 - hy1, hx2 - hx1
        crop = frame[max(0, hy1 - 10):min(frame.shape[0], hy2 + int(hh * 1.5)),
                     max(0, hx1 - int(hw * 0.3)):min(frame.shape[1], hx2 + int(hw * 0.3))]
        if crop.size > 0:
            feat = reid.extract_feature(crop)
            if feat is not None:
                crops.append((f"{t:.1f}s_v{i}", feat))
                cv2.imwrite(f"scripts/crop_{t:.1f}s_v{i}.jpg", crop)

cap.release()
print(f"Extracted {len(crops)} crops:")
for name, _ in crops:
    print(" -", name)

print("\n--- Similarity Matrix ---")
for i in range(len(crops)):
    for j in range(i+1, len(crops)):
        sim = reid.compute_similarity(crops[i][1], crops[j][1])
        print(f"Sim({crops[i][0]} <-> {crops[j][0]}) = {sim:.4f}")
