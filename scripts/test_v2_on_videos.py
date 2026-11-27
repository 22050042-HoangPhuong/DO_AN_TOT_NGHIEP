import cv2
import sys
sys.path.append('.')
sys.path.append('helmet_app')
import config
from core import detector, rider_detector
from scripts.test_v2_logic import is_riding_vehicle_v2

print("\n--- 1. Nghe An Frame 90 (Man in white shirt on motorcycle) ---")
cap = cv2.VideoCapture('helmet_app/data/videos/676a70a0b0ce.mp4')
cap.set(cv2.CAP_PROP_POS_FRAMES, 90)
_, f90 = cap.read()
raw90 = detector.detect(f90, mode="both", conf=0.35)
v90, p90 = rider_detector.detect_traffic_objects(f90, conf=0.15)
for d in [d for d in raw90 if d['cls'] in (1, 2)]:
    is_r, r = is_riding_vehicle_v2(d['box'], v90, [], f90.shape, p90)
    print(f"  Frame 90: is_rider={is_r} | reason: {r}")

print("\n--- 2. Nghe An Frame 306 (Man in blue denim jacket on motorcycle) ---")
cap.set(cv2.CAP_PROP_POS_FRAMES, 306)
_, f306 = cap.read()
raw306 = detector.detect(f306, mode="both", conf=0.35)
v306, p306 = rider_detector.detect_traffic_objects(f306, conf=0.10)
for d in [d for d in raw306 if d['cls'] in (1, 2)]:
    is_r, r = is_riding_vehicle_v2(d['box'], v306, [], f306.shape, p306)
    print(f"  Frame 306: is_rider={is_r} | reason: {r}")
cap.release()

print("\n--- 3. Tinh Trang t=6.0s (Pedestrian walking on sidewalk) ---")
cap = cv2.VideoCapture('helmet_app/data/videos/a28a4a850ba5.mp4')
cap.set(cv2.CAP_PROP_POS_FRAMES, int(6.0 * 25))
_, ft6 = cap.read()
cap.release()
raw_t6 = detector.detect(ft6, mode="both", conf=0.35)
vt6, pt6 = rider_detector.detect_traffic_objects(ft6, conf=0.15)
for d in [d for d in raw_t6 if d['cls'] in (1, 2)]:
    is_r, r = is_riding_vehicle_v2(d['box'], vt6, [], ft6.shape, pt6)
    print(f"  t=6.0s: is_rider={is_r} | reason: {r}")
