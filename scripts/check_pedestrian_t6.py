import cv2, sys
sys.path.append('helmet_app')
from core import detector, rider_detector

cap = cv2.VideoCapture('helmet_app/data/videos/a28a4a850ba5.mp4')
cap.set(cv2.CAP_PROP_POS_FRAMES, int(6.0 * 25))
ret, frame = cap.read()
cap.release()

if ret:
    h, w = frame.shape[:2]
    v_objs, p_objs = rider_detector.detect_traffic_objects(frame, conf=0.10)
    raw_heads = detector.detect(frame, mode="both", conf=0.6)
    print(f"t=6.0s: {len(raw_heads)} heads")
    for d in raw_heads:
        is_rider, reason = rider_detector.is_riding_vehicle(d["box"], v_objs, [], frame.shape, person_boxes=p_objs)
        print(f"  Head {d['box']}, conf={d['conf']:.2f} -> rider={is_rider}, reason={reason}")
