import cv2
import sys
sys.path.append('helmet_app')
import config
from core import detector, rider_detector

img1_path = r'C:/Users/PC/.gemini/antigravity/brain/a16be09d-63e2-4cba-b81f-0295e3793f4e/.user_uploaded/media_1795806058489_e06e5422.jpg'
img2_path = r'C:/Users/PC/.gemini/antigravity/brain/a16be09d-63e2-4cba-b81f-0295e3793f4e/.user_uploaded/media_1795806069063_2872f9f9.jpg'

for idx, p in enumerate([img1_path, img2_path], 1):
    frame = cv2.imread(p)
    if frame is None:
        print(f"Image {idx} not found at {p}")
        continue
    h, w = frame.shape[:2]
    print(f"\n================ IMAGE {idx} ({w}x{h}) ================")
    raw_dets = detector.detect(frame, mode="both", conf=0.35)
    v_boxes, p_boxes = rider_detector.detect_traffic_objects(frame, conf=0.08)
    plate_boxes = [d["box"] for d in raw_dets if d["cls"] == config.CLS_PLATE]
    print(f"Detected {len(raw_dets)} raw detections:")
    for d in raw_dets:
        print(f"  {d['name']} (cls {d['cls']}): conf={d['conf']:.2f}, box={[round(x,1) for x in d['box']]}")
    print(f"Traffic objects: {len(v_boxes)} vehicles, {len(p_boxes)} persons")
    for v in v_boxes:
        print(f"  vehicle: {[round(x,1) for x in v]}")
    for pb in p_boxes:
        print(f"  person: aspect={(pb[3]-pb[1])/(pb[2]-pb[0]):.2f}, box={[round(x,1) for x in pb]}")
    
    heads = [d for d in raw_dets if d["cls"] in (config.CLS_NO_HELMET, config.CLS_INVALID_HELMET)]
    for head in heads:
        is_rider, reason = rider_detector.is_riding_vehicle(head["box"], v_boxes, plate_boxes, frame.shape, person_boxes=p_boxes)
        print(f"  --> Head {[round(x,1) for x in head['box']]}: is_rider={is_rider}, reason={reason}")
