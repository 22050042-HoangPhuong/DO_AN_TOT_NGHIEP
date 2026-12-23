import cv2
import sys
sys.path.append('helmet_app')
import config
from core import detector, rider_detector, pipeline

img1_path = r'C:/Users/PC/.gemini/antigravity/brain/a16be09d-63e2-4cba-b81f-0295e3793f4e/.user_uploaded/media_1795806058489_e06e5422.jpg'
img2_path = r'C:/Users/PC/.gemini/antigravity/brain/a16be09d-63e2-4cba-b81f-0295e3793f4e/.user_uploaded/media_1795806069063_2872f9f9.jpg'

for idx, p in enumerate([img1_path, img2_path], 1):
    f = cv2.imread(p)
    raw = detector.detect(f, mode="both", conf=0.35)
    v, pb = rider_detector.detect_traffic_objects(f, conf=0.15)
    plates = [d['box'] for d in raw if d['cls'] == config.CLS_PLATE]
    
    raw_heads = [d for d in raw if d["cls"] in (config.CLS_NO_HELMET, config.CLS_INVALID_HELMET)]
    confirmed_rider_heads = []
    for h in raw_heads:
        is_r, reason = rider_detector.is_riding_vehicle(h["box"], v, plates, f.shape, person_boxes=pb)
        print(f"Image {idx} - Raw Head {h['name']} ({h['conf']:.2f}): is_rider={is_r} | {reason}")
        if is_r:
            confirmed_rider_heads.append(h)
            
    print(f"--> Image {idx}: {len(confirmed_rider_heads)} confirmed violating riders.")

# Also test on video frame 90 (Nghe An rider)
cap = cv2.VideoCapture('helmet_app/data/videos/676a70a0b0ce.mp4')
cap.set(cv2.CAP_PROP_POS_FRAMES, 90)
_, f90 = cap.read()
cap.release()
raw90 = detector.detect(f90, mode="both", conf=0.35)
v90, pb90 = rider_detector.detect_traffic_objects(f90, conf=0.15)
plates90 = [d['box'] for d in raw90 if d['cls'] == config.CLS_PLATE]
raw_heads90 = [d for d in raw90 if d["cls"] in (config.CLS_NO_HELMET, config.CLS_INVALID_HELMET)]
confirmed90 = [h for h in raw_heads90 if rider_detector.is_riding_vehicle(h["box"], v90, plates90, f90.shape, person_boxes=pb90)[0]]
print(f"\n--> Nghe An Frame 90 (Real Rider): {len(confirmed90)} confirmed violating riders.")
