import cv2
import numpy as np
from ultralytics import YOLO

model = YOLO('helmet_app/models/yolo11n.pt')

# 1. Pedestrian at 6s in Tình trạng...
f_ped = cv2.imread('scripts/frame_6s.jpg')
# 2. Rider in frame 130 in Nghệ An...
f_130 = cv2.imread('scripts/frame_130.jpg')
# 3. Rider in frame 306 in Nghệ An...
f_306 = cv2.imread('scripts/frame_306.jpg')
# 4. Cap boy in dashcam
f_dash = cv2.imread(r'C:\Users\PC\.gemini\antigravity\brain\a16be09d-63e2-4cba-b81f-0295e3793f4e\.user_uploaded\media_1795781906443_a23635ec.jpg')

cases = [
    ("1. Pedestrian (Tình trạng 6s)", f_ped, [1661, 372, 1812, 573]),
    ("2. Rider (Nghệ An 130)", f_130, [1012, 220, 1208, 423]),
    ("3. Rider (Nghệ An 306)", f_306, [1703, 125, 1920, 418]),
    ("4. Dashcam boy", f_dash, [593, 163, 699, 265])
]

for name, img, head_box in cases:
    print(f"\n==================== {name} ====================")
    h, w = img.shape[:2]
    hx1, hy1, hx2, hy2 = head_box
    res = model.predict(img, conf=0.15, verbose=False)[0]
    
    # Check all detections
    print(f"Image shape: {w}x{h}")
    for b in res.boxes:
        c = int(b.cls[0])
        cls_name = model.names[c]
        conf = float(b.conf[0])
        box = [round(float(x), 1) for x in b.xyxy[0]]
        # Print if person or vehicle
        if c in [0, 1, 2, 3, 5, 7]: # person, bicycle, car, motorcycle, bus, truck
            print(f"  {cls_name} ({c}) conf={conf:.2f}: {box}")

    # Check color/gradient under head (torso vs legs):
    # For a standing pedestrian: two legs with a gap or vertical pants down to feet.
    # For a rider: vehicle handlebars/fairing or scooter body right below torso!
