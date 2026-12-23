import cv2
import sys
sys.path.append('helmet_app')
from core import rider_detector

img2_path = r'C:/Users/PC/.gemini/antigravity/brain/a16be09d-63e2-4cba-b81f-0295e3793f4e/.user_uploaded/media_1795806069063_2872f9f9.jpg'
frame = cv2.imread(img2_path)
model = rider_detector.get_traffic_model()
res = model.predict(frame, conf=0.08, imgsz=640, verbose=False)[0]
for b in res.boxes:
    c = int(b.cls[0])
    name = model.names[c]
    conf = float(b.conf[0])
    box = [round(x, 1) for x in b.xyxy[0].tolist()]
    print(f"{name} (cls {c}): conf={conf:.2f}, box={box}")
