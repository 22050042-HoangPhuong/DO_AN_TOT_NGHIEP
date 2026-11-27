import cv2
from ultralytics import YOLO

model = YOLO('helmet_app/models/yolo11n.pt')
img = cv2.imread(r'C:\Users\PC\.gemini\antigravity\brain\a16be09d-63e2-4cba-b81f-0295e3793f4e\.user_uploaded\media_1795781906443_a23635ec.jpg')

res = model.predict(img, classes=[0, 1, 3], conf=0.25, verbose=False)[0]
print("Detections in media_1795781906443_a23635ec.jpg (dashcam):")
for b in res.boxes:
    c = int(b.cls[0])
    box = [round(float(x), 1) for x in b.xyxy[0]]
    conf = float(b.conf[0])
    print(f"  {model.names[c]} ({c}): conf={conf:.2f}, box={box}")
