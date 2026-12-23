import cv2
from ultralytics import YOLO

model = YOLO('helmet_app/models/yolo11n.pt')
img = cv2.imread('scripts/frame_6s.jpg')
# Run detection for person (0), bicycle (1), motorcycle (3)
res = model.predict(img, classes=[0, 1, 3], conf=0.25, verbose=False)[0]

print(f"Detections in frame_6s.jpg:")
for b in res.boxes:
    cls_id = int(b.cls[0])
    cls_name = model.names[cls_id]
    conf = float(b.conf[0])
    xyxy = [round(float(x), 1) for x in b.xyxy[0]]
    print(f"  {cls_name} ({cls_id}): conf={conf:.2f}, box={xyxy}")

# Crop around [1661, 372, 1812, 573]
crop = img[max(0, 372-50):min(img.shape[0], 573+500), max(0, 1661-100):min(img.shape[1], 1812+100)]
cv2.imwrite('scripts/crop_frame_6s_head0.jpg', crop)
print("Saved crop_frame_6s_head0.jpg")
