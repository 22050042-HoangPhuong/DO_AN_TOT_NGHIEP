import cv2
from rapidocr_onnxruntime import RapidOCR

r = RapidOCR()
img = cv2.imread("helmet_app/data/evidence/fed1e0ad7736/sub_1_plate.jpg")

# Try different scalings
for scale in [1.0, 1.5, 2.0, 3.0]:
    resized = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    res, _ = r(resized)
    if res:
        print(f"Scale {scale}: {res}")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
for scale in [1.5, 2.0, 2.5]:
    resized = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    res, _ = r(resized)
    if res:
        print(f"Gray Scale {scale}: {res}")
