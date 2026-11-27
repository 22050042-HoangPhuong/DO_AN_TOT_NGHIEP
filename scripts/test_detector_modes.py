import sys
sys.path.insert(0, 'd:/PhanTichVideoNganPhatHienPhatNguoiKhongDoiNon/helmet_app')
import cv2
import config
from core import detector

vpath = 'd:/PhanTichVideoNganPhatHienPhatNguoiKhongDoiNon/helmet_app/data/videos/4fef8817cda0.mp4'
cap = cv2.VideoCapture(vpath)
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

# Frame at 10.5s where YOLO11s saw the plate
tf = int(10.5 * fps)
cap.set(cv2.CAP_PROP_POS_FRAMES, tf)
ok, frame = cap.read()
cap.release()

if ok:
    print("Available models:", detector.available_models())
    for mode in ["yolo11s", "yolov8s", "best"]:
        dets = detector.detect(frame, mode=mode, conf=0.25)
        print(f"\nMode: {mode}")
        for d in dets:
            print(f"  * {d['name']} (cls {d['cls']}) conf={d['conf']:.2f} box={[round(x,1) for x in d['box']]}")
