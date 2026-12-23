import sys
import os
sys.path.insert(0, 'd:/PhanTichVideoNganPhatHienPhatNguoiKhongDoiNon/helmet_app')
import cv2
from core import detector, cap_classifier
from core.pipeline import draw

vpath = 'd:/PhanTichVideoNganPhatHienPhatNguoiKhongDoiNon/helmet_app/data/videos/a7c1af55f8db.mp4'
cap = cv2.VideoCapture(vpath)
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

out_dir = 'd:/PhanTichVideoNganPhatHienPhatNguoiKhongDoiNon/helmet_app/data/evidence/test_frames'
os.makedirs(out_dir, exist_ok=True)

print("Available models:", detector.available_models())

for mode in ['best_cap', 'best']:
    print(f"\n================ TESTING MODEL: {mode} ================")
    for sec in [28.0, 29.0, 29.8, 30.0, 30.3, 31.0, 32.0]:
        tf = int(sec * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, tf)
        ok, frame = cap.read()
        if ok:
            dets = detector.detect(frame, mode=mode, conf=0.15)
            print(f"--- Mode {mode} Frame at {sec}s (idx {tf}): {len(dets)} detections ---")
            for d in dets:
                print(f"   cls={d['cls']}, name={d['name']}, conf={d['conf']:.2f}, box={[round(x,1) for x in d['box']]}")
            if mode == 'best_cap' and len(dets) > 0:
                drawn = draw(frame, dets)
                cv2.imwrite(f"{out_dir}/{mode}_{sec}s.jpg", drawn)
cap.release()
print("\nDone extracting test frames!")
