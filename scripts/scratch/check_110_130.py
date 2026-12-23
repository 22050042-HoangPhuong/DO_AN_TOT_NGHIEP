import cv2, sys
sys.path.append('helmet_app')
import config
from core import detector

cap = cv2.VideoCapture('helmet_app/data/videos/676a70a0b0ce.mp4')
for f in range(110, 132, 2):
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ret, frame = cap.read()
    if not ret: break
    dets = detector.detect(frame, mode='both', conf=0.6)
    v_heads = [d for d in dets if d['cls'] in (1, 2)]
    if v_heads:
        print(f"Frame {f} (t={f/25:.2f}s): {len(v_heads)} heads -> {[round(x,1) for x in v_heads[0]['box']]}")
    else:
        print(f"Frame {f} (t={f/25:.2f}s): None")
cap.release()
