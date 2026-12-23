import cv2, sys
sys.path.append('helmet_app')
from core import detector

cap = cv2.VideoCapture('helmet_app/data/videos/676a70a0b0ce.mp4')
for f in range(292, 304, 2):
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    _, frame = cap.read()
    dets = detector.detect(frame, mode="both", conf=0.3)
    v_heads = [d for d in dets if d['cls'] in (1, 2)]
    print(f"Frame {f}: {[d['conf'] for d in v_heads]}")
cap.release()
