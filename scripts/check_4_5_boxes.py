import cv2, sys
sys.path.append('helmet_app')
from core import detector

cap = cv2.VideoCapture('helmet_app/data/videos/676a70a0b0ce.mp4')
for f in [290, 292, 302, 304, 306]:
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    _, frame = cap.read()
    dets = detector.detect(frame, mode="both", conf=0.6)
    v_heads = [d for d in dets if d['cls'] in (1, 2)]
    if v_heads:
        b = v_heads[0]['box']
        c = ((b[0]+b[2])/2, (b[1]+b[3])/2)
        print(f"Frame {f} (t={f/25:.2f}s): box={[round(x,1) for x in b]}, center={[round(x,1) for x in c]}")
cap.release()
