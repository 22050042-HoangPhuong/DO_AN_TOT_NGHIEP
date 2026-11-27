import cv2
import sys
sys.path.append('helmet_app')
import config
from core import detector

cap = cv2.VideoCapture('helmet_app/data/videos/676a70a0b0ce.mp4')
fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

print(f"Checking all frames around 12s (frames 290 to 325)...")
for f in range(290, 325):
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ret, frame = cap.read()
    if not ret: break
    dets = detector.detect(frame, mode="both", conf=0.6)
    v_heads = [d for d in dets if d["cls"] in (1, 2)]
    if v_heads:
        print(f"Frame {f} (t={f/fps:.2f}s): {len(v_heads)} violator heads")
        for h in v_heads:
            print(f"   conf={h['conf']:.2f}, box={[round(x,1) for x in h['box']]}")
cap.release()
