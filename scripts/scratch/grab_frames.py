import cv2
import numpy as np
import sys
sys.path.append('helmet_app')
from core import reid

# Load video and find some heads / people
cap = cv2.VideoCapture('helmet_app/data/videos/3212d77ee6ec.mp4')
fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
print(f"FPS: {fps}")

# Grab frames at 6s, 20s, 49s, 108s, 134s
times = [6.16, 20.16, 49.44, 108.08, 134.32]
crops = []
for t in times:
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ret, frame = cap.read()
    if ret:
        cv2.imwrite(f"scripts/frame_{int(t)}s.jpg", frame)
cap.release()
print("Saved sample frames")
