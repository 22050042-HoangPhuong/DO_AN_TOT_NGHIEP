import cv2, sys
sys.path.append('helmet_app')
from core import detector, reid

cap = cv2.VideoCapture('helmet_app/data/videos/676a70a0b0ce.mp4')
cap.set(cv2.CAP_PROP_POS_FRAMES, 290) # Track 4 start
_, f290 = cap.read()
cap.set(cv2.CAP_PROP_POS_FRAMES, 302) # Track 5 start
_, f302 = cap.read()
cap.release()

d4 = [d for d in detector.detect(f290, mode="both", conf=0.6) if d['cls'] in (1, 2)][0]
d5 = [d for d in detector.detect(f302, mode="both", conf=0.6) if d['cls'] in (1, 2)][0]

hx1, hy1, hx2, hy2 = map(int, d4["box"])
crop4 = f290[max(0, hy1 - 10):min(f290.shape[0], hy2 + int((hy2-hy1) * 1.8)),
             max(0, hx1 - int((hx2-hx1) * 0.3)):min(f290.shape[1], hx2 + int((hx2-hx1) * 0.3))]

hx1, hy1, hx2, hy2 = map(int, d5["box"])
crop5 = f302[max(0, hy1 - 10):min(f302.shape[0], hy2 + int((hy2-hy1) * 1.8)),
             max(0, hx1 - int((hx2-hx1) * 0.3)):min(f302.shape[1], hx2 + int((hx2-hx1) * 0.3))]

feat4 = reid.extract_feature(crop4)
feat5 = reid.extract_feature(crop5)

sim = reid.compute_similarity(feat4, feat5)
print(f"Similarity at track start: frame 290 vs 302: {sim:.4f}")
