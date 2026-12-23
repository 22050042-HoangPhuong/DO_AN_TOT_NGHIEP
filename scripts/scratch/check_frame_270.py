import cv2, sys
sys.path.append('helmet_app')
from core import detector, reid

cap = cv2.VideoCapture('helmet_app/data/videos/676a70a0b0ce.mp4')
cap.set(cv2.CAP_PROP_POS_FRAMES, 270)
ret, frame = cap.read()
cap.release()

dets = detector.detect(frame, mode="both", conf=0.6)
print("Frame 270 dets:")
for d in dets:
    print(d)

# Let's see crop at frame 270
h = [d for d in dets if d['cls'] in (1, 2)][0]
hx1, hy1, hx2, hy2 = map(int, h["box"])
crop3 = frame[max(0, hy1 - 10):min(frame.shape[0], hy2 + int((hy2-hy1) * 1.8)),
              max(0, hx1 - int((hx2-hx1) * 0.3)):min(frame.shape[1], hx2 + int((hx2-hx1) * 0.3))]

# Compare with crop1 (frame 90 - white shirt) and crop5 (frame 306 - blue jacket)
cap = cv2.VideoCapture('helmet_app/data/videos/676a70a0b0ce.mp4')
cap.set(cv2.CAP_PROP_POS_FRAMES, 90)
_, f90 = cap.read()
cap.set(cv2.CAP_PROP_POS_FRAMES, 306)
_, f306 = cap.read()
cap.release()

h1 = [d for d in detector.detect(f90, mode="both", conf=0.6) if d['cls'] in (1, 2)][0]
hx1, hy1, hx2, hy2 = map(int, h1["box"])
crop1 = f90[max(0, hy1 - 10):min(f90.shape[0], hy2 + int((hy2-hy1) * 1.8)),
            max(0, hx1 - int((hx2-hx1) * 0.3)):min(f90.shape[1], hx2 + int((hx2-hx1) * 0.3))]

h5 = [d for d in detector.detect(f306, mode="both", conf=0.6) if d['cls'] in (1, 2)][0]
hx1, hy1, hx2, hy2 = map(int, h5["box"])
crop5 = f306[max(0, hy1 - 10):min(f306.shape[0], hy2 + int((hy2-hy1) * 1.8)),
             max(0, hx1 - int((hx2-hx1) * 0.3)):min(f306.shape[1], hx2 + int((hx2-hx1) * 0.3))]

feat1 = reid.extract_feature(crop1)
feat3 = reid.extract_feature(crop3)
feat5 = reid.extract_feature(crop5)

print(f"Similarity Frame 270 vs Frame 90 (White shirt): {reid.compute_similarity(feat3, feat1):.4f}")
print(f"Similarity Frame 270 vs Frame 306 (Blue jacket): {reid.compute_similarity(feat3, feat5):.4f}")
