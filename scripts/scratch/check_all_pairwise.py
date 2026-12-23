import cv2, sys
sys.path.append('helmet_app')
from core import detector, reid

cap = cv2.VideoCapture('helmet_app/data/videos/676a70a0b0ce.mp4')
# Get all frames of Track 4 (290, 292) and Track 5 (302, 304, 306)
crops = {}
for f in [290, 292, 302, 304, 306]:
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    _, frame = cap.read()
    dets = detector.detect(frame, mode="both", conf=0.6)
    v_heads = [d for d in dets if d['cls'] in (1, 2)]
    if v_heads:
        h = v_heads[0]
        hx1, hy1, hx2, hy2 = map(int, h["box"])
        hh, hw = max(1, hy2 - hy1), max(1, hx2 - hx1)
        crop = frame[max(0, hy1 - 10):min(frame.shape[0], hy2 + int(hh * 1.8)),
                     max(0, hx1 - int(hw * 0.3)):min(frame.shape[1], hx2 + int(hw * 0.3))]
        crops[f] = (reid.extract_feature(crop), h['conf'])

cap.release()

for f4 in [290, 292]:
    for f5 in [302, 304, 306]:
        s = reid.compute_similarity(crops[f4][0], crops[f5][0])
        print(f"f{f4} (conf {crops[f4][1]:.2f}) vs f{f5} (conf {crops[f5][1]:.2f}): sim = {s:.4f}")
