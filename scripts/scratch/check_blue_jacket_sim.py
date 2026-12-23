import cv2, sys
sys.path.append('helmet_app')
from core import detector, reid

cap = cv2.VideoCapture('helmet_app/data/videos/676a70a0b0ce.mp4')
fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

def get_feat(f):
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ret, frame = cap.read()
    if not ret: return None
    dets = detector.detect(frame, mode="both", conf=0.6)
    v_heads = [d for d in dets if d["cls"] in (1, 2)]
    if not v_heads: return None
    h = v_heads[0]
    hx1, hy1, hx2, hy2 = map(int, h["box"])
    hh, hw = max(1, hy2 - hy1), max(1, hx2 - hx1)
    crop = frame[max(0, hy1 - 10):min(frame.shape[0], hy2 + int(hh * 1.8)),
                 max(0, hx1 - int(hw * 0.3)):min(frame.shape[1], hx2 + int(hw * 0.3))]
    return reid.extract_feature(crop)

f4 = 292 # t=11.68s
f5 = 304 # t=12.16s
feat4 = get_feat(f4)
feat5 = get_feat(f5)
cap.release()

if feat4 is not None and feat5 is not None:
    sim = reid.compute_similarity(feat4, feat5)
    print(f"Similarity Blue Jacket t=11.68s vs t=12.16s: {sim:.4f}")
