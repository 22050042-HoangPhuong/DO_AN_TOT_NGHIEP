import cv2, sys, math
sys.path.append('helmet_app')
from core import detector, reid

# Inspect Lien Khuong tracks 7 and 8 around 30.9s and 31.1s
cap = cv2.VideoCapture('helmet_app/data/videos/4fef8817cda0.mp4')
fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

def get_crop_and_box(f):
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ret, frame = cap.read()
    if not ret: return None, None, None
    dets = detector.detect(frame, mode="both", conf=0.6)
    v_heads = [d for d in dets if d["cls"] in (1, 2)]
    if not v_heads: return None, None, None
    h = v_heads[0]
    hx1, hy1, hx2, hy2 = map(int, h["box"])
    hh, hw = max(1, hy2 - hy1), max(1, hx2 - hx1)
    crop = frame[max(0, hy1 - 10):min(frame.shape[0], hy2 + int(hh * 1.8)),
                 max(0, hx1 - int(hw * 0.3)):min(frame.shape[1], hx2 + int(hw * 0.3))]
    feat = reid.extract_feature(crop) if crop.size > 0 else None
    return crop, feat, h["box"]

# frame around 30.9s = int(30.9*fps)
f1 = int(30.9 * fps)
f2 = int(31.1 * fps)
_, feat1, box1 = get_crop_and_box(f1)
_, feat2, box2 = get_crop_and_box(f2)
cap.release()

print(f"Lien Khuong f={f1} box: {box1}")
print(f"Lien Khuong f={f2} box: {box2}")
if box1 and box2:
    c1 = ((box1[0]+box1[2])/2, (box1[1]+box1[3])/2)
    c2 = ((box2[0]+box2[2])/2, (box2[1]+box2[3])/2)
    dist = math.hypot(c1[0]-c2[0], c1[1]-c2[1])
    sim = reid.compute_similarity(feat1, feat2)
    print(f"Dist: {dist:.1f}px, Re-ID Sim: {sim:.4f}")
