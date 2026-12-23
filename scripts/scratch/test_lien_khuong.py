import cv2, sys
sys.path.append('helmet_app')
from core import detector, reid

cap = cv2.VideoCapture('helmet_app/data/videos/4fef8817cda0.mp4')
fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"Lien Khuong video: {nframes} frames, {nframes/fps:.1f}s")

# Let's check detections at t=3.3s and t=7.7s and t=5.7s
crops = {}
for sec in [3.3, 5.7, 7.7]:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(sec * fps))
    ret, frame = cap.read()
    if not ret: continue
    dets = detector.detect(frame, mode="both", conf=0.6)
    v_heads = [d for d in dets if d["cls"] in (1, 2)]
    if v_heads:
        h = v_heads[0]
        hx1, hy1, hx2, hy2 = map(int, h["box"])
        hh, hw = max(1, hy2 - hy1), max(1, hx2 - hx1)
        crop = frame[max(0, hy1 - 10):min(frame.shape[0], hy2 + int(hh * 1.8)),
                     max(0, hx1 - int(hw * 0.3)):min(frame.shape[1], hx2 + int(hw * 0.3))]
        feat = reid.extract_feature(crop)
        crops[sec] = (feat, crop)
        print(f"t={sec}s: detected {h['cls']} (is_cap={h.get('is_cap')}), conf={h['conf']:.2f}")

cap.release()

if 3.3 in crops and 5.7 in crops:
    s1 = reid.compute_similarity(crops[3.3][0], crops[5.7][0])
    print(f"Similarity t=3.3s vs t=5.7s: {s1:.4f}")
if 3.3 in crops and 7.7 in crops:
    s2 = reid.compute_similarity(crops[3.3][0], crops[7.7][0])
    print(f"Similarity t=3.3s vs t=7.7s: {s2:.4f}")
