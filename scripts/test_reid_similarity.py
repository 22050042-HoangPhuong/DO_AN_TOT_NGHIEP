import cv2, sys
sys.path.append('helmet_app')
from core import reid, detector

cap = cv2.VideoCapture('helmet_app/data/videos/676a70a0b0ce.mp4')

def get_crop(frame_num):
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
    ret, frame = cap.read()
    if not ret: return None, None
    dets = detector.detect(frame, mode="both", conf=0.6)
    v_heads = [d for d in dets if d["cls"] in (1, 2)]
    if not v_heads: return None, None
    h = v_heads[0]
    hx1, hy1, hx2, hy2 = map(int, h["box"])
    hh, hw = max(1, hy2 - hy1), max(1, hx2 - hx1)
    crop = frame[max(0, hy1 - 10):min(frame.shape[0], hy2 + int(hh * 1.8)),
                 max(0, hx1 - int(hw * 0.3)):min(frame.shape[1], hx2 + int(hw * 0.3))]
    return crop, h

crop1, h1 = get_crop(90)   # Person 1 (white shirt)
crop2, h2 = get_crop(130)  # Person 2 (brown jacket)
crop3, h3 = get_crop(306)  # Person 3 (blue jacket)
cap.release()

emb1 = reid.extract_feature(crop1)
emb2 = reid.extract_feature(crop2)
emb3 = reid.extract_feature(crop3)

sim_1_2 = reid.compute_similarity(emb1, emb2)
sim_1_3 = reid.compute_similarity(emb1, emb3)
sim_2_3 = reid.compute_similarity(emb2, emb3)

print(f"Similarity Person 1 vs Person 2: {sim_1_2:.4f}")
print(f"Similarity Person 1 vs Person 3: {sim_1_3:.4f}")
print(f"Similarity Person 2 vs Person 3: {sim_2_3:.4f}")

# Also compare Person 1 with Person 1 at frame 70 vs 90
cap = cv2.VideoCapture('helmet_app/data/videos/676a70a0b0ce.mp4')
crop1_early, _ = get_crop(70)
cap.release()
emb1_early = reid.extract_feature(crop1_early)
sim_1_1 = reid.compute_similarity(emb1, emb1_early)
print(f"Similarity Person 1 (frame 70) vs Person 1 (frame 90): {sim_1_1:.4f}")
