import cv2, sys, math
sys.path.append('helmet_app')
from core import detector, reid, rider_detector

cap = cv2.VideoCapture('helmet_app/data/videos/4fef8817cda0.mp4')
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
print("FPS:", fps)

# Run between frames 700 and 1100 (t=23s to 37s)
active_tracks = []
finished_tracks = []
next_id = 1

class TTrack:
    def __init__(self, tid, box, t, f, feat):
        self.id = tid
        self.start_t = t
        self.end_t = t
        self.box = box
        self.first_center = ((box[0]+box[2])/2, (box[1]+box[3])/2)
        self.last_center = self.first_center
        self.hits = 1
        self.missed = 0
        self.feature = feat

for f in range(700, 1100, 2):
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ret, frame = cap.read()
    if not ret: break
    t_sec = round(f / fps, 2)
    dets = detector.detect(frame, mode="both", conf=0.6)
    v_heads = [d for d in dets if d["cls"] in (1, 2)]
    
    unmatched = list(active_tracks)
    for h in v_heads:
        tr, best_iou = None, 0.0
        bx1, by1, bx2, by2 = h["box"]
        bx_c, by_c = (bx1+bx2)/2, (by1+by2)/2
        bw, bh = max(bx2-bx1, 1), max(by2-by1, 1)
        
        hx1, hy1, hx2, hy2 = map(int, h["box"])
        hh, hw = max(1, hy2-hy1), max(1, hx2-hx1)
        crop = frame[max(0, hy1-10):min(frame.shape[0], hy2+int(hh*1.8)),
                     max(0, hx1-int(hw*0.3)):min(frame.shape[1], hx2+int(hw*0.3))]
        feat = reid.extract_feature(crop) if crop.size > 0 else None

        for cand in unmatched:
            xx1 = max(cand.box[0], bx1); yy1 = max(cand.box[1], by1)
            xx2 = min(cand.box[2], bx2); yy2 = min(cand.box[3], by2)
            inter = max(0.0, xx2-xx1) * max(0.0, yy2-yy1)
            a1 = (cand.box[2]-cand.box[0])*(cand.box[3]-cand.box[1])
            a2 = (bx2-bx1)*(by2-by1)
            iou = inter / (a1+a2-inter) if (a1+a2-inter)>0 else 0
            if iou > 0.15 and iou > best_iou:
                tr, best_iou = cand, iou
        
        if tr is None and unmatched:
            best_dist = 1e9
            for cand in unmatched:
                if cand.missed <= 2:
                    cx, cy = cand.last_center
                    dist = math.hypot(bx_c-cx, by_c-cy)
                    if dist <= 0.85 * max(bw, bh) and dist < best_dist:
                        tr, best_dist = cand, dist

        if tr is None:
            tr = TTrack(next_id, h["box"], t_sec, f, feat)
            next_id += 1
            active_tracks.append(tr)
        else:
            unmatched.remove(tr)
            tr.hits += 1
            tr.missed = 0
            tr.box = h["box"]
            tr.last_center = (bx_c, by_c)
            tr.end_t = t_sec
            if feat is not None:
                tr.feature = feat

    keep = []
    for tr in active_tracks:
        if tr in unmatched:
            tr.missed += 1
        if tr.missed <= 10:
            keep.append(tr)
        else:
            if tr.hits >= 2: finished_tracks.append(tr)
    active_tracks = keep

for tr in active_tracks:
    if tr.hits >= 2: finished_tracks.append(tr)
cap.release()

print(f"Finished tracks: {len(finished_tracks)}")
for i in range(len(finished_tracks)):
    t1 = finished_tracks[i]
    for j in range(i+1, len(finished_tracks)):
        t2 = finished_tracks[j]
        gap = t2.start_t - t1.end_t
        dist = math.hypot(t2.first_center[0]-t1.last_center[0], t2.first_center[1]-t1.last_center[1])
        sim = reid.compute_similarity(t1.feature, t2.feature)
        print(f"Track {t1.id} (t={t1.start_t}-{t1.end_t}) vs Track {t2.id} (t={t2.start_t}-{t2.end_t}): gap={gap:.2f}s, dist={dist:.1f}px, sim={sim:.4f}")
