import cv2
import sys
import math
sys.path.append('helmet_app')
import config
from core import detector, rider_detector, reid

cap = cv2.VideoCapture('helmet_app/data/videos/4fef8817cda0.mp4')
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
stride = 2

class Track:
    def __init__(self, tid, box, t, f, feat, crop, is_cap, conf):
        self.id = tid
        self.start_t = t
        self.end_t = t
        self.start_frame = f
        self.end_frame = f
        self.box = box
        self.first_center = ((box[0]+box[2])/2, (box[1]+box[3])/2)
        self.last_center = self.first_center
        self.hits = 1
        self.missed = 0
        self.frame_indices = {f}
        self.feature = feat
        self.crop = crop
        self.is_cap = is_cap
        self.best_conf = conf

active_tracks = []
finished_tracks = []
next_id = 1
frame_idx = 0

while True:
    ret, frame = cap.read()
    if not ret: break
    if frame_idx % stride != 0:
        frame_idx += 1
        continue

    t_sec = round(frame_idx / fps, 2)
    # Detect with conf=0.35 for robust tracking
    raw_dets = detector.detect(frame, mode="both", conf=0.35)
    
    t_model = rider_detector.get_traffic_model()
    t_res = t_model.predict(frame, classes=[0, 1, 2, 3], conf=0.08, imgsz=640, verbose=False)[0]
    v_boxes, p_boxes = [], []
    for b in t_res.boxes:
        c = int(b.cls[0])
        xyxy = [float(v) for v in b.xyxy[0]]
        if c == 0: p_boxes.append(xyxy)
        else: v_boxes.append(xyxy)

    plate_boxes = [d["box"] for d in raw_dets if d["cls"] == config.CLS_PLATE]

    heads = []
    for d in raw_dets:
        if d["cls"] in (config.CLS_NO_HELMET, config.CLS_INVALID_HELMET):
            is_rider, reason = rider_detector.is_riding_vehicle(
                d["box"], v_boxes, plate_boxes, frame.shape, person_boxes=p_boxes
            )
            if is_rider:
                heads.append(d)

    unmatched = list(active_tracks)
    for h in sorted(heads, key=lambda d: -d["conf"]):
        tr, best_iou = None, 0.0
        bx1, by1, bx2, by2 = h["box"]
        bx_c, by_c = (bx1 + bx2)/2, (by1 + by2)/2
        bw, bh = max(bx2 - bx1, 1), max(by2 - by1, 1)

        hx1, hy1, hx2, hy2 = map(int, h["box"])
        hh, hw = max(1, hy2 - hy1), max(1, hx2 - hx1)
        crop = frame[max(0, hy1 - 10):min(frame.shape[0], hy2 + int(hh * 1.8)),
                     max(0, hx1 - int(hw * 0.3)):min(frame.shape[1], hx2 + int(hw * 0.3))]
        feat = reid.extract_feature(crop) if crop.size > 0 else None
        is_cap = (h["cls"] == config.CLS_INVALID_HELMET)

        # 1. Match by IOU
        for cand in unmatched:
            xx1 = max(cand.box[0], bx1); yy1 = max(cand.box[1], by1)
            xx2 = min(cand.box[2], bx2); yy2 = min(cand.box[3], by2)
            inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
            a1 = (cand.box[2] - cand.box[0]) * (cand.box[3] - cand.box[1])
            a2 = (bx2 - bx1) * (by2 - by1)
            iou = inter / (a1 + a2 - inter) if (a1 + a2 - inter) > 0 else 0
            if iou > 0.15 and iou > best_iou:
                tr, best_iou = cand, iou

        # 2. Match by small displacement if seen recently (missed <= 3) and appearance matches
        if tr is None and unmatched:
            best_dist = 1e9
            for cand in unmatched:
                if cand.missed <= 3:
                    cx, cy = cand.last_center
                    dist = math.hypot(bx_c - cx, by_c - cy)
                    if dist <= 1.2 * max(bw, bh) and dist < best_dist:
                        if cand.feature is not None and feat is not None:
                            sim = reid.compute_similarity(cand.feature, feat)
                            if sim < 0.68:
                                continue
                        tr, best_dist = cand, dist

        if tr is None:
            # Only start a new track if detection is confident (>= 0.55) to avoid false positives
            if h["conf"] >= 0.55:
                tr = Track(next_id, h["box"], t_sec, frame_idx, feat, crop, is_cap, h["conf"])
                next_id += 1
                active_tracks.append(tr)
        else:
            unmatched.remove(tr)
            tr.hits += 1
            tr.missed = 0
            tr.box = h["box"]
            tr.last_center = (bx_c, by_c)
            tr.end_t = t_sec
            tr.end_frame = frame_idx
            tr.frame_indices.add(frame_idx)
            if h["conf"] > tr.best_conf:
                tr.best_conf = h["conf"]
                if feat is not None:
                    tr.feature = feat
                    tr.crop = crop

    keep = []
    for tr in active_tracks:
        if tr in unmatched:
            tr.missed += 1
        if tr.missed <= 8:
            keep.append(tr)
        else:
            if tr.hits >= 2 and tr.best_conf >= 0.60:
                finished_tracks.append(tr)
    active_tracks = keep
    frame_idx += 1

for tr in active_tracks:
    if tr.hits >= 2 and tr.best_conf >= 0.60:
        finished_tracks.append(tr)

cap.release()

print(f"\n--- TRACKS WITH CONF >= 0.60 ---")
for tr in finished_tracks:
    print(f"Track #{tr.id}: t={tr.start_t}s - {tr.end_t}s (frames {tr.start_frame}-{tr.end_frame}), hits={tr.hits}, best_conf={tr.best_conf:.2f}")

# Cluster into subjects
subjects = []
tracks = sorted(finished_tracks, key=lambda t: t.start_t)
for tr in tracks:
    merged = False
    for sub in subjects:
        if sub["frame_indices"] & tr.frame_indices:
            continue
        gap = tr.start_t - sub["last_seen_sec"]
        sim = reid.compute_similarity(sub.get("feature"), tr.feature)
        dist = math.hypot(tr.first_center[0] - sub["last_center"][0], tr.first_center[1] - sub["last_center"][1])
        
        is_high_reid = (sim >= 0.76) and (0 <= gap <= 8.0) and (sub["is_cap"] == tr.is_cap)
        is_continuous = (0 <= gap <= 1.5) and (dist < 180.0) and (sim >= 0.65 or sub.get("feature") is None or tr.feature is None)
        is_jitter = (gap < 0) and (dist < 80.0)

        if is_high_reid or is_continuous or is_jitter:
            sub["tracks"].append(tr)
            sub["frame_indices"].update(tr.frame_indices)
            sub["first_seen_sec"] = min(sub["first_seen_sec"], tr.start_t)
            sub["last_seen_sec"] = max(sub["last_seen_sec"], tr.end_t)
            sub["last_center"] = tr.last_center
            sub["total_hits"] += tr.hits
            if tr.best_conf > sub["best_conf"]:
                sub["best_conf"] = tr.best_conf
                sub["feature"] = tr.feature
                sub["crop"] = tr.crop
            merged = True
            break
    if not merged:
        subjects.append({
            "index": len(subjects) + 1,
            "tracks": [tr],
            "frame_indices": set(tr.frame_indices),
            "first_seen_sec": tr.start_t,
            "last_seen_sec": tr.end_t,
            "last_center": tr.last_center,
            "total_hits": tr.hits,
            "feature": tr.feature,
            "crop": tr.crop,
            "is_cap": tr.is_cap,
            "best_conf": tr.best_conf
        })

print(f"\n--> FINAL SUBJECTS CLUSTERED: {len(subjects)}")
for sub in subjects:
    print(f"  Đối tượng #{sub['index']}: t={sub['first_seen_sec']}s - {sub['last_seen_sec']}s (dur={sub['last_seen_sec']-sub['first_seen_sec']:.1f}s, hits={sub['total_hits']}, max_conf={sub['best_conf']:.2f}, tracks={[t.id for t in sub['tracks']]})")
