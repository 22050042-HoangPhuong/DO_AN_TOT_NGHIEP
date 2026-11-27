import cv2
import sys
import math
from pathlib import Path

sys.path.append('helmet_app')
import config
from core import detector, rider_detector, reid

video_path = r'C:\Users\PC\Downloads\Tình trạng không đội mũ bảo hiểm khi tham gia giao thông còn phổ biến.mp4'
cap = cv2.VideoCapture(video_path)
fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print(f"Running pipeline test on {total_frames} frames ({total_frames/fps:.1f}s)...")

class TestTrack:
    def __init__(self, tid, box, t_sec, frame_idx, feat, is_cap):
        self.id = tid
        self.box = box
        self.start_t = t_sec
        self.end_t = t_sec
        self.start_frame = frame_idx
        self.end_frame = frame_idx
        self.hits = 1
        self.missed = 0
        self.feature = feat
        self.is_cap = is_cap
        self.frame_indices = {frame_idx}
        self.last_center = ((box[0]+box[2])/2, (box[1]+box[3])/2)
        self.first_center = self.last_center
        self.snaps = []

tracks = []
finished_tracks = []
next_id = 1
stride = 4
frame_idx = 0

def _iou(b1, b2):
    x1, y1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    x2, y2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if not inter: return 0.0
    u = (b1[2]-b1[0])*(b1[3]-b1[1]) + (b2[2]-b2[0])*(b2[3]-b2[1]) - inter
    return inter / max(u, 1.0)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    if frame_idx % stride != 0:
        frame_idx += 1
        continue
    t_sec = frame_idx / fps

    dets = detector.detect(frame, conf=0.6)
    heads = [d for d in dets if d["cls"] in (0, 1, 2)]
    plates = [d["box"] for d in dets if d["cls"] == 3]

    if heads:
        vh_boxes, person_boxes = rider_detector.detect_traffic_objects(frame, conf=0.25)
        # Filter for genuine riders
        valid_violators = []
        for h in heads:
            if h["cls"] in (1, 2): # no_helmet or cap
                is_r, reason = rider_detector.is_riding_vehicle(h["box"], vh_boxes, plates, frame.shape, person_boxes=person_boxes)
                if is_r:
                    valid_violators.append(h)

        unmatched = list(tracks)
        for h in valid_violators:
            hx1, hy1, hx2, hy2 = map(int, h["box"])
            hc = ((hx1 + hx2)/2, (hy1 + hy2)/2)
            hw, hh = max(1, hx2 - hx1), max(1, hy2 - hy1)

            # Match with active tracks
            best_tr, best_iou = None, 0.20
            for tr in unmatched:
                score = _iou(h["box"], tr.box)
                if score > best_iou:
                    best_tr, best_iou = tr, score

            if best_tr is None and unmatched:
                best_dist = 1e9
                for tr in unmatched:
                    dist = math.hypot(hc[0] - tr.last_center[0], hc[1] - tr.last_center[1])
                    if dist < 2.5 * max(hw, hh) and dist < best_dist:
                        best_tr, best_dist = tr, dist

            crop = frame[max(0, hy1 - 10):min(frame.shape[0], hy2 + int(hh * 1.5)),
                         max(0, hx1 - int(hw * 0.3)):min(frame.shape[1], hx2 + int(hw * 0.3))]
            feat = reid.extract_feature(crop) if crop.size > 0 else None

            if best_tr is None:
                new_tr = TestTrack(next_id, h["box"], t_sec, frame_idx, feat, h["cls"] == 2)
                next_id += 1
                tracks.append(new_tr)
            else:
                unmatched.remove(best_tr)
                best_tr.hits += 1
                best_tr.missed = 0
                best_tr.box = h["box"]
                best_tr.end_t = t_sec
                best_tr.end_frame = frame_idx
                best_tr.last_center = hc
                best_tr.frame_indices.add(frame_idx)
                if feat is not None:
                    best_tr.feature = feat

        for tr in unmatched:
            tr.missed += 1

        # Flush dead tracks
        alive = []
        for tr in tracks:
            if tr.missed > 12: # ~1s missing
                if tr.hits >= 4:
                    finished_tracks.append(tr)
            else:
                alive.append(tr)
        tracks = alive

    frame_idx += 1

for tr in tracks:
    if tr.hits >= 4:
        finished_tracks.append(tr)

cap.release()

print(f"\nTotal finished tracks (hits >= 4): {len(finished_tracks)}")
for tr in finished_tracks:
    print(f"  Track #{tr.id}: time={tr.start_t:.1f}s - {tr.end_t:.1f}s, hits={tr.hits}, pos={tr.first_center} -> {tr.last_center}")

# Now test clustering:
# Tracks should only merge if:
# 1. Continuous time gap (0 <= gap <= 1.5s) AND spatial continuity (dist < 3.5 * size)
# 2. Or overlapping time with tiny spatial dist (same person detected with 2 jittered boxes)
subjects = []
for tr in sorted(finished_tracks, key=lambda x: x.start_t):
    merged = False
    for sub in subjects:
        # Check frame overlap
        if sub["frame_indices"] & tr.frame_indices:
            continue
        gap = tr.start_t - sub["last_seen_sec"]
        
        # Spatial distance between sub's last position and tr's start position
        dist = math.hypot(tr.first_center[0] - sub["last_center"][0], tr.first_center[1] - sub["last_center"][1])
        
        # Merge condition:
        # Short gap AND spatially continuous (same moving vehicle)
        if 0 <= gap <= 1.5 and dist < 250:
            sub["tracks"].append(tr)
            sub["last_seen_sec"] = max(sub["last_seen_sec"], tr.end_t)
            sub["last_center"] = tr.last_center
            sub["total_hits"] += tr.hits
            sub["frame_indices"].update(tr.frame_indices)
            merged = True
            break
            
    if not merged:
        subjects.append({
            "id": len(subjects) + 1,
            "first_seen_sec": tr.start_t,
            "last_seen_sec": tr.end_t,
            "first_center": tr.first_center,
            "last_center": tr.last_center,
            "total_hits": tr.hits,
            "frame_indices": set(tr.frame_indices),
            "tracks": [tr]
        })

print(f"\nFinal subjects clustered: {len(subjects)}")
for s in subjects:
    print(f"  Subject #{s['id']}: time={s['first_seen_sec']:.1f}s - {s['last_seen_sec']:.1f}s, tracks={len(s['tracks'])}, total_hits={s['total_hits']}")
