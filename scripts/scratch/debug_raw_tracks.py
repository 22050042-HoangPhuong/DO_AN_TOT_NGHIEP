import cv2
import sys
import math
from pathlib import Path

sys.path.append('helmet_app')
import config
from core import detector, rider_detector

video_path = r'helmet_app/data/videos/676a70a0b0ce.mp4'
cap = cv2.VideoCapture(video_path)
fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

class MiniTrack:
    def __init__(self, tid, box, t, f):
        self.id = tid
        self.box = box
        self.start_t = t
        self.end_t = t
        self.start_f = f
        self.end_f = f
        self.hits = 1
        self.missed = 0
        self.first_center = ((box[0]+box[2])/2, (box[1]+box[3])/2)
        self.last_center = self.first_center

tracks = []
finished = []
next_id = 1

def _iou(b1, b2):
    x1, y1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    x2, y2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if not inter: return 0.0
    u = (b1[2]-b1[0])*(b1[3]-b1[1]) + (b2[2]-b2[0])*(b2[3]-b2[1]) - inter
    return inter / max(u, 1.0)

f_idx = 0
while True:
    ret, frame = cap.read()
    if not ret: break
    if f_idx % 2 != 0:
        f_idx += 1
        continue
    t_sec = f_idx / fps
    dets = detector.detect(frame, mode="both", conf=0.8)
    raw_heads = [d for d in dets if d["cls"] in (1, 2)]
    plates = [d["box"] for d in dets if d["cls"] == 3]

    heads = []
    if raw_heads:
        vh_boxes, person_boxes = rider_detector.detect_traffic_objects(frame)
        for h in raw_heads:
            is_r, reason = rider_detector.is_riding_vehicle(h["box"], vh_boxes, plates, frame.shape, person_boxes=person_boxes)
            if is_r:
                heads.append(h)

    unmatched = list(tracks)
    for h in sorted(heads, key=lambda d: -d["conf"]):
        tr, best_iou = None, 0.0
        bx1, by1, bx2, by2 = h["box"]
        bxc, byc = (bx1+bx2)/2, (by1+by2)/2
        bw, bh = bx2-bx1, by2-by1

        for cand in unmatched:
            iou = _iou(cand.box, h["box"])
            if iou > 0.15 and iou > best_iou:
                tr, best_iou = cand, iou

        if tr is None and unmatched:
            best_dist = 1e9
            for cand in unmatched:
                cx, cy = cand.last_center
                d = math.hypot(bxc - cx, byc - cy)
                if d < 2.5 * max(bw, bh) and d < best_dist:
                    tr, best_dist = cand, d

        if tr is None and len(heads) == 1 and len(unmatched) == 1:
            cx, cy = unmatched[0].last_center
            d = math.hypot(bxc - cx, byc - cy)
            if d < 2.5 * max(bw, bh):
                tr = unmatched[0]

        if tr is None:
            new_tr = MiniTrack(next_id, h["box"], t_sec, f_idx)
            next_id += 1
            tracks.append(new_tr)
        else:
            unmatched.remove(tr)
            tr.hits += 1
            tr.missed = 0
            tr.box = h["box"]
            tr.last_center = (bxc, byc)
            tr.end_t = t_sec
            tr.end_f = f_idx

    for tr in unmatched:
        tr.missed += 1

    alive = []
    for tr in tracks:
        if tr.missed > 15:
            if tr.hits >= 2:
                finished.append(tr)
        else:
            alive.append(tr)
    tracks = alive
    f_idx += 1

for tr in tracks:
    if tr.hits >= 2:
        finished.append(tr)

cap.release()

print(f"\nTotal finished tracks: {len(finished)}")
for tr in finished:
    print(f"Track #{tr.id}: start={tr.start_t:.2f}s (f={tr.start_f}) -> end={tr.end_t:.2f}s (f={tr.end_f}), hits={tr.hits}")
    print(f"  first_center={[round(x,1) for x in tr.first_center]}, last_center={[round(x,1) for x in tr.last_center]}")
