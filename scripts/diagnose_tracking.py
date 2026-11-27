import cv2
import sys
import math
sys.path.append('helmet_app')
import config
from core import detector, rider_detector

cap = cv2.VideoCapture('helmet_app/data/videos/676a70a0b0ce.mp4')
fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
stride = 2

frame_idx = 0
all_tracks = []
active_tracks = []
next_id = 1

print(f"FPS: {fps}, Stride: {stride}")
while True:
    ret, frame = cap.read()
    if not ret:
        break
    if frame_idx % stride != 0:
        frame_idx += 1
        continue
    
    t_sec = round(frame_idx / fps, 2)
    # Detect with conf=0.6 (or 0.8)
    raw_dets = detector.detect(frame, mode="both", conf=0.6)
    traffic_objs = rider_detector.detect_traffic_objects(frame, conf=0.10)
    vehicle_boxes, person_boxes = traffic_objs
    plate_boxes = [d["box"] for d in raw_dets if d["cls"] == config.CLS_PLATE]
    
    heads = []
    for d in raw_dets:
        if d["cls"] in (config.CLS_NO_HELMET, config.CLS_INVALID_HELMET):
            is_rider, reason = rider_detector.is_riding_vehicle(d["box"], vehicle_boxes, plate_boxes, frame.shape, person_boxes=person_boxes)
            if is_rider:
                heads.append(d)
            else:
                if frame_idx in (126, 130, 290, 292, 302, 304, 306):
                    print(f"Frame {frame_idx} (t={t_sec}): REJECTED as rider: {reason}, conf={d['conf']:.2f}")

    if frame_idx in (108, 110, 126, 130, 288, 290, 292, 302, 304, 306):
        print(f"\n--- Frame {frame_idx} (t={t_sec}) ---")
        print(f"  Heads detected ({len(heads)}): {[round(h['conf'],2) for h in heads]}")
        print(f"  Active tracks ({len(active_tracks)}): {[(t['id'], t['hits'], t['missed'], [round(x,1) for x in t['last_box']]) for t in active_tracks]}")

    unmatched = list(active_tracks)
    for h in heads:
        tr, best_iou = None, 0.0
        bx1, by1, bx2, by2 = h["box"]
        bx_c, by_c = (bx1 + bx2)/2, (by1 + by2)/2
        bw, bh = max(bx2 - bx1, 1), max(by2 - by1, 1)

        for cand in unmatched:
            xx1 = max(cand['box'][0], bx1)
            yy1 = max(cand['box'][1], by1)
            xx2 = min(cand['box'][2], bx2)
            yy2 = min(cand['box'][3], by2)
            iw = max(0.0, xx2 - xx1)
            ih = max(0.0, yy2 - yy1)
            inter = iw * ih
            a1 = (cand['box'][2] - cand['box'][0]) * (cand['box'][3] - cand['box'][1])
            a2 = (bx2 - bx1) * (by2 - by1)
            iou = inter / (a1 + a2 - inter) if (a1 + a2 - inter) > 0 else 0
            if iou > 0.15 and iou > best_iou:
                tr, best_iou = cand, iou

        if tr is None and unmatched:
            best_dist = 1e9
            for cand in unmatched:
                cx, cy = cand['last_center']
                dist = math.hypot(bx_c - cx, by_c - cy)
                if dist < 2.5 * max(bw, bh) and dist < best_dist:
                    tr, best_dist = cand, dist
                    if frame_idx in (126, 130, 290, 292, 302, 304, 306):
                        print(f"  MATCHED VIA DISTANCE: track {cand['id']}, dist={dist:.1f} < {2.5*max(bw, bh):.1f}")

        if tr is None and len(heads) == 1 and len(unmatched) == 1:
            cx, cy = unmatched[0]['last_center']
            dist = math.hypot(bx_c - cx, by_c - cy)
            if dist < 2.5 * max(bw, bh):
                tr = unmatched[0]
                if frame_idx in (126, 130, 290, 292, 302, 304, 306):
                    print(f"  MATCHED VIA SINGLE CANDIDATE: track {unmatched[0]['id']}, dist={dist:.1f}")

        if tr is None:
            new_tr = {
                'id': next_id,
                'start_f': frame_idx,
                'start_t': t_sec,
                'end_f': frame_idx,
                'end_t': t_sec,
                'box': h['box'],
                'last_box': h['box'],
                'last_center': (bx_c, by_c),
                'first_center': (bx_c, by_c),
                'hits': 1,
                'missed': 0
            }
            next_id += 1
            active_tracks.append(new_tr)
            all_tracks.append(new_tr)
            if frame_idx in (126, 130, 290, 292, 302, 304, 306):
                print(f"  CREATED NEW TRACK {new_tr['id']}")
        else:
            unmatched.remove(tr)
            tr['hits'] += 1
            tr['missed'] = 0
            tr['box'] = h['box']
            tr['last_box'] = h['box']
            tr['last_center'] = (bx_c, by_c)
            tr['end_f'] = frame_idx
            tr['end_t'] = t_sec

    keep = []
    for tr in active_tracks:
        if tr in unmatched:
            tr['missed'] += 1
        if tr['missed'] <= 15:
            keep.append(tr)
    active_tracks = keep

    frame_idx += 1

cap.release()

print("\n--- ALL TRACKS SUMMARY ---")
for tr in all_tracks:
    print(f"Track {tr['id']}: frames {tr['start_f']}-{tr['end_f']} (t={tr['start_t']}s - {tr['end_t']}s), hits={tr['hits']}")
