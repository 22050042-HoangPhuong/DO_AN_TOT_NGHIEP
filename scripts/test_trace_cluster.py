import sys
from pathlib import Path
sys.path.insert(0, str(Path("helmet_app").resolve()))
import cv2
import config
from core.pipeline import Analyzer
from core import reid
import numpy as np

for vpath_str in ["helmet_app/data/videos/28523e7c6dab.mp4", "helmet_app/data/videos/4fef8817cda0.mp4"]:
    print(f"\n==========================================")
    print(f"Testing video: {vpath_str}")
    cap = cv2.VideoCapture(vpath_str)
    if not cap.isOpened():
        print("Cannot open", vpath_str)
        continue
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Total frames: {total}, FPS: {fps}")

    an = Analyzer("test_run", "both", 0.35)
    idx = 0
    stride = 2
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % stride == 0:
            an.process(frame, idx / fps, idx)
        idx += 1
    cap.release()
    an._flush(final=True)
    
    print(f"\nFinished tracks count: {len(an.finished_tracks)}")
    for i, tr in enumerate(an.finished_tracks):
        print(f"Track {i}: id={tr.id}, t=[{tr.start_t:.2f}s - {tr.end_t:.2f}s], frames=[{tr.start_frame}-{tr.end_frame}], hits={tr.hits}, best_score={tr.best_score:.2f}, feat is not None={tr.feature is not None}")

    # Now let's trace clustering
    tracks = sorted(an.finished_tracks, key=lambda tr: tr.start_t)
    subjects = []
    for tr in tracks:
        print(f"\nEvaluating track {tr.id} (t={tr.start_t:.2f}s - {tr.end_t:.2f}s, hits={tr.hits}):")
        merged = False
        for sub_idx, sub in enumerate(subjects):
            overlap_frames = sub["frame_indices"] & tr.frame_indices
            gap = tr.start_t - sub["last_seen_sec"]
            sim = reid.compute_similarity(sub.get("feature"), tr.feature)
            print(f"  vs Subject {sub_idx+1} (t={sub['first_seen_sec']:.2f}s - {sub['last_seen_sec']:.2f}s): overlap_frames={len(overlap_frames)}, gap={gap:.2f}s, sim={sim:.3f}")
            can_merge = (gap < 0) or (0 <= gap <= 3.0) or (sim >= 0.45)
            if overlap_frames:
                print(f"     -> REJECTED due to overlap_frames={len(overlap_frames)}!")
                continue
            if can_merge:
                print(f"     -> MERGED with Subject {sub_idx+1}!")
                sub["tracks"].append(tr)
                sub["frame_indices"].update(tr.frame_indices)
                sub["last_seen_sec"] = max(sub["last_seen_sec"], tr.end_t)
                merged = True
                break
            else:
                print(f"     -> CANNOT MERGE (gap={gap:.2f}s, sim={sim:.3f})")
        if not merged:
            print(f"  -> Created NEW Subject {len(subjects)+1}")
            subjects.append({
                "index": len(subjects)+1,
                "frame_indices": set(tr.frame_indices),
                "first_seen_sec": tr.start_t,
                "last_seen_sec": tr.end_t,
                "feature": tr.feature,
                "tracks": [tr]
            })

    print(f"\n===> FINAL SUBJECTS COUNT: {len(subjects)}")
