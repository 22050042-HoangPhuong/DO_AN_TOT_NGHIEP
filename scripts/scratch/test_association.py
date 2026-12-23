import sys
from pathlib import Path
sys.path.insert(0, str(Path("helmet_app").resolve()))
sys.path.insert(0, str(Path("scripts").resolve()))
import cv2
from core.detector import detect
from test_stage2_rider import get_motorcycles, is_riding_vehicle

cap = cv2.VideoCapture("helmet_app/data/videos/28523e7c6dab.mp4")
fps = cap.get(cv2.CAP_PROP_FPS) or 25

for idx in [50, 100, 250, 350]:
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    if not ok:
        continue
    t_sec = idx / fps
    dets = detect(frame, "both", 0.5)
    m_boxes = get_motorcycles(frame)
    plates = [d["box"] for d in dets if d["cls"] == 2]
    heads_viol = [d for d in dets if d["cls"] in (1, 3)]
    
    print(f"\nFrame {idx} ({t_sec:.2f}s): {len(heads_viol)} violator heads found, {len(m_boxes)} motorcycles, {len(plates)} plates")
    for h in heads_viol:
        is_rider, reason = is_riding_vehicle(h["box"], m_boxes, plates)
        print(f"  Head {h['box']} (conf={h['conf']:.2f}): is_rider={is_rider} -> {reason}")

cap.release()
