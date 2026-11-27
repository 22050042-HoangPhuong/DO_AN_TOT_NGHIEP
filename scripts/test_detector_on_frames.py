import cv2
import sys
from pathlib import Path
sys.path.append('helmet_app')
from core import detector, rider_detector

frames = sorted(list(Path('scripts').glob("frame_*s.jpg")))
for p in frames:
    img = cv2.imread(str(p))
    dets = detector.detect(img, conf=0.5)
    vh_boxes = rider_detector.detect_vehicles(img, conf=0.25)
    heads = [d for d in dets if d["cls"] in (0, 1, 2)]
    plates = [d["box"] for d in dets if d["cls"] == 3]
    print(f"\n--- {p.name} (shape {img.shape}) ---")
    print(f"Vehicle boxes found: {len(vh_boxes)}")
    print(f"Heads found: {len(heads)}")
    for i, h in enumerate(heads):
        is_rider, reason = rider_detector.is_riding_vehicle(h["box"], vh_boxes, plates, frame_shape=img.shape)
        cls_name = {0: "helmet", 1: "no_helmet", 2: "cap"}.get(h["cls"])
        print(f"  Head {i}: cls={cls_name}, conf={h['conf']:.2f}, box={h['box']}, is_rider={is_rider} ({reason})")
