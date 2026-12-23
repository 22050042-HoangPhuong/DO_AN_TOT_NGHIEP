import cv2
from pathlib import Path
from ultralytics import YOLO
import sys
sys.path.append('helmet_app')
from core import detector

yolo_coco = YOLO('helmet_app/models/yolo11n.pt')

video_path = r'C:\Users\PC\Downloads\Tình trạng không đội mũ bảo hiểm khi tham gia giao thông còn phổ biến.mp4'
cap = cv2.VideoCapture(video_path)
fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"Video total frames: {total_frames}, fps: {fps}, duration: {total_frames/fps:.1f}s")

test_secs = [6.0, 10.0, 20.0, 35.0, 50.0, 80.0, 110.0, 134.0]

for s in test_secs:
    cap.set(cv2.CAP_PROP_POS_MSEC, s * 1000)
    ret, frame = cap.read()
    if not ret:
        continue
    h, w = frame.shape[:2]
    # 1. Custom detector (heads + plates)
    dets = detector.detect(frame, conf=0.5)
    heads = [d for d in dets if d["cls"] in (0, 1, 2)]
    plates = [d["box"] for d in dets if d["cls"] == 3]

    # 2. COCO detector for person (0), bicycle (1), motorcycle (3)
    coco_res = yolo_coco.predict(frame, classes=[0, 1, 3], conf=0.25, verbose=False)[0]
    persons = []
    vehicles = []
    for b in coco_res.boxes:
        cls_id = int(b.cls[0])
        box = [float(v) for v in b.xyxy[0]]
        conf = float(b.conf[0])
        if cls_id == 0:
            persons.append({"box": box, "conf": conf})
        else:
            vehicles.append({"cls": yolo_coco.names[cls_id], "box": box, "conf": conf})

    print(f"\n=== Time {s:.1f}s | Heads: {len(heads)}, Persons: {len(persons)}, Vehicles: {len(vehicles)}, Plates: {len(plates)} ===")
    for i, hd in enumerate(heads):
        hx1, hy1, hx2, hy2 = hd["box"]
        h_center = ((hx1 + hx2)/2, (hy1 + hy2)/2)
        # Find which person this head belongs to
        matching_person = None
        for p in persons:
            px1, py1, px2, py2 = p["box"]
            # Head center inside person box horizontally, and in upper 40% vertically
            if px1 - 20 <= h_center[0] <= px2 + 20 and py1 - 30 <= hy1 <= py1 + (py2 - py1)*0.45:
                matching_person = p
                break
        
        # Check vehicle association
        assoc_vehicle = None
        for v in vehicles:
            vx1, vy1, vx2, vy2 = v["box"]
            vw = vx2 - vx1
            if (vx1 - vw*0.35 <= h_center[0] <= vx2 + vw*0.35) and (vy1 <= hy2 + 350) and (vy2 > hy2):
                assoc_vehicle = v
                break
        
        # Check plate association
        assoc_plate = None
        for pb in plates:
            px1, py1, px2, py2 = pb
            if abs((px1+px2)/2 - h_center[0]) < (hx2-hx1)*3.5 and py1 > hy2 and (py1 - hy2) < (hy2-hy1)*15:
                assoc_plate = pb
                break

        cls_label = {0: "HELMET", 1: "NO_HELMET", 2: "CAP"}.get(hd["cls"])
        print(f"  Head {i} [{cls_label} {hd['conf']:.2f}]: box={[round(x,1) for x in hd['box']]}")
        if matching_person:
            pbox = [round(x,1) for x in matching_person['box']]
            pw = pbox[2] - pbox[0]
            ph = pbox[3] - pbox[1]
            aspect = ph / max(1.0, pw)
            # Check if this person overlaps with any vehicle
            p_has_vehicle = False
            for v in vehicles:
                vx1, vy1, vx2, vy2 = v["box"]
                # IoU or intersection between person's lower half and vehicle
                # person lower half: py1 + ph*0.4 to py2
                inter_x1 = max(pbox[0], vx1)
                inter_x2 = min(pbox[2], vx2)
                inter_y1 = max(pbox[1] + ph*0.3, vy1)
                inter_y2 = min(pbox[3], vy2)
                if inter_x2 > inter_x1 and inter_y2 > inter_y1:
                    inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
                    if inter_area > 0.15 * min(pw*ph, (vx2-vx1)*(vy2-vy1)):
                        p_has_vehicle = True
                        break
            print(f"     -> Matched Person: box={pbox}, aspect={aspect:.2f}, person_has_vehicle={p_has_vehicle}")
        else:
            print(f"     -> No matched Person box")
        print(f"     -> Assoc Vehicle: {assoc_vehicle['cls'] if assoc_vehicle else 'None'}, Assoc Plate: {'YES' if assoc_plate else 'None'}")

cap.release()
