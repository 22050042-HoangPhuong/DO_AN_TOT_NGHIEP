import cv2
from pathlib import Path
from ultralytics import YOLO

model = YOLO('helmet_app/models/yolo11n.pt')
ev_dir = Path('helmet_app/data/evidence/9f88d80f932d')

for sub in [1, 2]:
    print(f"\n================ SUB {sub} ================")
    snaps = sorted(list(ev_dir.glob(f"sub_{sub}_snap_*.jpg")))
    for p in snaps:
        img = cv2.imread(str(p))
        res = model.predict(img, classes=[0, 1, 3], conf=0.25, verbose=False)[0]
        persons = []
        vehicles = []
        for b in res.boxes:
            c = int(b.cls[0])
            box = [round(float(x), 1) for x in b.xyxy[0]]
            conf = float(b.conf[0])
            if c == 0:
                persons.append((box, conf))
            else:
                vehicles.append((model.names[c], box, conf))
        print(f"\n{p.name}:")
        print(f"  Persons ({len(persons)}): {persons}")
        print(f"  Vehicles ({len(vehicles)}): {vehicles}")
