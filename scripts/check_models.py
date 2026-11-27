from ultralytics import YOLO
from pathlib import Path

models_dir = Path('helmet_app/models')
for p in models_dir.glob("*.pt"):
    try:
        m = YOLO(str(p))
        print(f"{p.name}: task={m.task}, names={m.names}")
    except Exception as e:
        print(f"{p.name}: error {e}")
