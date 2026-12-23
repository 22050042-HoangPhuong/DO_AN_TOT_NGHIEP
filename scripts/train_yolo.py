"""scripts/train_yolo.py
Huấn luyện lại mô hình YOLO nhận diện 4 lớp:
0: helmet
1: no_helmet
2: plate
3: invalid_helmet (mũ lưỡi trai, mũ vải, mũ không đạt chuẩn)

Cách dùng (chạy từ bất kỳ thư mục nào):
    python scripts/train_yolo.py [epochs] [batch] [imgsz]
    python scripts/train_yolo.py 80 16 640 --deploy
    python scripts/train_yolo.py --model runs/train/yolo11s.pt --name so_sanh_yolo11s

Mặc định KHÔNG ghi đè mô hình đang dùng. Chỉ khi có --deploy thì mô hình cũ được
sao lưu rồi mới thay bằng best.pt vừa train.
"""
import argparse
import shutil
from datetime import datetime
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "datasets" / "unified_helmet_cap_plate"
RUNS = ROOT / "runs" / "train"
MODELS = ROOT / "helmet_app" / "models"


def build_data_yaml() -> Path:
    """data.yaml gốc ghi cứng đường dẫn, nên tạo bản tạm trỏ đúng thư mục hiện tại."""
    cfg = yaml.safe_load((DATASET / "data.yaml").read_text(encoding="utf-8"))
    cfg["path"] = str(DATASET)
    RUNS.mkdir(parents=True, exist_ok=True)
    out = RUNS / "data_local.yaml"
    out.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return out


def deploy(best: Path) -> None:
    dest = MODELS / "best_cap_plate.pt"
    if dest.exists():
        backup = MODELS / f"best_cap_plate_backup_{datetime.now():%Y%m%d_%H%M%S}.pt"
        shutil.copy2(dest, backup)
        print(f"Đã sao lưu mô hình cũ: {backup}")
    shutil.copy2(best, dest)
    print(f"Đã đưa mô hình mới vào hệ thống: {dest}")


def train() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("epochs", nargs="?", type=int, default=80)
    ap.add_argument("batch", nargs="?", type=int, default=16)
    ap.add_argument("imgsz", nargs="?", type=int, default=640)
    ap.add_argument("--model", default=str(MODELS / "yolov8n.pt"), help="trọng số khởi đầu")
    ap.add_argument("--name", default=f"cap_plate_{datetime.now():%Y%m%d_%H%M}")
    ap.add_argument("--deploy", action="store_true", help="thay mô hình đang dùng sau khi train")
    args = ap.parse_args()

    if not (DATASET / "data.yaml").exists():
        raise SystemExit(f"Không tìm thấy: {DATASET / 'data.yaml'}")

    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Thiết bị: {torch.cuda.get_device_name(0) if device == 0 else 'CPU (sẽ rất chậm)'}")

    model = YOLO(args.model)
    model.train(
        data=str(build_data_yaml()),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=device,
        project=str(RUNS),
        name=args.name,
        workers=4,
        optimizer="AdamW",
        lr0=0.001,
        patience=20,
    )

    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    print(f"Trọng số tốt nhất: {best}")
    if args.deploy:
        deploy(best)


if __name__ == "__main__":
    train()
