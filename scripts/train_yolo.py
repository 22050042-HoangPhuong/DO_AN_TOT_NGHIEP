"""scripts/train_yolo.py
Huấn luyện lại mô hình YOLO nhận diện 4 lớp:
0: helmet
1: no_helmet
2: plate
3: invalid_helmet (mũ lưỡi trai, mũ vải, mũ không đạt chuẩn)
"""
import os
import sys
from ultralytics import YOLO

def train():
    data_yaml = r"d:\PhanTichVideoNganPhatHienPhatNguoiKhongDoiNon\datasets\unified_helmet_cap_plate\data.yaml"
    if not os.path.exists(data_yaml):
        print(f"Không tìm thấy: {data_yaml}")
        return

    # Khởi tạo từ checkpoint pretrained yolov8n.pt
    model = YOLO("yolov8n.pt")
    
    project_dir = r"d:\PhanTichVideoNganPhatHienPhatNguoiKhongDoiNon\runs\train"
    name = "unified_helmet_cap_plate_v1"
    
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 15
    batch = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    imgsz = int(sys.argv[3]) if len(sys.argv) > 3 else 640

    print("=" * 60)
    print(f"Bắt đầu huấn luyện mô hình YOLO với {epochs} epochs, batch={batch}, imgsz={imgsz}...")
    print(f"Cấu hình dữ liệu: {data_yaml}")
    print("=" * 60)

    results = model.train(
        data=data_yaml,
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        project=project_dir,
        name=name,
        exist_ok=True,
        workers=2,
        optimizer="AdamW",
        lr0=0.001,
        patience=10,
        save=True,
        verbose=True
    )

    print("\nHuấn luyện hoàn tất!")
    best_weight = os.path.join(project_dir, name, "weights", "best.pt")
    print(f"Trọng số tốt nhất đã lưu tại: {best_weight}")
    
    # Copy sang thư mục helmet_app/models
    dest_weight = r"d:\PhanTichVideoNganPhatHienPhatNguoiKhongDoiNon\helmet_app\models\best_cap_plate.pt"
    if os.path.exists(best_weight):
        import shutil
        shutil.copy2(best_weight, dest_weight)
        print(f"Đã sao chép sang hệ thống: {dest_weight}")

if __name__ == "__main__":
    train()
