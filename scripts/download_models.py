import os
import gdown

out_dir = "d:/PhanTichVideoNganPhatHienPhatNguoiKhongDoiNon/helmet_app/models"
os.makedirs(out_dir, exist_ok=True)

models = [
    ("best_helmet_plate_yolo11s_DATA_1P2_OK.pt", "1m6vWYggFdVmxVGv4kp2YK_hZ6pmnAB7k"),
    ("best_helmet_plate_yolov8s.pt", "1MjCF6CZZgsCkB9gpLkXgzMrgRGvqoygz")
]

for name, fid in models:
    dest = os.path.join(out_dir, name)
    if not os.path.exists(dest):
        print(f"Downloading {name}...")
        try:
            gdown.download(id=fid, output=dest, quiet=False)
        except Exception as e:
            print(f"Failed to download {name}: {e}")
    else:
        print(f"Already exists: {name}")

print("\nFinished downloading models!")
