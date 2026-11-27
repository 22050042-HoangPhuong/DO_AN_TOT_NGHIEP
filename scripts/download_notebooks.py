import os
import gdown

out_dir = "d:/PhanTichVideoNganPhatHienPhatNguoiKhongDoiNon/external_colab"
os.makedirs(out_dir, exist_ok=True)

notebooks = [
    ("DO_AN_TOT_NGHIEP.ipynb", "1ebrjJqqsWkR6JHtw6pn7WbySg-_iA_Xf"),
    ("TRAIN_YOLO_V11.ipynb", "1KCtUZHugmoN1dKkbS7i1UhQFea6OSocH"),
    ("TRAIN_YOLO_v8.ipynb", "1BszhqDK6eAvjKFDZs_cHuJgOb5YgMAtD"),
    ("TRAIN_DANHANH.ipynb", "1hHE1jWsk2x_vKvQloYDOUPpfnsLQD7EG"),
    ("train_license_plate_yolo11.ipynb", "1RXmeZCngmJrMDr1GzoHVucAlfL2C7A01"),
    ("helmet_detection_pipeline.ipynb", "1FvSABzsz_QBqWOoMqfSOQ0dQXVSvPM12")
]

for name, fid in notebooks:
    dest = os.path.join(out_dir, name)
    if not os.path.exists(dest):
        print(f"Downloading {name}...")
        try:
            gdown.download(id=fid, output=dest, quiet=False)
        except Exception as e:
            print(f"Failed to download {name}: {e}")
    else:
        print(f"Already exists: {name}")

print("\nFinished downloading notebooks!")
