"""scripts/download_all_datasets.py
Tự động tải các bộ dataset từ Roboflow với API key:
1. Mapua University: có lớp rider_helmet_invalid (mũ không hợp lệ / mũ lưỡi trai / nón vải)
2. FPT University: biển số, xe máy, mũ bảo hiểm, không mũ (đặc trưng Việt Nam)
3. Yobytech: xe máy, mũ bảo hiểm VN
4. ImageProcessing: phát hiện vi phạm mũ và biển số
"""
import os
import sys
from dotenv import load_dotenv

load_dotenv()
api_key = os.environ.get("ROBOFLOW_API_KEY", "BFY7Llv9tg6eK17yCDCE")

print(f"Sử dụng Roboflow API Key: {api_key[:4]}...{api_key[-4:]}")

try:
    from roboflow import Roboflow
    rf = Roboflow(api_key=api_key)
except Exception as e:
    print(f"Lỗi khởi tạo Roboflow: {e}")
    sys.exit(1)

out_base = r"d:\PhanTichVideoNganPhatHienPhatNguoiKhongDoiNon\datasets_raw"
os.makedirs(out_base, exist_ok=True)

targets = [
    {
        "name": "Mapua_InvalidHelmet",
        "workspace": "mapua-university",
        "project": "motorcycle-helmet-detection-dataset",
        "desc": "Chứa nhãn rider_helmet_invalid (mũ vải, mũ lưỡi trai, vi phạm mũ)"
    },
    {
        "name": "FPT_Helmet_Plate",
        "workspace": "fpt-university-9oa0t",
        "project": "helmet-hgafq",
        "desc": "Chứa nhãn mũ, không mũ, biển số, xe máy tại Việt Nam"
    },
    {
        "name": "Yobytech_VN_Helmet",
        "workspace": "yobytech",
        "project": "helmet-vnnb9",
        "desc": "Dataset giao thông Việt Nam"
    },
    {
        "name": "ImageProcessing_Plate_Helmet",
        "workspace": "imageprocessingworkspace",
        "project": "helmet-violation-detetction-ihuwu",
        "desc": "Dataset vi phạm mũ và biển số"
    }
]

for t in targets:
    name = t["name"]
    ws = t["workspace"]
    proj_id = t["project"]
    print("=" * 60)
    print(f"Đang kiểm tra: {name} ({ws}/{proj_id}) - {t['desc']}")
    try:
        project = rf.workspace(ws).project(proj_id)
        versions = project.versions()
        print(f"Tìm thấy {len(versions)} versions.")
        if not versions:
            print("Không có version nào.")
            continue
        
        # Chọn version mới nhất hoặc version 1
        latest_version = versions[0]
        v_num = latest_version.version
        print(f"Tải version: {v_num}")
        
        dest_dir = os.path.join(out_base, name)
        if os.path.exists(dest_dir) and os.listdir(dest_dir):
            print(f"Thư mục {dest_dir} đã tồn tại, kiểm tra data.yaml...")
            yaml_path = os.path.join(dest_dir, "data.yaml")
            if os.path.exists(yaml_path):
                print(f"Đã có data.yaml tại {yaml_path}")
                continue
        
        ds = latest_version.download("yolov8", location=dest_dir)
        print(f"--> Tải thành công {name} về {dest_dir}")
    except Exception as e:
        print(f"--> Lỗi khi tải {name}: {e}")

print("=" * 60)
print("Hoàn tất tiến trình tải dataset!")
