"""scripts/download_roboflow.py
Kịch bản tự động tải các bộ dataset Roboflow về thư mục datasets_raw/.
Cần tài khoản Roboflow miễn phí và lấy API key tại: https://app.roboflow.com/settings/api
"""
import os
import sys

def download_datasets(api_key=None):
    if not api_key:
        api_key = os.environ.get("ROBOFLOW_API_KEY")

    if not api_key:
        print("Vui lòng cung cấp ROBOFLOW_API_KEY bằng biến môi trường hoặc tham số.")
        print("Ví dụ: python scripts/download_roboflow.py <YOUR_API_KEY>")
        return

    try:
        from roboflow import Roboflow
    except ImportError:
        import subprocess
        subprocess.run([sys.executable, "-m", "pip", "install", "roboflow"])
        from roboflow import Roboflow

    rf = Roboflow(api_key=api_key)
    out_dir = r"d:\PhanTichVideoNganPhatHienPhatNguoiKhongDoiNon\datasets_raw"
    os.makedirs(out_dir, exist_ok=True)

    targets = [
        ("mapua-university", "motorcycle-helmet-detection-dataset", 1, "Mapua_InvalidHelmet"),
        ("fpt-university-9oa0t", "helmet-hgafq", 1, "FPT_Helmet_Plate"),
        ("yobytech", "helmet-vnnb9", 1, "Yobytech_VN_Helmet"),
        ("imageprocessingworkspace", "helmet-violation-detetction-ihuwu", 1, "ImageProcessing_Plate_Helmet")
    ]

    for workspace, project, version, folder_name in targets:
        print(f"\n>>> Đang tải {folder_name} ({workspace}/{project} v{version})...")
        try:
            p = rf.workspace(workspace).project(project)
            v = p.version(version)
            dest = os.path.join(out_dir, folder_name)
            v.download("yolov8", location=dest)
            print(f"Đã tải thành công về: {dest}")
        except Exception as e:
            print(f"Lỗi khi tải {folder_name}: {e}")

if __name__ == "__main__":
    key = sys.argv[1] if len(sys.argv) > 1 else None
    download_datasets(key)
