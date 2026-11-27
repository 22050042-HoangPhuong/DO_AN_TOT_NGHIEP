"""scripts/download_roboflow_dataset.py
Tự động tải các bộ dataset từ Roboflow Universe về thư mục datasets_raw/.
Cần có Roboflow API Key miễn phí từ: https://app.roboflow.com/settings/api
"""
import sys
import os

ROBOFLOW_DATASETS = {
    "1": {
        "name": "Mapua University (Philippines) - Có lớp rider_helmet_invalid (Nón không hợp lệ: nón lưỡi trai/vải)",
        "workspace": "mapua-university",
        "project": "motorcycle-helmet-detection-dataset",
        "version": 1
    },
    "2": {
        "name": "FPT University (Việt Nam) - 4 lớp: biển số, xe máy, có mũ, không mũ",
        "workspace": "fpt-university-9oa0t",
        "project": "helmet-hgafq",
        "version": 1
    },
    "3": {
        "name": "Yobytech (Giao thông Việt Nam)",
        "workspace": "yobytech",
        "project": "helmet-vnnb9",
        "version": 1
    },
    "4": {
        "name": "ImageProcessingWorkspace (Có biển số + Mũ bảo hiểm)",
        "workspace": "imageprocessingworkspace",
        "project": "helmet-violation-detetction-ihuwu",
        "version": 1
    },
    "5": {
        "name": "MSUIIT (Phân loại người vi phạm/không vi phạm)",
        "workspace": "msuiit-esuvy",
        "project": "helmet-dataset-jahk2",
        "version": 1
    }
}


def download_dataset(choice, api_key):
    try:
        from roboflow import Roboflow
    except ImportError:
        print("Đang cài đặt thư viện roboflow...")
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "roboflow"])
        from roboflow import Roboflow

    target = ROBOFLOW_DATASETS.get(str(choice))
    if not target:
        print("Lựa chọn không hợp lệ.")
        return

    print(f"Bắt đầu tải: {target['name']}...")
    out_dir = os.path.join(r"d:\PhanTichVideoNganPhatHienPhatNguoiKhongDoiNon\datasets_raw", target["project"])
    os.makedirs(out_dir, exist_ok=True)

    rf = Roboflow(api_key=api_key)
    project = rf.workspace(target["workspace"]).project(target["project"])
    dataset = project.version(target["version"]).download("yolov8", location=out_dir)
    print(f"Đã tải thành công về: {out_dir}")
    return dataset


if __name__ == "__main__":
    print("=== DANH SÁCH BỘ DỮ LIỆU ROBOFLOW CÓ THỂ TẢI ===")
    for k, v in ROBOFLOW_DATASETS.items():
        print(f"[{k}] {v['name']}")

    if len(sys.argv) > 2:
        download_dataset(sys.argv[1], sys.argv[2])
    else:
        print("\nCách dùng:")
        print("  python scripts/download_roboflow_dataset.py <số_thứ_tự_1-5> <YOUR_ROBOFLOW_API_KEY>")
