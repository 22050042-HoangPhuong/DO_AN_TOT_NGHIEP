"""scripts/merge_datasets.py
Hợp nhất các bộ dataset thành một dataset chuẩn hóa cho YOLO:
Classes mục tiêu:
0: helmet          (Mũ bảo hiểm đạt chuẩn)
1: no_helmet       (Đầu trần, không đội mũ)
2: plate           (Biển số xe máy)
3: invalid_helmet  (Mũ lưỡi trai, mũ vải, mũ không đạt chuẩn theo NĐ 100 & 123)

Nguồn dữ liệu:
1. Mapua_InvalidHelmet:
   - rider_half_face, rider_full_face -> 0 (helmet)
   - rider_no_helmet                  -> 1 (no_helmet)
   - rider_helmet_invalid             -> 3 (invalid_helmet)
   (Bỏ qua 'rider' là box cả người)
2. FPT_Helmet_Plate:
   - withHelmet                       -> 0 (helmet)
   - withoutHelmet                    -> 1 (no_helmet)
   - licensePlate                     -> 2 (plate)
   (Bỏ qua 'motorcycle')
3. ImageProcessing_Plate_Helmet:
   - helmet                           -> 0 (helmet)
   - no_helmet                        -> 1 (no_helmet)
   - cap                              -> 3 (invalid_helmet)
"""
import os
import shutil
import glob
import yaml

TARGET_DIR = r"d:\PhanTichVideoNganPhatHienPhatNguoiKhongDoiNon\datasets\unified_helmet_cap_plate"
RAW_BASE = r"d:\PhanTichVideoNganPhatHienPhatNguoiKhongDoiNon\datasets_raw"

CLASS_MAP = {
    # Mapua
    "mapua": {
        1: 0, # rider_full_face -> helmet
        2: 0, # rider_half_face -> helmet
        3: 3, # rider_helmet_invalid -> invalid_helmet (cap/cloth hat)
        4: 1, # rider_no_helmet -> no_helmet
    },
    # FPT
    "fpt": {
        0: 2, # licensePlate -> plate
        2: 0, # withHelmet -> helmet
        3: 1, # withoutHelmet -> no_helmet
    },
    # ImageProcessing
    "imgproc": {
        0: 3, # cap -> invalid_helmet
        1: 0, # helmet -> helmet
        3: 1, # no_helmet -> no_helmet
    }
}

def setup_dirs():
    for split in ["train", "valid"]:
        os.makedirs(os.path.join(TARGET_DIR, split, "images"), exist_ok=True)
        os.makedirs(os.path.join(TARGET_DIR, split, "labels"), exist_ok=True)

def process_dataset(ds_name, ds_type, splits, max_images_per_split=None):
    ds_dir = os.path.join(RAW_BASE, ds_name)
    if not os.path.exists(ds_dir):
        print(f"Bỏ qua {ds_name} do không tồn tại.")
        return

    mapping = CLASS_MAP[ds_type]
    print(f"\n--- Xử lý dataset: {ds_name} ({ds_type}) ---")

    for split in splits:
        target_split = "valid" if split in ["val", "valid", "test"] else "train"
        src_img_dir = os.path.join(ds_dir, split, "images")
        src_lbl_dir = os.path.join(ds_dir, split, "labels")

        if not os.path.exists(src_img_dir):
            # Thử trường hợp không có subfolder images
            src_img_dir = os.path.join(ds_dir, split)
            src_lbl_dir = os.path.join(ds_dir, split)

        if not os.path.exists(src_img_dir):
            continue

        img_files = glob.glob(os.path.join(src_img_dir, "*.jpg")) + \
                    glob.glob(os.path.join(src_img_dir, "*.png")) + \
                    glob.glob(os.path.join(src_img_dir, "*.jpeg"))

        if max_images_per_split and len(img_files) > max_images_per_split:
            img_files = img_files[:max_images_per_split]

        copied = 0
        boxes_written = 0
        for img_path in img_files:
            bname = os.path.splitext(os.path.basename(img_path))[0]
            ext = os.path.splitext(img_path)[1]
            lbl_path = os.path.join(src_lbl_dir, bname + ".txt")

            if not os.path.exists(lbl_path):
                continue

            valid_lines = []
            try:
                with open(lbl_path, "r", encoding="utf-8") as f:
                    for line in f:
                        parts = line.strip().split()
                        if not parts:
                            continue
                        orig_cid = int(parts[0])
                        if orig_cid in mapping:
                            new_cid = mapping[orig_cid]
                            valid_lines.append(f"{new_cid} " + " ".join(parts[1:]))
            except Exception:
                continue

            if not valid_lines:
                continue

            new_bname = f"{ds_type}_{bname}"
            dst_img = os.path.join(TARGET_DIR, target_split, "images", new_bname + ext)
            dst_lbl = os.path.join(TARGET_DIR, target_split, "labels", new_bname + ".txt")

            shutil.copy2(img_path, dst_img)
            with open(dst_lbl, "w", encoding="utf-8") as f:
                f.write("\n".join(valid_lines) + "\n")

            copied += 1
            boxes_written += len(valid_lines)

        print(f"[{split} -> {target_split}] Đã sao chép {copied} ảnh ({boxes_written} bounding boxes)")

def create_yaml():
    yaml_content = {
        "path": TARGET_DIR,
        "train": "train/images",
        "val": "valid/images",
        "nc": 4,
        "names": {
            0: "helmet",
            1: "no_helmet",
            2: "plate",
            3: "invalid_helmet"
        }
    }
    yaml_file = os.path.join(TARGET_DIR, "data.yaml")
    with open(yaml_file, "w", encoding="utf-8") as f:
        yaml.dump(yaml_content, f, default_flow_style=False)
    print(f"\nĐã tạo cấu hình {yaml_file}")

if __name__ == "__main__":
    setup_dirs()
    # Lấy toàn bộ Mapua (chú trọng invalid_helmet), FPT (chú trọng plate, VN), ImageProcessing (chú trọng cap)
    process_dataset("Mapua_InvalidHelmet", "mapua", ["train", "valid", "test"])
    process_dataset("FPT_Helmet_Plate", "fpt", ["train", "valid", "test"])
    process_dataset("ImageProcessing_Plate_Helmet", "imgproc", ["train", "valid"])
    create_yaml()
