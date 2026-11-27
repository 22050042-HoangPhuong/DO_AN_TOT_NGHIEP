"""scripts/augment_caps.py
Tối ưu hóa và cân bằng dữ liệu huấn luyện:
1. Trích xuất các khung hình của người đội mũ lưỡi trai từ video mẫu a7c1af55f8db.mp4 và gán nhãn class 3 (invalid_helmet).
2. Tăng cường (oversampling 3x) cho toàn bộ các mẫu rider_helmet_invalid để cân bằng số lượng với class helmet.
"""
import os
import shutil
import glob
import cv2

TRAIN_IMG_DIR = r"d:\PhanTichVideoNganPhatHienPhatNguoiKhongDoiNon\datasets\unified_helmet_cap_plate\train\images"
TRAIN_LBL_DIR = r"d:\PhanTichVideoNganPhatHienPhatNguoiKhongDoiNon\datasets\unified_helmet_cap_plate\train\labels"

# 1. Trích xuất từ video mẫu a7c1af55f8db.mp4
vpath = r"d:\PhanTichVideoNganPhatHienPhatNguoiKhongDoiNon\helmet_app\data\videos\a7c1af55f8db.mp4"
cap = cv2.VideoCapture(vpath)
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720

# Danh sách khung hình và tọa độ đầu đội mũ lưỡi trai [x1, y1, x2, y2]
cap_frames = [
    (110, [576.9, 213.5, 632.6, 261.9]),
    (120, [578.4, 156.5, 633.2, 208.6]),
    (130, [607.0, 174.0, 669.0, 231.0]),
    (140, [632.0, 200.3, 692.6, 258.2]),
    (150, [644.8, 204.7, 695.2, 264.0]),
    (160, [658.3, 158.9, 720.3, 224.2]),
    (210, [693.5, 180.7, 748.6, 244.9]),
    (220, [730.3, 198.5, 786.5, 258.3]),
    (250, [771.0, 176.2, 841.6, 251.4]),
    (300, [503.9, 76.1, 560.6, 128.7]),
    (310, [501.6, 99.9, 555.5, 153.0]),
    (340, [776.2, 124.6, 840.6, 179.2]),
    (370, [690.2, 151.0, 753.0, 219.9]),
    (380, [692.7, 114.3, 756.4, 181.8]),
    (390, [669.3, 107.3, 734.0, 176.9]),
    (400, [673.5, 144.3, 743.6, 209.3]),
    (410, [720.9, 129.5, 787.8, 205.7]),
    (440, [649.2, 177.6, 708.0, 233.8]),
    (450, [669.8, 173.2, 723.3, 228.2]),
    (460, [698.3, 170.1, 755.1, 224.9]),
    (480, [773.2, 164.1, 832.9, 227.4]),
    (490, [782.2, 156.4, 844.3, 225.0])
]

print("--- Trích xuất các mẫu mũ lưỡi trai từ video mẫu ---")
added_cap_count = 0
for f_idx, box in cap_frames:
    cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
    ret, frame = cap.read()
    if not ret:
        continue
    x1, y1, x2, y2 = box
    # Chuẩn hóa YOLO: class x_c y_c w h
    xc = ((x1 + x2) / 2.0) / w
    yc = ((y1 + y2) / 2.0) / h
    bw = (x2 - x1) / w
    bh = (y2 - y1) / h

    img_name = f"sample_video_cap_f{f_idx}.jpg"
    lbl_name = f"sample_video_cap_f{f_idx}.txt"

    dst_img = os.path.join(TRAIN_IMG_DIR, img_name)
    dst_lbl = os.path.join(TRAIN_LBL_DIR, lbl_name)

    cv2.imwrite(dst_img, frame)
    with open(dst_lbl, "w", encoding="utf-8") as f:
        f.write(f"3 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")
    added_cap_count += 1

cap.release()
print(f"Đã thêm {added_cap_count} khung hình mũ lưỡi trai từ video vào tập huấn luyện.")

# 2. Oversampling cho các file có class 3 trong tập train
print("\n--- Thực hiện Oversampling (nhân bản 3x) cho các mẫu mũ lưỡi trai / mũ vải ---")
train_labels = glob.glob(os.path.join(TRAIN_LBL_DIR, "*.txt"))
cap_files = []
for lf in train_labels:
    try:
        with open(lf, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if parts and int(parts[0]) == 3:
                    cap_files.append(lf)
                    break
    except Exception:
        pass

print(f"Tìm thấy {len(cap_files)} file nhãn có chứa class 3 (invalid_helmet).")
duplicated = 0
for copy_idx in range(1, 4):
    for lf in cap_files:
        bname = os.path.splitext(os.path.basename(lf))[0]
        # Tìm ảnh tương ứng
        img_candidates = glob.glob(os.path.join(TRAIN_IMG_DIR, bname + ".*"))
        if not img_candidates:
            continue
        src_img = img_candidates[0]
        ext = os.path.splitext(src_img)[1]

        new_bname = f"{bname}_capboost_{copy_idx}"
        dst_img = os.path.join(TRAIN_IMG_DIR, new_bname + ext)
        dst_lbl = os.path.join(TRAIN_LBL_DIR, new_bname + ".txt")

        shutil.copy2(src_img, dst_img)
        shutil.copy2(lf, dst_lbl)
        duplicated += 1

print(f"Đã nhân bản thêm {duplicated} mẫu mũ lưỡi trai để cân bằng trọng số mô hình.")
