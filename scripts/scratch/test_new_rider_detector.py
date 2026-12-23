import cv2
import sys
from pathlib import Path
from ultralytics import YOLO

sys.path.append('helmet_app')
import config
from core import detector

yolo_coco = YOLO('helmet_app/models/yolo11n.pt')

def is_riding_vehicle_v4(head_box, vehicle_boxes, person_boxes, plate_boxes, frame_shape):
    hx1, hy1, hx2, hy2 = head_box
    hx_c = (hx1 + hx2) / 2.0
    hy_c = (hy1 + hy2) / 2.0
    hw = max(1.0, hx2 - hx1)
    hh = max(1.0, hy2 - hy1)
    fh, fw = frame_shape[:2] if frame_shape else (1080, 1920)

    # 1. Biển số xe phía dưới
    for pb in plate_boxes:
        px1, py1, px2, py2 = pb
        px_c = (px1 + px2) / 2.0
        pw = max(1.0, px2 - px1)
        dy = py1 - hy2
        dx = abs(px_c - hx_c)
        if dy >= -20 and dy <= 12 * hh and dx <= max(hw * 3.5, pw * 3.0):
            return True, "Trục đầu gắn liền với biển số xe phía dưới"

    # 2. Thân xe máy / xe đạp trực tiếp phía dưới đầu (với ngưỡng nhạy 0.10)
    for vb in vehicle_boxes:
        vx1, vy1, vx2, vy2 = vb
        vw = max(1.0, vx2 - vx1)
        vh = max(1.0, vy2 - vy1)
        horiz_ok = (vx1 - vw * 0.40) <= hx_c <= (vx2 + vw * 0.40)
        vert_ok = (vy1 <= hy2 + hh * 4.5) and (vy2 > hy2)
        if horiz_ok and vert_ok:
            return True, "Người ngồi trên thân xe máy/phương tiện"

    # 3. Phân tích khung người (person bounding box) nếu có
    if person_boxes:
        matching_person = None
        for pb in person_boxes:
            px1, py1, px2, py2 = pb
            if (px1 - 25 <= hx_c <= px2 + 25) and (py1 - 30 <= hy1 <= py1 + (py2 - py1) * 0.50):
                matching_person = pb
                break

        if matching_person is not None:
            px1, py1, px2, py2 = matching_person
            pw = max(1.0, px2 - px1)
            ph = max(1.0, py2 - py1)
            aspect = ph / pw

            # Kiểm tra xem thân dưới của người có giao cắt với xe máy không
            for vb in vehicle_boxes:
                vx1, vy1, vx2, vy2 = vb
                vw = max(1.0, vx2 - vx1)
                vh = max(1.0, vy2 - vy1)
                inter_x1 = max(px1, vx1)
                inter_x2 = min(px2, vx2)
                inter_y1 = max(py1 + ph * 0.20, vy1)
                inter_y2 = min(py2, vy2)
                if inter_x2 > inter_x1 and inter_y2 > inter_y1:
                    inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
                    if inter_area > 0.05 * min(pw * ph, vw * vh):
                        return True, "Khung người gắn liền với xe máy"

            # Chỉ loại trừ người đi bộ khi:
            # - Đứng ven đường / vỉa hè (hx_c < 0.12 * fw hoặc hx_c > 0.80 * fw)
            # - VÀ dáng người đứng thẳng (aspect >= 1.7) hoặc chân chạm đất không có xe
            is_sidewalk = (hx_c < 0.12 * fw) or (hx_c > 0.82 * fw)
            if is_sidewalk and aspect >= 1.7 and (py2 > 0.55 * fh):
                return False, f"Người đi bộ ven đường (đứng lề đường aspect={aspect:.2f}, không có xe)"

            # Nếu ở giữa làn đường xe chạy (0.12 * fw <= hx_c <= 0.82 * fw)
            # Đối tượng đang lưu thông trên làn đường
            return True, "Người điều khiển phương tiện trên làn đường"

    # Mặc định
    return False, "Không phát hiện phương tiện hoặc dấu hiệu điều khiển xe"

# TEST
# 1. Pedestrian at 6s in Tình trạng...
f_ped = cv2.imread('scripts/frame_6s.jpg')
# 2. Rider in frame 130 in Nghệ An...
f_130 = cv2.imread('scripts/frame_130.jpg')
# 3. Rider in frame 306 in Nghệ An...
f_306 = cv2.imread('scripts/frame_306.jpg')
# 4. Dashcam boy
f_dash = cv2.imread(r'C:\Users\PC\.gemini\antigravity\brain\a16be09d-63e2-4cba-b81f-0295e3793f4e\.user_uploaded\media_1795781906443_a23635ec.jpg')

cases = [
    ("1. Pedestrian (Tình trạng 6s)", f_ped, [1661, 372, 1812, 573]),
    ("2. Rider (Nghệ An 130)", f_130, [1012, 220, 1208, 423]),
    ("3. Rider (Nghệ An 306)", f_306, [1703, 125, 1920, 418]),
    ("4. Dashcam boy", f_dash, [593, 163, 699, 265])
]

for name, img, head_box in cases:
    res = yolo_coco.predict(img, classes=[0, 1, 3], conf=0.10, verbose=False)[0]
    persons = [[float(v) for v in b.xyxy[0]] for b in res.boxes if int(b.cls[0]) == 0]
    vehicles = [[float(v) for v in b.xyxy[0]] for b in res.boxes if int(b.cls[0]) in (1, 3)]
    is_r, reason = is_riding_vehicle_v4(head_box, vehicles, persons, [], img.shape)
    print(f"{name}: is_rider={is_r} | {reason}")
