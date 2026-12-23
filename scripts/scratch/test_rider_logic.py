import cv2
import sys
from pathlib import Path
from ultralytics import YOLO

sys.path.append('helmet_app')
from core import detector

yolo_coco = YOLO('helmet_app/models/yolo11n.pt')

def is_rider_v3(head_box, vehicle_boxes, person_boxes, plate_boxes, frame_shape):
    hx1, hy1, hx2, hy2 = head_box
    hx_c = (hx1 + hx2) / 2.0
    hy_c = (hy1 + hy2) / 2.0
    hw = max(1.0, hx2 - hx1)
    hh = max(1.0, hy2 - hy1)
    fh, fw = frame_shape[:2]

    # 1. Biển số xe phía dưới
    for pb in plate_boxes:
        px1, py1, px2, py2 = pb
        px_c = (px1 + px2) / 2.0
        pw = max(1.0, px2 - px1)
        dy = py1 - hy2
        dx = abs(px_c - hx_c)
        if dy >= -20 and dy <= 12 * hh and dx <= max(hw * 3.5, pw * 3.0):
            return True, "Trục đầu gắn liền với biển số xe phía dưới"

    # 2. Xe máy hoặc xe đạp trực tiếp phía dưới đầu
    for vb in vehicle_boxes:
        vx1, vy1, vx2, vy2 = vb
        vw = max(1.0, vx2 - vx1)
        vh = max(1.0, vy2 - vy1)
        horiz_ok = (vx1 - vw * 0.40) <= hx_c <= (vx2 + vw * 0.40)
        vert_ok = (vy1 <= hy2 + hh * 4.5) and (vy2 > hy2)
        if horiz_ok and vert_ok:
            return True, "Người ngồi trên thân xe máy/phương tiện"

    # 3. Phân tích khung người (person box)
    matching_person = None
    for pb in person_boxes:
        px1, py1, px2, py2 = pb
        # Head center within horizontal bounds of person, and in top 50%
        if (px1 - 25 <= hx_c <= px2 + 25) and (py1 - 30 <= hy1 <= py1 + (py2 - py1) * 0.50):
            matching_person = pb
            break

    if matching_person is not None:
        px1, py1, px2, py2 = matching_person
        pw = max(1.0, px2 - px1)
        ph = max(1.0, py2 - py1)
        aspect = ph / pw

        # Kiểm tra xem khung người có đè / giao cắt với xe máy không
        for vb in vehicle_boxes:
            vx1, vy1, vx2, vy2 = vb
            vw = max(1.0, vx2 - vx1)
            vh = max(1.0, vy2 - vy1)
            # Giao cắt giữa phần thân dưới của người và xe máy
            inter_x1 = max(px1, vx1)
            inter_x2 = min(px2, vx2)
            inter_y1 = max(py1 + ph * 0.25, vy1)
            inter_y2 = min(py2, vy2)
            if inter_x2 > inter_x1 and inter_y2 > inter_y1:
                inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
                if inter_area > 0.08 * min(pw * ph, vw * vh):
                    return True, "Khung người gắn liền với xe máy"

        # Nếu KHÔNG có xe máy nào giao cắt:
        # Kiểm tra dáng người đi bộ (thân đứng thẳng, aspect cao hoặc chân chạm mặt đường không có xe)
        if aspect >= 1.6:
            return False, f"Người đi bộ / đứng ven đường (dáng đứng thẳng aspect={aspect:.2f}, không có xe)"

        if py2 > 0.65 * fh and aspect >= 1.35:
            return False, f"Người đi bộ / đứng ven đường (chân chạm đất gần camera, không có xe)"

        # Trường hợp ngồi xe nhưng xe bị nắp capo ô tô che khuất (như dashcam):
        # Dáng người ngồi (aspect thấp < 1.4), ở giữa làn đường xe chạy
        if aspect < 1.4 and (0.15 * fw <= hx_c <= 0.85 * fw):
            return True, f"Người điều khiển xe máy (dáng ngồi lái xe, phương tiện bị che khuất một phần)"

    # 4. Nếu không tìm thấy person box và không có xe máy/biển số:
    return False, "Không phát hiện phương tiện hoặc dấu hiệu điều khiển xe"

# TEST 1: Dashcam cap boy
dashcam_img = cv2.imread(r'C:\Users\PC\.gemini\antigravity\brain\a16be09d-63e2-4cba-b81f-0295e3793f4e\.user_uploaded\media_1795781906443_a23635ec.jpg')
d_dets = detector.detect(dashcam_img, conf=0.5)
d_heads = [d for d in d_dets if d["cls"] in (0, 1, 2)]
d_plates = [d["box"] for d in d_dets if d["cls"] == 3]
c_res = yolo_coco.predict(dashcam_img, classes=[0, 1, 3], conf=0.25, verbose=False)[0]
d_persons = [[float(v) for v in b.xyxy[0]] for b in c_res.boxes if int(b.cls[0]) == 0]
d_vehicles = [[float(v) for v in b.xyxy[0]] for b in c_res.boxes if int(b.cls[0]) in (1, 3)]

print("=== TEST 1: Dashcam cap boy ===")
for h in d_heads:
    is_r, reason = is_rider_v3(h["box"], d_vehicles, d_persons, d_plates, dashcam_img.shape)
    print(f"  Head {h['box']}: is_rider={is_r} ({reason})")

# TEST 2: Pedestrian at 6s in news video
frame_6s = cv2.imread('scripts/frame_6s.jpg')
f6_dets = detector.detect(frame_6s, conf=0.5)
f6_heads = [d for d in f6_dets if d["cls"] in (0, 1, 2)]
f6_plates = [d["box"] for d in f6_dets if d["cls"] == 3]
c6_res = yolo_coco.predict(frame_6s, classes=[0, 1, 3], conf=0.25, verbose=False)[0]
f6_persons = [[float(v) for v in b.xyxy[0]] for b in c6_res.boxes if int(b.cls[0]) == 0]
f6_vehicles = [[float(v) for v in b.xyxy[0]] for b in c6_res.boxes if int(b.cls[0]) in (1, 3)]

print("\n=== TEST 2: Frame 6s in news video ===")
for h in f6_heads:
    is_r, reason = is_rider_v3(h["box"], f6_vehicles, f6_persons, f6_plates, frame_6s.shape)
    print(f"  Head {h['box']}: is_rider={is_r} ({reason})")

# TEST 3: Motorcycle riders at 20s
frame_20s = cv2.imread('scripts/frame_20s.jpg')
f20_dets = detector.detect(frame_20s, conf=0.5)
f20_heads = [d for d in f20_dets if d["cls"] in (0, 1, 2)]
f20_plates = [d["box"] for d in f20_dets if d["cls"] == 3]
c20_res = yolo_coco.predict(frame_20s, classes=[0, 1, 3], conf=0.25, verbose=False)[0]
f20_persons = [[float(v) for v in b.xyxy[0]] for b in c20_res.boxes if int(b.cls[0]) == 0]
f20_vehicles = [[float(v) for v in b.xyxy[0]] for b in c20_res.boxes if int(b.cls[0]) in (1, 3)]

print("\n=== TEST 3: Frame 20s in news video ===")
for h in f20_heads:
    is_r, reason = is_rider_v3(h["box"], f20_vehicles, f20_persons, f20_plates, frame_20s.shape)
    print(f"  Head {h['box']}: is_rider={is_r} ({reason})")
