import cv2
import sys
import math
sys.path.append('helmet_app')
import config
from core import detector, rider_detector

def evaluate_rider(head_box, vehicle_boxes, plate_boxes, frame_shape, person_boxes):
    """
    Quy tắc phân định Người điều khiển xe vs Người đi bộ (Pedestrian):
    ĐIỀU KIỆN TIÊN QUYẾT: Để được coi là người đi xe máy vi phạm,
    BẮT BUỘC phải có phương tiện (xe máy, xe đạp, biển số) gắn liền với người đó!
    Người đi bộ, người đứng đường, người qua đường dù không đội mũ bảo hiểm
    tuyệt đối KHÔNG ĐƯỢC coi là vi phạm!
    """
    hx1, hy1, hx2, hy2 = head_box
    hx_c = (hx1 + hx2) / 2.0
    hy_c = (hy1 + hy2) / 2.0
    hw = max(1.0, hx2 - hx1)
    hh = max(1.0, hy2 - hy1)
    fh, fw = frame_shape[:2] if frame_shape else (1080, 1920)

    # 1. Biển số xe trực tiếp phía dưới đầu (người ngồi trên xe có biển số)
    for pb in plate_boxes:
        px1, py1, px2, py2 = pb
        px_c = (px1 + px2) / 2.0
        pw = max(1.0, px2 - px1)
        dy = py1 - hy2
        dx = abs(px_c - hx_c)
        if dy >= -20 and dy <= 12 * hh and dx <= max(hw * 3.5, pw * 3.0):
            return True, "Trục đầu gắn liền với biển số xe phía dưới"

    # 2. Tìm khung người (person box) tương ứng với đầu này
    matching_person = None
    if person_boxes:
        best_p_iou = 0.0
        for pb in person_boxes:
            px1, py1, px2, py2 = pb
            # Đầu nằm ở phần trên của thân người
            if (px1 - 35 <= hx_c <= px2 + 35) and (py1 - 30 <= hy1 <= py1 + (py2 - py1) * 0.55):
                # Tính độ bao phủ
                p_overlap = min(hx2, px2) - max(hx1, px1)
                if p_overlap > best_p_iou:
                    best_p_iou = p_overlap
                    matching_person = pb

    # NẾU CÓ KHUNG NGƯỜI:
    if matching_person is not None:
        px1, py1, px2, py2 = matching_person
        pw = max(1.0, px2 - px1)
        ph = max(1.0, py2 - py1)
        aspect = ph / pw
        px_c = (px1 + px2) / 2.0

        # Kiểm tra sự tồn tại của xe máy gắn liền với thân người:
        has_associated_vehicle = False
        best_veh_reason = ""
        
        for vb in vehicle_boxes:
            vx1, vy1, vx2, vy2 = vb
            vw = max(1.0, vx2 - vx1)
            vh = max(1.0, vy2 - vy1)
            vx_c = (vx1 + vx2) / 2.0

            # 1. Kiểm tra tỉ lệ kích thước (Depth / Scale consistency)
            # Người và xe phải ở cùng một khoảng cách (không phải người tiền cảnh to đùng che xe hậu cảnh tí hon)
            scale_ratio = pw / vw
            if scale_ratio > 2.6 or scale_ratio < 0.25:
                continue # Khác biệt cự ly sâu quá lớn (người tiền cảnh che xe nền hoặc ngược lại)

            # 2. Kiểm tra căn chỉnh trục ngang giữa người và xe
            # Đầu và thân người phải nằm tương đối thẳng trục với xe máy
            horiz_dist = abs(px_c - vx_c)
            max_allowed_hdist = max(pw * 0.9, vw * 0.9)
            if horiz_dist > max_allowed_hdist:
                continue

            # 3. Giao cắt giữa phần thân dưới của người và thân xe máy
            inter_x1 = max(px1, vx1)
            inter_x2 = min(px2, vx2)
            inter_y1 = max(py1 + ph * 0.30, vy1)
            inter_y2 = min(py2, vy2)
            if inter_x2 > inter_x1 and inter_y2 > inter_y1:
                inter_w = inter_x2 - inter_x1
                inter_h = inter_y2 - inter_y1
                inter_area = inter_w * inter_h
                # Diện tích giao nhau đủ lớn hoặc xe nằm ngay dưới mông người
                if inter_w >= 0.30 * min(pw, vw) or inter_area > 0.08 * min(pw * ph, vw * vh):
                    has_associated_vehicle = True
                    best_veh_reason = f"Thân người gắn liền với xe máy (giao cắt {inter_w/min(pw,vw)*100:.0f}% bề ngang)"
                    break

            # 4. Trường hợp xe máy nằm trực tiếp bên dưới chân/hông người (ví dụ xe máy sát đáy)
            if vy1 <= py2 + 20 and vy2 >= py1 + ph * 0.50:
                overlap_x = min(px2, vx2) - max(px1, vx1)
                if overlap_x >= 0.35 * min(pw, vw):
                    has_associated_vehicle = True
                    best_veh_reason = "Xe máy nằm trực tiếp dưới vị trí ngồi của người"
                    break

        if has_associated_vehicle:
            return True, best_veh_reason

        # NẾU KHÔNG CÓ XE MÁY GẮN LIỀN VỚI NGƯỜI:
        # Nếu thấy rõ thân người (từ ngực/thắt lưng trở xuống) mà không có xe -> 100% là người đi bộ / đứng đường!
        if ph >= 2.0 * hh:
            return False, f"Người đi bộ / đứng đường (thân người cao {ph:.0f}px, aspect={aspect:.2f}, không có xe máy)"

    # TRƯỜNG HỢP KHÔNG TÌM THẤY KHUNG NGƯỜI (chỉ thấy vùng đầu đơn lẻ):
    # Kiểm tra xem có xe máy nào nằm ngay phía dưới đầu không (khoảng cách đầu - xe)
    for vb in vehicle_boxes:
        vx1, vy1, vx2, vy2 = vb
        vw = max(1.0, vx2 - vx1)
        vh = max(1.0, vy2 - vy1)
        horiz_ok = (vx1 - vw * 0.25) <= hx_c <= (vx2 + vw * 0.25)
        # Xe máy phải bắt đầu ngay sát dưới cổ (từ hy2 đến hy2 + 2.5*hh)
        vert_ok = (hy2 - 10 <= vy1 <= hy2 + hh * 2.5) and (vy2 > hy2)
        if horiz_ok and vert_ok:
            return True, "Xe máy nằm ngay phía dưới vùng đầu đơn lẻ"

    # Mặc định: KHÔNG CÓ XE MÁY -> KHÔNG PHẢI NGƯỜI ĐIỀU KHIỂN XE!
    return False, "Không phát hiện phương tiện giao thông liên kết"

print("Function evaluate_rider defined.")

# --- RUN TESTS ---
img1_path = r'C:/Users/PC/.gemini/antigravity/brain/a16be09d-63e2-4cba-b81f-0295e3793f4e/.user_uploaded/media_1795806058489_e06e5422.jpg'
img2_path = r'C:/Users/PC/.gemini/antigravity/brain/a16be09d-63e2-4cba-b81f-0295e3793f4e/.user_uploaded/media_1795806069063_2872f9f9.jpg'

print("\n=== TEST 1: Image 1 (Woman pedestrian walking in street) ===")
f1 = cv2.imread(img1_path)
raw1 = detector.detect(f1, mode="both", conf=0.35)
v1, p1 = rider_detector.detect_traffic_objects(f1, conf=0.20)
for d in [d for d in raw1 if d['cls'] in (1, 2)]:
    is_r, r = evaluate_rider(d['box'], v1, [], f1.shape, p1)
    print(f"  Head {d['box']} (conf {d['conf']:.2f}): is_rider={is_r} | reason: {r}")

print("\n=== TEST 2: Image 2 (Man in purple walking in foreground) ===")
f2 = cv2.imread(img2_path)
raw2 = detector.detect(f2, mode="both", conf=0.35)
v2, p2 = rider_detector.detect_traffic_objects(f2, conf=0.20)
for d in [d for d in raw2 if d['cls'] in (1, 2)]:
    is_r, r = evaluate_rider(d['box'], v2, [], f2.shape, p2)
    print(f"  Head {d['box']} (conf {d['conf']:.2f}): is_rider={is_r} | reason: {r}")

print("\n=== TEST 3: Nghe An frame 90 (Man in white shirt on motorcycle) ===")
cap = cv2.VideoCapture('helmet_app/data/videos/676a70a0b0ce.mp4')
cap.set(cv2.CAP_PROP_POS_FRAMES, 90)
_, f90 = cap.read()
raw90 = detector.detect(f90, mode="both", conf=0.35)
v90, p90 = rider_detector.detect_traffic_objects(f90, conf=0.20)
for d in [d for d in raw90 if d['cls'] in (1, 2)]:
    is_r, r = evaluate_rider(d['box'], v90, [], f90.shape, p90)
    print(f"  Head {d['box']} (conf {d['conf']:.2f}): is_rider={is_r} | reason: {r}")

print("\n=== TEST 4: Nghe An frame 130 (Person in brown shirt on motorcycle) ===")
cap.set(cv2.CAP_PROP_POS_FRAMES, 130)
_, f130 = cap.read()
raw130 = detector.detect(f130, mode="both", conf=0.35)
v130, p130 = rider_detector.detect_traffic_objects(f130, conf=0.20)
for d in [d for d in raw130 if d['cls'] in (1, 2)]:
    is_r, r = evaluate_rider(d['box'], v130, [], f130.shape, p130)
    print(f"  Head {d['box']} (conf {d['conf']:.2f}): is_rider={is_r} | reason: {r}")

print("\n=== TEST 5: Nghe An frame 306 (Man in blue denim jacket on motorcycle) ===")
cap.set(cv2.CAP_PROP_POS_FRAMES, 306)
_, f306 = cap.read()
raw306 = detector.detect(f306, mode="both", conf=0.35)
v306, p306 = rider_detector.detect_traffic_objects(f306, conf=0.20)
for d in [d for d in raw306 if d['cls'] in (1, 2)]:
    is_r, r = evaluate_rider(d['box'], v306, [], f306.shape, p306)
    print(f"  Head {d['box']} (conf {d['conf']:.2f}): is_rider={is_r} | reason: {r}")
cap.release()

print("\n=== TEST 6: Tinh Trang t=6.0s (Pedestrian walking on sidewalk) ===")
cap = cv2.VideoCapture('helmet_app/data/videos/a28a4a850ba5.mp4')
cap.set(cv2.CAP_PROP_POS_FRAMES, int(6.0 * 25))
_, ft6 = cap.read()
cap.release()
raw_t6 = detector.detect(ft6, mode="both", conf=0.35)
vt6, pt6 = rider_detector.detect_traffic_objects(ft6, conf=0.20)
for d in [d for d in raw_t6 if d['cls'] in (1, 2)]:
    is_r, r = evaluate_rider(d['box'], vt6, [], ft6.shape, pt6)
    print(f"  Head {d['box']} (conf {d['conf']:.2f}): is_rider={is_r} | reason: {r}")
