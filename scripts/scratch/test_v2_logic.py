import cv2
import sys
import math
sys.path.append('helmet_app')
import config
from core import detector, rider_detector

def is_riding_vehicle_v2(head_box, vehicle_boxes, plate_boxes, frame_shape=None, person_boxes=None):
    """
    Quy tắc phân định chặt chẽ tuyệt đối giữa Người điều khiển xe vs Người đi bộ (Pedestrian):
    ĐIỀU KIỆN TIÊN QUYẾT: Để được coi là người đi xe máy vi phạm, BẮT BUỘC phải phát hiện
    phương tiện (xe máy / xe đạp / biển số) gắn liền và đồng trục với người đó!
    Người đi bộ, người đứng đường, người qua đường dù không đội mũ bảo hiểm TUYỆT ĐỐI KHÔNG VI PHẠM!
    """
    hx1, hy1, hx2, hy2 = head_box
    hx_c = (hx1 + hx2) / 2.0
    hy_c = (hy1 + hy2) / 2.0
    hw = max(1.0, hx2 - hx1)
    hh = max(1.0, hy2 - hy1)
    fh, fw = frame_shape[:2] if frame_shape else (1080, 1920)

    # 1. Ưu tiên 1: Biển số xe trực tiếp phía dưới đầu (người ngồi trên xe có biển số)
    for pb in plate_boxes:
        px1, py1, px2, py2 = pb
        px_c = (px1 + px2) / 2.0
        pw = max(1.0, px2 - px1)
        dy = py1 - hy2
        dx = abs(px_c - hx_c)
        if dy >= -20 and dy <= 12 * hh and dx <= max(hw * 3.5, pw * 3.0):
            return True, "Trục đầu gắn liền với biển số xe phía dưới"

    # 2. Tìm khung người (person bounding box) tương ứng với đầu này
    matching_person = None
    if person_boxes:
        best_overlap = 0.0
        for pb in person_boxes:
            px1, py1, px2, py2 = pb
            # Đầu nằm ở phần trên của thân người
            if (px1 - 35 <= hx_c <= px2 + 35) and (py1 - 30 <= hy1 <= py1 + (py2 - py1) * 0.55):
                ov = min(hx2, px2) - max(hx1, px1)
                if ov > best_overlap:
                    best_overlap = ov
                    matching_person = pb

    # NẾU CÓ KHUNG NGƯỜI (nhìn thấy thân người):
    if matching_person is not None:
        px1, py1, px2, py2 = matching_person
        pw = max(1.0, px2 - px1)
        ph = max(1.0, py2 - py1)
        px_c = (px1 + px2) / 2.0
        aspect = ph / pw

        for vb in vehicle_boxes:
            vx1, vy1, vx2, vy2 = vb
            vw = max(1.0, vx2 - vx1)
            vh = max(1.0, vy2 - vy1)
            vx_c = (vx1 + vx2) / 2.0

            # Căn chỉnh trục ngang giữa đầu/thân và xe máy
            # Đầu người lái xe phải nằm trong phạm vi chiều rộng xe máy
            head_in_veh_x = (vx1 - vw * 0.20 <= hx_c <= vx2 + vw * 0.20)
            body_in_veh_x = (vx1 - vw * 0.25 <= px_c <= vx2 + vw * 0.25)
            if not (head_in_veh_x or body_in_veh_x):
                continue

            # Kiểm tra tương quan kích thước (Scale consistency):
            # Tránh người tiền cảnh đi bộ to đùng che xe hậu cảnh ở xa
            scale_ratio = pw / vw
            if scale_ratio > 2.2 or scale_ratio < 0.25:
                continue

            # Kiểm tra giao cắt giữa thân người và xe máy
            inter_x1 = max(px1, vx1)
            inter_x2 = min(px2, vx2)
            inter_y1 = max(py1 + ph * 0.25, vy1)
            inter_y2 = min(py2 + 20, vy2)
            if inter_x2 > inter_x1 and inter_y2 > inter_y1:
                inter_w = inter_x2 - inter_x1
                inter_h = inter_y2 - inter_y1
                inter_area = inter_w * inter_h
                # Xe máy giao cắt đáng kể với thân người
                if inter_w >= 0.30 * min(pw, vw) and inter_area >= 0.06 * min(pw * ph, vw * vh):
                    return True, f"Thân người gắn liền với xe máy (giao cắt {inter_w/min(pw,vw)*100:.0f}%)"

            # Xe máy nằm trực tiếp dưới vị trí ngồi của người
            if vy1 <= py2 + 25 and vy2 >= py1 + ph * 0.45:
                overlap_x = min(px2, vx2) - max(px1, vx1)
                if overlap_x >= 0.35 * min(pw, vw):
                    return True, "Xe máy nằm trực tiếp dưới vị trí người ngồi"

        # Nếu thấy rõ thân người (từ ngực/bụng xuống) mà KHÔNG CÓ XE MÁY nào gắn liền:
        # 100% LÀ NGƯỜI ĐI BỘ / ĐỨNG ĐƯỜNG (Dù ở giữa đường hay trên vỉa hè)
        if ph >= 1.8 * hh:
            return False, f"Người đi bộ / đứng đường (thân cao {ph:.0f}px, aspect={aspect:.2f}, không có xe máy)"

    # TRƯỜNG HỢP KHÔNG TÌM THẤY KHUNG NGƯỜI (ví dụ chỉ thấy góc đầu cận cảnh):
    # Kiểm tra xem có xe máy nào nằm ngay phía dưới đầu không
    for vb in vehicle_boxes:
        vx1, vy1, vx2, vy2 = vb
        vw = max(1.0, vx2 - vx1)
        vh = max(1.0, vy2 - vy1)
        # Đầu người phải nằm ngay phía trên xe
        horiz_ok = (vx1 - vw * 0.20) <= hx_c <= (vx2 + vw * 0.20)
        # Xe máy phải bắt đầu ngay sát dưới cổ (khoảng cách hy2 đến vy1 không quá 2.5 lần chiều cao đầu)
        vert_ok = (hy2 - 15 <= vy1 <= hy2 + hh * 2.5) and (vy2 > hy2)
        if horiz_ok and vert_ok:
            return True, "Xe máy nằm ngay phía dưới vùng đầu"

    # Mặc định: KHÔNG CÓ XE MÁY GẮN LIỀN -> KHÔNG PHẢI NGƯỜI ĐI XE!
    return False, "Không phát hiện phương tiện giao thông gắn liền với người này"

# Test on the images:
img1_path = r'C:/Users/PC/.gemini/antigravity/brain/a16be09d-63e2-4cba-b81f-0295e3793f4e/.user_uploaded/media_1795806058489_e06e5422.jpg'
img2_path = r'C:/Users/PC/.gemini/antigravity/brain/a16be09d-63e2-4cba-b81f-0295e3793f4e/.user_uploaded/media_1795806069063_2872f9f9.jpg'

for idx, p in enumerate([img1_path, img2_path], 1):
    f = cv2.imread(p)
    raw = detector.detect(f, mode="both", conf=0.35)
    v, pb = rider_detector.detect_traffic_objects(f, conf=0.18)
    plates = [d['box'] for d in raw if d['cls'] == config.CLS_PLATE]
    print(f"\n=== IMAGE {idx} ===")
    for d in [d for d in raw if d['cls'] in (1, 2)]:
        is_r, r = is_riding_vehicle_v2(d['box'], v, plates, f.shape, pb)
        print(f"  Head {d['name']} {d['conf']:.2f}: is_rider={is_r} | reason: {r}")
