"""core/rider_detector.py
Mô-đun thẩm định Stage-2: Kiểm tra người vi phạm có đang ngồi trên xe máy/mô tô hay không.
Loại trừ triệt để người đi bộ (pedestrian), người đứng ven đường hoặc không ngồi trên phương tiện.
"""
import math
import os
import threading
from pathlib import Path
from ultralytics import YOLO
import config

_traffic_model = None
_lock = threading.Lock()


def get_traffic_model():
    global _traffic_model
    if _traffic_model is None:
        with _lock:
            if _traffic_model is None:
                model_path = config.BASE_DIR / "models" / "yolo11n.pt"
                if not model_path.exists():
                    model_path = config.BASE_DIR / "models" / "yolov8n.pt"
                _traffic_model = YOLO(str(model_path))
    return _traffic_model


def detect_traffic_objects(frame, conf=0.15, return_motos=False):
    """
    Phát hiện đồng thời bằng model YOLO mặc định:
    - person (class 0)
    - bicycle (class 1)
    - car (class 2)
    - motorcycle (class 3)
    Trả về tuple: (vehicle_boxes, person_boxes) hoặc (vehicle_boxes, person_boxes, moto_boxes)
    """
    model = get_traffic_model()
    with _lock:
        res = model.predict(frame, classes=[0, 1, 2, 3], conf=conf, imgsz=640, verbose=False,
                            device=config.DEVICE or None)[0]
    vehicles = []
    persons = []
    motorcycles = []
    if res.boxes is not None and len(res.boxes) > 0:
        for b in res.boxes:
            c = int(b.cls[0])
            xyxy = [float(v) for v in b.xyxy[0]]
            if c == 0:
                persons.append(xyxy)
            elif c in (1, 3):
                motorcycles.append(xyxy)
                vehicles.append(xyxy)
            else:
                vehicles.append(xyxy)
    if return_motos:
        return vehicles, persons, motorcycles
    return vehicles, persons


def detect_road_vehicles(
        frame,
        conf=config.TRAFFIC_DEFAULT_CONFIDENCE,
        motorcycle_conf=config.TRAFFIC_DEFAULT_MOTORCYCLE_CONFIDENCE,
        imgsz=config.TRAFFIC_IMAGE_SIZE):
    """Detect cars, motorcycles, buses, and trucks for traffic-flow analysis."""
    model = get_traffic_model()
    with _lock:
        res = model.predict(
            frame, classes=[2, 3, 5, 7], conf=min(conf, motorcycle_conf),
            imgsz=imgsz, verbose=False, device=config.DEVICE or None,
        )[0]

    labels = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
    detections = []
    if res.boxes is not None:
        for box in res.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            threshold = motorcycle_conf if class_id == 3 else conf
            if confidence < threshold:
                continue
            detections.append({
                "box": [float(v) for v in box.xyxy[0]],
                "name": labels[class_id],
                "conf": confidence,
            })
    return detections


def detect_vehicles(frame, conf=0.20):
    """Duy trì tương thích ngược."""
    vehicles, _ = detect_traffic_objects(frame, conf=conf)
    return vehicles


def is_violation(no_helmet_box, person_boxes, moto_boxes, plate_boxes=None):
    """
    Logic ghép 3 mảnh ghép trên từng khung hình để phân định Người đi xe vi phạm vs Người đi bộ:
    1. Ghép Đầu vào Người: Kiểm tra xem khung no_helmet có nằm gọn ở 1/3 - nửa trên của khung person không.
    2. Ghép Người vào Xe máy: Khung person phải chồng lên (giao nhau) với khung motorcycle (overlap_x > 0 and overlap_y > 0).
    3. Loại trừ người đi bộ đi ngang qua đầu xe (tiền cảnh che xe hậu cảnh):
       - Đỉnh đầu người phải cao hơn đỉnh xe máy (đang ngồi trên yên): py1 < my1
       - Bàn chân người không thấp hơn quá nhiều so với đáy xe: py2 <= (my2 + person_height * 0.20)
       - Tương quan kích thước: Người đi bộ sát camera có chiều cao/rộng lớn hơn hẳn xe phía sau -> loại bỏ
       - Căn chỉnh trục dọc: Đầu người lái phải thẳng trục với xe máy
    """
    hx1, hy1, hx2, hy2 = no_helmet_box
    h_center_x = (hx1 + hx2) / 2.0
    h_center_y = (hy1 + hy2) / 2.0
    hw = max(1.0, hx2 - hx1)
    hh = max(1.0, hy2 - hy1)

    # 0. Ưu tiên: Biển số xe gắn liền trực tiếp dưới đầu/thân
    if plate_boxes:
        for pb in plate_boxes:
            px1, py1, px2, py2 = pb
            px_c = (px1 + px2) / 2.0
            pw = max(1.0, px2 - px1)
            dy = py1 - hy2
            dx = abs(px_c - h_center_x)
            if dy >= -20 and dy <= 12 * hh and dx <= max(hw * 3.5, pw * 3.0):
                return True, "Trục đầu gắn liền với biển số xe phía dưới"

    # 1. Ghép Đầu vào Người
    matched_person = None
    if person_boxes:
        best_overlap = 0.0
        for pb in person_boxes:
            px1, py1, px2, py2 = pb
            ph = max(1.0, py2 - py1)
            in_x = (px1 - 25 <= h_center_x <= px2 + 25)
            in_upper_body = (py1 - 20 <= h_center_y <= py1 + ph * 0.45)
            if in_x and in_upper_body:
                ov = min(hx2, px2) - max(hx1, px1)
                if ov > best_overlap:
                    best_overlap = ov
                    matched_person = pb

    # NẾU CÓ KHUNG NGƯỜI (nhìn thấy thân người):
    if matched_person is not None:
        px1, py1, px2, py2 = matched_person
        pw = max(1.0, px2 - px1)
        ph = max(1.0, py2 - py1)
        aspect = ph / pw

        # 2. Ghép Người vào Xe máy
        for mb in moto_boxes:
            mx1, my1, mx2, my2 = mb
            mw = max(1.0, mx2 - mx1)
            mh = max(1.0, my2 - my1)

            overlap_x = max(0.0, min(px2, mx2) - max(px1, mx1))
            overlap_y = max(0.0, min(py2, my2) - max(py1, my1))

            if overlap_x > 0 and overlap_y > 0:
                # 3. Lọc hình học người đi xe vs người đi bộ tiền cảnh
                # Đỉnh đầu người cao hơn đỉnh xe máy
                if py1 >= my1:
                    continue

                # Bàn chân người không thấp hơn quá nhiều so với đáy xe
                if py2 > my2 + ph * 0.20:
                    continue

                # Tương quan kích thước: Người đi bộ sát camera có kích thước to hơn hẳn xe phía sau
                scale_w = pw / mw
                scale_h = ph / mh
                if scale_w > 2.2 or scale_h > 2.5:
                    continue

                # Đầu người lái phải thẳng trục với xe máy (không lệch hẳn sang bên như người đi ngang qua)
                if not (mx1 - mw * 0.25 <= h_center_x <= mx2 + mw * 0.25):
                    continue

                return True, f"Khớp đủ bộ ba Đầu + Người + Xe máy (scale={scale_w:.2f})"

        # Thấy rõ thân người mà không thỏa mãn ghép vào xe máy -> Người đi bộ / đứng vỉa hè
        return False, f"Người đi bộ / đứng đường (thân cao {ph:.0f}px, aspect={aspect:.2f}, không có xe máy)"

    # TRƯỜNG HỢP KHÔNG TÌM THẤY KHUNG NGƯỜI (ví dụ cận cảnh hoặc COCO gom người vào xe)
    for mb in moto_boxes:
        mx1, my1, mx2, my2 = mb
        mw = max(1.0, mx2 - mx1)
        mh = max(1.0, my2 - my1)
        horiz_ok = (mx1 - mw * 0.20 <= h_center_x <= mx2 + mw * 0.20)
        vert_ok = (hy2 - 15 <= my1 <= hy2 + hh * 2.5) and (my2 > hy2)
        if horiz_ok and vert_ok:
            return True, "Xe máy nằm ngay phía dưới vùng đầu"

    return False, "Không phát hiện phương tiện giao thông gắn liền với người này"


def is_riding_vehicle(head_box, vehicle_boxes, plate_boxes=None, frame_shape=None, person_boxes=None, moto_boxes=None):
    """Duy trì tương thích ngược, chuyển tiếp trực tiếp vào logic 3 mảnh ghép is_violation."""
    target_motos = moto_boxes if (moto_boxes is not None) else vehicle_boxes
    return is_violation(head_box, person_boxes, target_motos, plate_boxes=plate_boxes)
