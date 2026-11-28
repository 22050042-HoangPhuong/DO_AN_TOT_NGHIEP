"""core/cap_classifier.py
Mô-đun phân loại phụ (Stage-2 Head Analysis):
Hỗ trợ phân biệt giữa:
1. Mũ bảo hiểm đạt chuẩn (QCVN 2:2021/BKHCN) - Không tính vi phạm.
2. Không đội mũ bảo hiểm (đầu trần) - Vi phạm (Luật 36/2024/QH15 & NĐ 168/2024/NĐ-CP).
3. Đội mũ lưỡi trai / nón vải không đạt chuẩn - Vi phạm (Luật 36/2024/QH15 & NĐ 168/2024/NĐ-CP).

Quy tắc thẩm định:
- Ưu tiên bảo vệ mũ bảo hiểm đạt chuẩn (đặc biệt là mũ nửa đầu phổ biến ở VN để lộ tai/cổ).
- Chỉ thẩm định phân loại chi tiết cho các trường hợp đã được mô hình sơ bộ xác định là vi phạm.
"""

QUY TẮC AN TOÀN TUYỆT ĐỐI:
- Tuyệt đối không biến Mũ bảo hiểm đạt chuẩn (đặc biệt là mũ nửa đầu phổ biến ở VN để lộ tai/cổ) thành vi phạm!
- Chỉ thẩm định phân loại chi tiết (Mũ lưỡi trai vs Đầu trần) cho các trường hợp đã được mô hình xác định là vi phạm (no_helmet / invalid_helmet), hoặc trường hợp nghi vấn có vành lưỡi trai nhô rõ rệt.
"""
import cv2
import numpy as np
import config


def detect_cap_features(crop):
    """
    Phân tích vùng crop đầu để xác định có dấu hiệu đội mũ lưỡi trai / nón vải hay không:
    - Vành lưỡi trai nhô ngang/chúi về phía trước (horizontal visor protrusion).
    - Vòm mũ vải che nửa trên đầu kết hợp vành nón.
    Trả về: (is_cap: bool, conf: float, reason: str)
    """
    if crop is None or crop.size == 0:
        return False, 0.0, "Vùng ảnh trống"

    ch, cw = crop.shape[:2]
    if ch < 14 or cw < 14:
        return False, 0.0, "Kích thước quá nhỏ"

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

    aspect = cw / float(ch)

    # Vùng vành nón / trán: ch * 0.30 đến ch * 0.65
    visor_zone = gray[int(ch * 0.30):int(ch * 0.65), :]

    # 1. Phát hiện đường viền lưỡi trai nhô ra (Canny edge & horizontal lines)
    edges = cv2.Canny(visor_zone, 40, 120)
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (int(max(5, cw * 0.25)), 1))
    horizontal_edges = cv2.morphologyEx(edges, cv2.MORPH_OPEN, horizontal_kernel)
    has_visor_line = np.sum(horizontal_edges > 0) > 3

    # 2. Kiểm tra độ nhô ngang của vành nón
    # Mũ lưỡi trai nhìn nghiêng thường có độ rộng ngang vượt trội so với chiều cao vòm đầu
    is_wide_visor = (aspect > 1.05 and has_visor_line) or (aspect > 1.25)

    # 3. Phân tích màu da: mũ lưỡi trai thì mặt/gáy lộ nhiều nhưng nửa trên đỉnh đầu là vải nón
    lower_skin = np.array([0, 25, 45], dtype=np.uint8)
    upper_skin = np.array([25, 210, 255], dtype=np.uint8)
    skin_mask = cv2.inRange(hsv, lower_skin, upper_skin)

    top_skin = np.sum(skin_mask[:int(ch * 0.4), :] > 0) / (cw * int(ch * 0.4) + 1e-5)
    bot_skin = np.sum(skin_mask[int(ch * 0.5):, :] > 0) / (cw * (ch - int(ch * 0.5)) + 1e-5)

    # Mũ lưỡi trai: Đỉnh đầu KHÔNG PHẢI da (top_skin < 0.25), nhưng mặt/cổ phía dưới lộ da (bot_skin > 0.15)
    has_cap_crown = (top_skin < 0.25) and (bot_skin > 0.15)

    score = 0.0
    reasons = []

    if has_visor_line and is_wide_visor:
        score += 0.50
        reasons.append("Phát hiện vành lưỡi trai nhô ngang")
    elif is_wide_visor:
        score += 0.30
        reasons.append("Tỷ lệ vành nón vươn ngang")

    if has_cap_crown:
        score += 0.35
        reasons.append("Vòm nón che đỉnh đầu, hở vùng mặt")

    is_cap = (score >= 0.55)
    reason_str = ", ".join(reasons) if reasons else "Không có dấu hiệu mũ lưỡi trai"
    return is_cap, min(1.0, score), reason_str


def refine_detections(frame, detections):
    """
    Rà soát các đối tượng phát hiện:
    - Giữ nguyên Mũ bảo hiểm đạt chuẩn (CLS_HELMET) - TUYỆT ĐỐI không chuyển thành vi phạm!
    - Với các đối tượng vi phạm (CLS_NO_HELMET hoặc CLS_INVALID_HELMET), phân loại chi tiết
      xem đối tượng đang đội mũ lưỡi trai/mũ vải hay để đầu trần.
    """
    refined = []
    h_frame, w_frame = frame.shape[:2]

    for d in detections:
        cls_id = d.get("cls")
        box = d["box"]
        x1 = max(0, int(box[0]))
        y1 = max(0, int(box[1]))
        x2 = min(w_frame, int(box[2]))
        y2 = min(h_frame, int(box[3]))
        crop = frame[y1:y2, x1:x2] if (x2 > x1 and y2 > y1) else None

        # Trường hợp 1: CLS_HELMET (mũ bảo hiểm chuẩn)
        if cls_id == config.CLS_HELMET:
            # TUYỆT ĐỐI KHÔNG chuyển mũ bảo hiểm chuẩn thành vi phạm!
            # Mũ nửa đầu đạt chuẩn QCVN luôn để lộ cổ và tai, điều này là hoàn toàn hợp chuẩn.
            new_d = dict(d)
            new_d["is_cap"] = False
            refined.append(new_d)
            continue

        # Trường hợp 2: CLS_NO_HELMET (vi phạm không đội mũ bảo hiểm)
        elif cls_id == config.CLS_NO_HELMET:
            is_cap, cap_score, reason = detect_cap_features(crop)
            new_d = dict(d)
            if is_cap:
                # Phân loại cụ thể thành vi phạm đội mũ lưỡi trai / nón vải
                new_d["cls"] = config.CLS_INVALID_HELMET
                new_d["name"] = "invalid_helmet"
                new_d["cap_reason"] = reason
                new_d["is_cap"] = True
            else:
                new_d["is_cap"] = False
            refined.append(new_d)

        # Trường hợp 3: CLS_INVALID_HELMET (mô hình đã dự đoán là nón lưỡi trai)
        elif cls_id == config.CLS_INVALID_HELMET:
            new_d = dict(d)
            new_d["is_cap"] = True
            refined.append(new_d)

        # Trường hợp 4: Biển số (CLS_PLATE) hoặc các lớp khác
        else:
            refined.append(d)

    return refined
