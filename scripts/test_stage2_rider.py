import sys
from pathlib import Path
sys.path.insert(0, str(Path("helmet_app").resolve()))
import cv2
import torch
from ultralytics import YOLO

m_vehicle = YOLO("helmet_app/models/yolo11n.pt")

def get_motorcycles(frame, conf=0.30):
    res = m_vehicle.predict(frame, classes=[1, 3], conf=conf, verbose=False)[0]
    boxes = []
    if res.boxes is not None and len(res.boxes) > 0:
        for b in res.boxes:
            boxes.append([float(v) for v in b.xyxy[0]])
    return boxes

def is_riding_vehicle(head_box, motorcycle_boxes, plate_boxes):
    """
    Stage 2: Kiểm tra xem vùng đầu vi phạm có đang ngồi trên xe máy hay không.
    Trả về: (is_riding: bool, reason: str)
    """
    hx1, hy1, hx2, hy2 = head_box
    hx_c = (hx1 + hx2) / 2.0
    hw = max(1.0, hx2 - hx1)
    hh = max(1.0, hy2 - hy1)

    # 1. Kiểm tra với các biển số xe (plate) trong frame
    for pb in plate_boxes:
        px1, py1, px2, py2 = pb
        px_c = (px1 + px2) / 2.0
        # Biển số phải ở bên dưới đầu (py1 > hy1) và trục ngang tương đối thẳng hàng
        if py1 >= hy2 - 10 and abs(px_c - hx_c) <= max(hw * 2.5, (px2 - px1) * 2.0):
            return True, "Trục đầu gắn liền với biển số xe phía dưới"

    # 2. Kiểm tra với các xe máy (motorcycle) trong frame
    for mb in motorcycle_boxes:
        mx1, my1, mx2, my2 = mb
        mw = max(1.0, mx2 - mx1)
        mh = max(1.0, my2 - my1)
        mx_c = (mx1 + mx2) / 2.0

        # Kiểm tra trục ngang: đầu nằm trong thân xe hoặc ngay sát phạm vi xe
        horiz_ok = (mx1 - mw * 0.35) <= hx_c <= (mx2 + mw * 0.35)
        # Kiểm tra trục dọc: đỉnh xe nằm dưới đỉnh đầu, và xe kéo dài xuống dưới
        vert_ok = (my1 >= hy1 - 10) and (my1 <= hy2 + hh * 3.5) and (my2 > hy2)
        if horiz_ok and vert_ok:
            return True, "Đầu ngồi trên thân xe máy"

    return False, "Không phát hiện xe máy bên dưới (người đi bộ / đứng ven đường)"

# Test on 28523e7c6dab.mp4
cap = cv2.VideoCapture("helmet_app/data/videos/28523e7c6dab.mp4")
fps = cap.get(cv2.CAP_PROP_FPS) or 25
print("Testing on 28523e7c6dab.mp4...")
for idx in [50, 100, 250, 350]:
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    if not ok:
        continue
    m_boxes = get_motorcycles(frame)
    print(f"Frame {idx} ({idx/fps:.2f}s): {len(m_boxes)} motorcycles detected")
cap.release()
