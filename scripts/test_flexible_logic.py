import sys
from pathlib import Path
sys.path.insert(0, str(Path("helmet_app").resolve()))
import cv2
import config
from core import detector

# Test rider check function
def is_riding_vehicle_flexible(head_box, vehicle_boxes, plate_boxes, frame_shape=None, person_boxes=None):
    hx1, hy1, hx2, hy2 = head_box
    hx_c = (hx1 + hx2) / 2.0
    hy_c = (hy1 + hy2) / 2.0
    hw = max(1.0, hx2 - hx1)
    hh = max(1.0, hy2 - hy1)

    # 1. Trực tiếp có biển số xe ở phía dưới -> 100% người đi xe máy
    for pb in plate_boxes:
        px1, py1, px2, py2 = pb
        px_c = (px1 + px2) / 2.0
        dy = py1 - hy2
        dx = abs(px_c - hx_c)
        if dy >= -20 and dy <= 15 * hh and dx <= max(hw * 3.5, (px2 - px1) * 3.0):
            return True, "Trục đầu gắn liền với biển số xe"

    # 2. Trực tiếp có xe máy (motorcycle / bicycle) bên dưới -> 100% người đi xe máy
    for vb in vehicle_boxes:
        vx1, vy1, vx2, vy2 = vb
        vw = max(1.0, vx2 - vx1)
        vh = max(1.0, vy2 - vy1)
        horiz_ok = (vx1 - vw * 0.50) <= hx_c <= (vx2 + vw * 0.50)
        vert_ok = (vy1 >= hy1 - 30) and (vy1 <= hy2 + hh * 5.0) and (vy2 > hy2)
        if horiz_ok and vert_ok:
            return True, "Người ngồi trên xe máy / phương tiện"

    # 3. Cơ chế linh động: Chỉ loại trừ khi RÕ RÀNG là người đi bộ trên vỉa hè
    is_explicit_pedestrian = False
    if person_boxes and frame_shape:
        fw = frame_shape[1]
        for pb in person_boxes:
            bx1, by1, bx2, by2 = pb
            bx_c = (bx1 + bx2) / 2.0
            if bx1 <= hx_c <= bx2 and by1 <= hy_c <= (by1 + (by2 - by1) * 0.4):
                pw = max(1.0, bx2 - bx1)
                ph = max(1.0, by2 - by1)
                aspect = ph / pw
                if aspect > 2.4 and (bx_c < fw * 0.15 or bx_c > fw * 0.85):
                    is_explicit_pedestrian = True

    if is_explicit_pedestrian:
        return False, "Người đi bộ đứng trên vỉa hè"

    return True, "Đối tượng điều khiển phương tiện trên làn đường di chuyển (Linh động)"

# Test on 4fef8817cda0.mp4 at frame 940
head_940 = [984.07, 281.76, 1138.91, 404.27]
is_r, reason = is_riding_vehicle_flexible(head_940, [], [], (720, 1280))
print("Frame 940 test:", is_r, "->", reason)
