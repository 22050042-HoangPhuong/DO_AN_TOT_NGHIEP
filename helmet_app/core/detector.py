"""core/detector.py
Nạp các model YOLO và thực hiện phát hiện đối tượng:
- Chế độ "best" / "yolo11s": Sử dụng YOLO11s tối ưu độ chính xác trên dữ liệu giao thông Việt Nam (3 lớp).
- Chế độ "best_cap": Sử dụng mô hình chuyên sâu phân biệt mũ lưỡi trai / nón vải (4 lớp).
- Chế độ "both" / "ensemble": Ensemble song song cả 2 mô hình (YOLO11s + YOLOv8 Cap/Plate),
  tổng hợp phát hiện bằng Batched NMS và Cross-Class Head NMS.
- Giải quyết triệt để xung đột giữa mũ, không mũ và nón vải bằng Cross-Class Head NMS.
"""
import os
import threading
import torch
from torchvision.ops import nms, batched_nms
from ultralytics import YOLO
import config

_models = {}
_lock = threading.Lock()


def get_model(key):
    if key not in _models:
        path = config.MODEL_PATHS.get(key)
        if not path or not os.path.exists(path):
            path = config.MODEL_PATHS.get("best", config.MODEL_PATHS.get("yolo11s"))
        _models[key] = YOLO(path)
    return _models[key]


def available_models():
    return [k for k, p in config.MODEL_PATHS.items() if os.path.exists(p)]


def _run(model, frame, conf):
    r = model.predict(frame, imgsz=config.IMGSZ, conf=conf, verbose=False,
                      device=config.DEVICE or None)[0]
    b = r.boxes
    if b is None or len(b) == 0:
        return torch.zeros((0, 4)), torch.zeros(0), torch.zeros(0, dtype=torch.long)
    return b.xyxy.cpu(), b.conf.cpu(), b.cls.cpu().long()


def detect(frame, mode="both", conf=config.DEFAULT_CONF):
    """
    Phát hiện đối tượng trong frame:
    Gồm mũ bảo hiểm (0), không mũ (1), biển số (2), mũ không chuẩn (3).
    Hỗ trợ chế độ Ensemble song song đa mô hình (YOLO11s + YOLOv8 Cap/Plate).
    """
    if mode in ("both", "ensemble"):
        keys = []
        # 1. Trọng số YOLO11s (chuyên sâu biển số và mũ chuẩn/không mũ)
        p11 = config.MODEL_PATHS.get("yolo11s") or config.MODEL_PATHS.get("best")
        if p11 and os.path.exists(p11):
            keys.append("yolo11s" if "yolo11s" in config.MODEL_PATHS else "best")
        # 2. Trọng số YOLOv8 Cap/Plate (chuyên sâu mũ lưỡi trai / nón vải vi phạm)
        p_cap = config.MODEL_PATHS.get("best_cap")
        if p_cap and os.path.exists(p_cap):
            keys.append("best_cap")
        if not keys:
            keys = ["best"]
    else:
        target_key = mode if mode in config.MODEL_PATHS and os.path.exists(config.MODEL_PATHS[mode]) else "best"
        keys = [target_key]

    with _lock:
        outs = [_run(get_model(k), frame, conf) for k in keys]

    boxes = torch.cat([o[0] for o in outs])
    scores = torch.cat([o[1] for o in outs])
    classes = torch.cat([o[2] for o in outs])

    if len(boxes) == 0:
        return []

    # 1. NMS theo từng lớp để loại bỏ các box trùng nhau giữa các mô hình
    keep = batched_nms(boxes, scores, classes, 0.45)
    boxes, scores, classes = boxes[keep], scores[keep], classes[keep]

    # 2. Cross-Class Head NMS: Giải quyết xung đột giữa helmet (0), no_helmet (1), invalid_helmet (3)
    # Lớp có conf cao hơn trong cùng 1 vùng đầu sẽ được ưu tiên giữ lại
    head_mask = (classes == config.CLS_HELMET) | (classes == config.CLS_NO_HELMET) | (classes == config.CLS_INVALID_HELMET)
    plate_mask = (classes == config.CLS_PLATE)

    head_boxes, head_scores, head_classes = boxes[head_mask], scores[head_mask], classes[head_mask]
    if len(head_boxes) > 0:
        head_keep = nms(head_boxes, head_scores, 0.40)
        head_boxes = head_boxes[head_keep]
        head_scores = head_scores[head_keep]
        head_classes = head_classes[head_keep]

    plate_boxes, plate_scores, plate_classes = boxes[plate_mask], scores[plate_mask], classes[plate_mask]
    if len(plate_boxes) > 0:
        plate_keep = nms(plate_boxes, plate_scores, 0.35)
        plate_boxes = plate_boxes[plate_keep]
        plate_scores = plate_scores[plate_keep]
        plate_classes = plate_classes[plate_keep]

    all_boxes = torch.cat([head_boxes, plate_boxes])
    all_scores = torch.cat([head_scores, plate_scores])
    all_classes = torch.cat([head_classes, plate_classes])

    std_names = {0: "helmet", 1: "no_helmet", 2: "plate", 3: "invalid_helmet"}

    dets = []
    for b, s, c in zip(all_boxes, all_scores, all_classes):
        cid = int(c)
        cname = std_names.get(cid, f"class_{cid}")
        dets.append({
            "cls": cid,
            "name": cname,
            "conf": float(s),
            "box": [float(v) for v in b]
        })

    from core import cap_classifier
    return cap_classifier.refine_detections(frame, dets)
