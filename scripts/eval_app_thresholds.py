"""scripts/eval_app_thresholds.py
Đo độ chính xác của code nhận diện trong app (core/detector.py) trên tập validation
theo từng chế độ model, từng ngưỡng tin cậy, có và không có bước phân loại mũ bằng luật.

    .venv-train\\Scripts\\python scripts\\eval_app_thresholds.py

Kết quả: runs/eval/app_thresholds.csv
Một phát hiện được tính đúng khi cùng lớp với nhãn và IoU >= 0,5.
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "helmet_app"))
import config  # noqa: E402
from core import cap_classifier, detector  # noqa: E402

VALID = ROOT / "datasets" / "unified_helmet_cap_plate" / "valid"
OUT = ROOT / "runs" / "eval" / "app_thresholds.csv"
MODES = {"both": "Ghép 2 model", "best": "Chỉ YOLO11s", "best_cap": "Chỉ YOLOv8n"}
NAMES = ["doi_mu", "khong_mu", "bien_so", "mu_sai_chuan"]


def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def read_labels(path, w, h):
    boxes = []
    for line in path.read_text(encoding="utf-8").splitlines():
        v = line.split()
        if not v:
            continue
        n = [float(x) for x in v[1:]]
        if len(n) == 4:
            xc, yc, bw, bh = n
            n = [xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2]
        else:  # nhãn dạng đa giác
            n = [min(n[0::2]), min(n[1::2]), max(n[0::2]), max(n[1::2])]
        boxes.append((int(v[0]), [n[0] * w, n[1] * h, n[2] * w, n[3] * h]))
    return boxes


def count(dets, gt, stats):
    used = set()
    for d in sorted(dets, key=lambda d: -d["conf"]):
        cand = [(iou(d["box"], b), i) for i, (c, b) in enumerate(gt) if c == d["cls"] and i not in used]
        if cand and max(cand)[0] >= 0.5:
            used.add(max(cand)[1])
            stats[d["cls"]][0] += 1
        else:
            stats[d["cls"]][1] += 1
    for i, (c, _) in enumerate(gt):
        if i not in used:
            stats[c][2] += 1


def main():
    refine = cap_classifier.refine_detections
    cap_classifier.refine_detections = lambda frame, dets: dets  # tự gọi để đo cả hai cách
    stats = defaultdict(lambda: [0, 0, 0])
    images = sorted((VALID / "images").iterdir())
    for k, path in enumerate(images, 1):
        frame = cv2.imread(str(path))
        h, w = frame.shape[:2]
        gt = read_labels(VALID / "labels" / f"{path.stem}.txt", w, h)
        source = path.name.split("_")[0]
        for mode in MODES:
            for conf in config.HELMET_CONFIDENCE_OPTIONS:
                raw = detector.detect(frame, mode=mode, conf=conf)
                for use_rule, dets in ((True, refine(frame, raw)), (False, raw)):
                    for src in ("tat_ca", source):
                        per_class = defaultdict(lambda: [0, 0, 0])
                        count(dets, gt, per_class)
                        for c, values in per_class.items():
                            total = stats[(mode, conf, use_rule, src, c)]
                            for i in range(3):
                                total[i] += values[i]
        if k % 100 == 0:
            print(f"{k}/{len(images)}", flush=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8-sig") as f:
        out = csv.writer(f)
        out.writerow(["che_do", "nguong", "co_luat", "nguon", "lop", "dung", "bao_nham", "bo_sot",
                      "precision", "recall", "f1"])
        for (mode, conf, use_rule, src, c), (tp, fp, fn) in sorted(stats.items()):
            p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
            f1 = 2 * p * r / max(p + r, 1e-9)
            out.writerow([MODES[mode], conf, int(use_rule), src, NAMES[c], tp, fp, fn,
                          round(p, 3), round(r, 3), round(f1, 3)])
    print("Đã ghi", OUT)


if __name__ == "__main__":
    main()
