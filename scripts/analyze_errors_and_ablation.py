"""Phân tích lỗi (confusion matrix, ví dụ FP/FN), so sánh mô hình đơn và ensemble,
và phân phối nhãn theo nguồn dữ liệu trên tập validation (895 ảnh), conf mặc định của ứng dụng (0,30), IoU = 0,5."""
import sys, json, time
from pathlib import Path
from collections import defaultdict
root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root / "helmet_app")); sys.path.insert(0, str(root))
import cv2, torch
from torchvision.ops import box_iou
from core import detector
sys.path.insert(0, str(root / "scripts"))
from evaluate_ensemble_and_confidence import load_ground_truth, evaluate_predictions

CONF = float(sys.argv[1]) if len(sys.argv) > 1 else 0.30
NAMES = ["helmet", "no_helmet", "plate", "invalid_helmet"]
out = root / "docs" / "metrics" / "error_analysis"
img_dir = root / "datasets/unified_helmet_cap_plate/valid/images"
lbl_dir = root / "datasets/unified_helmet_cap_plate/valid/labels"
paths = sorted(list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png")))

def src(name): return name.split("_")[0]

data = []
for p in paths:
    img = cv2.imread(str(p))
    if img is None: continue
    data.append((p.name, img, load_ground_truth(lbl_dir / (p.stem + ".txt"), img.shape)))

# ---- 1. suy luận 3 cấu hình
modes = {"yolo11s": "yolo11s", "yolov8s_cap": "best_cap", "ensemble": "both"}
preds = {m: [] for m in modes}; lat = {}
for m, key in modes.items():
    t = time.time()
    for i, (n, img, g) in enumerate(data):
        ds = detector.detect(img, mode=key, conf=CONF)
        preds[m].append([[*d["box"], d["cls"], d["conf"]] for d in ds])
        if i % 100 == 0: print(m, i, flush=True)
    lat[m] = round((time.time() - t) / len(data) * 1000, 1)

def prf(s):
    tp, fp, fn = s["tp"], s["fp"], s["fn"]
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": round(p, 3), "recall": round(r, 3),
            "f1": round(2 * p * r / max(p + r, 1e-9), 3)}

def agg(pl, subset=None):
    tot = {c: {"tp": 0, "fp": 0, "fn": 0} for c in range(4)}
    for pr, (n, img, g) in zip(pl, data):
        if subset and src(n) != subset: continue
        s = evaluate_predictions(pr, g)
        for c in tot:
            for k in tot[c]: tot[c][k] += s[c][k]
    res = {NAMES[c]: prf(tot[c]) for c in tot}
    res["overall"] = prf({k: sum(tot[c][k] for c in tot) for k in ("tp", "fp", "fn")})
    return res

report = {"conf": CONF, "latency_ms_per_image": lat, "n_images": len(data)}
report["compare_models"] = {m: agg(preds[m]) for m in modes}
report["ensemble_by_source"] = {s: agg(preds["ensemble"], s) for s in ("fpt", "imgproc", "mapua")}

# ---- 2. confusion matrix (ensemble): ghép không phân biệt lớp theo IoU>=0,5
cm = [[0] * 5 for _ in range(5)]  # hàng: GT (4 lớp + nền), cột: dự đoán (4 lớp + nền)
ex = defaultdict(list)
for pr, (n, img, g) in zip(preds["ensemble"], data):
    pr = sorted(pr, key=lambda x: -x[5]); used = set()
    iou = box_iou(torch.tensor([p[:4] for p in pr], dtype=torch.float32), torch.tensor([x[:4] for x in g], dtype=torch.float32)) if pr and g else None
    for pi, p in enumerate(pr):
        best, bj = 0, -1
        if iou is not None:
            for j in range(len(g)):
                if j not in used and iou[pi, j] > best: best, bj = float(iou[pi, j]), j
        if bj >= 0 and best >= 0.5:
            used.add(bj); cm[int(g[bj][4])][int(p[4])] += 1
            if int(g[bj][4]) != int(p[4]): ex[f"conf_{NAMES[int(g[bj][4])]}_as_{NAMES[int(p[4])]}"].append((n, p, g[bj]))
        else:
            cm[4][int(p[4])] += 1; ex[f"FP_{NAMES[int(p[4])]}"].append((n, p, None))
    for j, x in enumerate(g):
        if j not in used:
            cm[int(x[4])][4] += 1; ex[f"FN_{NAMES[int(x[4])]}"].append((n, None, x))
report["confusion_matrix"] = {"rows_gt_cols_pred": NAMES + ["background"], "matrix": cm}
report["examples_count"] = {k: len(v) for k, v in ex.items()}

# ---- 3. phân phối nhãn theo nguồn
dist = {}
for sp in ("train", "valid"):
    d = defaultdict(lambda: {"images": 0, **{n: 0 for n in NAMES}})
    for f in (root / "datasets/unified_helmet_cap_plate" / sp / "labels").glob("*.txt"):
        s = f.name.split("_")[0]; d[s]["images"] += 1
        for l in f.read_text().splitlines():
            q = l.split()
            if q: d[s][NAMES[int(float(q[0]))]] += 1
    dist[sp] = d
report["label_distribution"] = dist
json.dump(report, open(out / "error_analysis_metrics.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

# ---- 4. ảnh ví dụ (lưới 3 ảnh mỗi nhóm)
cache = {n: img for n, img, g in data}
COL = {0: (0, 200, 0), 1: (0, 0, 255), 2: (255, 160, 0), 3: (0, 200, 255)}
def draw(n, p, g):
    im = cache[n].copy()
    if g: cv2.rectangle(im, tuple(map(int, g[:2])), tuple(map(int, g[2:4])), (255, 255, 255), 3); cv2.putText(im, "GT:" + NAMES[int(g[4])], (int(g[0]), max(int(g[1]) - 5, 15)), 0, 0.7, (255, 255, 255), 2)
    if p: cv2.rectangle(im, tuple(map(int, p[:2])), tuple(map(int, p[2:4])), COL[int(p[4])], 3); cv2.putText(im, f"{NAMES[int(p[4])]} {p[5]:.2f}", (int(p[0]), int(p[3]) + 22), 0, 0.7, COL[int(p[4])], 2)
    h = 360; return cv2.resize(im, (int(im.shape[1] * h / im.shape[0]), h))
import numpy as np
for key in ("FP_no_helmet", "FN_no_helmet", "FP_invalid_helmet", "FN_invalid_helmet", "conf_no_helmet_as_helmet", "conf_helmet_as_no_helmet", "conf_invalid_helmet_as_helmet"):
    items = ex.get(key, [])
    items = sorted(items, key=lambda t: -(t[1][5] if t[1] else 0))[:3]
    if not items: continue
    tiles = [draw(*t) for t in items]; W = sum(t.shape[1] for t in tiles)
    canvas = np.full((360, W, 3), 0, np.uint8); x = 0
    for t in tiles: canvas[:, x:x + t.shape[1]] = t; x += t.shape[1]
    if W > 1500: canvas = cv2.resize(canvas, (1500, int(360 * 1500 / W)))
    cv2.imwrite(str(out / f"{key}.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 85])
print("DONE"); print(json.dumps(report["confusion_matrix"]), report["examples_count"], lat)
