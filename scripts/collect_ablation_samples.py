"""Thu mẫu để đo OCR bỏ phiếu và bộ lọc người lái: chạy Analyzer thật (record_results=False cho CSDL),
ghi lại (a) mọi ứng viên đầu trần cùng quyết định của is_violation, (b) crop biển số theo từng track.
Dùng: python scripts/collect_ablation_samples.py <video> <tên> [stride]"""
import sys, json
from pathlib import Path
root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root / "helmet_app"))
import cv2
import config
from core import pipeline, rider_detector

video, name = sys.argv[1], sys.argv[2]
stride = int(sys.argv[3]) if len(sys.argv) > 3 else 4
out = root / "docs/metrics/ablation_data"
(out / "rider").mkdir(exist_ok=True, parents=True); (out / "ocr").mkdir(exist_ok=True, parents=True)

cands = []
cur = {"frame": 0, "img": None}
_orig = rider_detector.is_violation
def logged(head_box, person_boxes, moto_boxes, plate_boxes=None):
    ok, reason = _orig(head_box, person_boxes, moto_boxes, plate_boxes=plate_boxes)
    f = cur["img"]; x1, y1, x2, y2 = map(int, head_box); w, h = x2 - x1, y2 - y1
    X1, Y1 = max(0, x1 - 2 * w), max(0, y1 - int(1.0 * h)); X2, Y2 = min(f.shape[1], x2 + 2 * w), min(f.shape[0], y2 + int(5 * h))
    crop = f[Y1:Y2, X1:X2].copy(); cv2.rectangle(crop, (x1 - X1, y1 - Y1), (x2 - X1, y2 - Y1), (0, 0, 255), 2)
    cid = f"{name}_f{cur['frame']}_{len(cands)}"
    cv2.imwrite(str(out / "rider" / f"{cid}.jpg"), crop)
    cands.append({"id": cid, "frame": cur["frame"], "accepted": bool(ok), "reason": reason})
    return ok, reason
pipeline.rider_detector = rider_detector
rider_detector.is_violation = logged

an = pipeline.Analyzer("ablation_tmp", config.DETECT_MODE, config.HELMET_DEFAULT_CONF, record_results=False)
# record_results=False không giữ crop biển số -> bật riêng cho phần thu mẫu OCR, không ghi CSDL
an.record_results = True
an.ev_dir = out / "_tmp"; an.ev_dir.mkdir(exist_ok=True)
cap = cv2.VideoCapture(video); idx = 0
while True:
    ok, fr = cap.read()
    if not ok: break
    if idx % stride == 0:
        cur["frame"], cur["img"] = idx, fr
        an.process(fr, idx / 25.0, idx)
    idx += 1
an._flush(final=True)
tracks = an.finished_tracks
ocr_rows = []
for tr in tracks:
    if tr.hits < config.MIN_HITS or not tr.plate_crops: continue
    files = []
    for k, (c, crop) in enumerate(tr.plate_crops):
        fn = f"{name}_t{tr.id}_{k}.jpg"; cv2.imwrite(str(out / "ocr" / fn), crop); files.append({"file": fn, "det_conf": round(float(c), 3)})
    ocr_rows.append({"track": f"{name}_t{tr.id}", "hits": tr.hits, "crops": files})
json.dump({"video": video, "stride": stride, "rider_candidates": cands, "ocr_tracks": ocr_rows},
          open(out / f"{name}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(name, "candidates", len(cands), "accepted", sum(c["accepted"] for c in cands), "ocr_tracks", len(ocr_rows))
