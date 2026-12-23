"""Đo OCR 1 khung (crop độ tin cậy cao nhất) so với bỏ phiếu 5 crop, trên crop thu từ pipeline thật
(scripts/collect_ablation_samples.py) và nhãn docs/metrics/ablation_data/ocr_labels.json."""
import sys, re, json
from pathlib import Path
root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root / "helmet_app")); sys.path.insert(0, str(root))
import cv2
from core import ocr
D = root / "docs/metrics/ablation_data"
clean = lambda s: re.sub(r"[^A-Z0-9]", "", (s or "").upper())
meta = {}
for f in D.glob("*.json"):
    if f.name == "ocr_labels.json": continue
    for t in json.load(open(f, encoding="utf-8")).get("ocr_tracks", []): meta[t["track"]] = t
L = json.load(open(D / "ocr_labels.json", encoding="utf-8"))["tracks"]
crop_rows, track_rows = [], []
for tk, lab in L.items():
    imgs = [cv2.imread(str(D / "ocr" / c["file"])) for c in meta[tk]["crops"]]
    singles = [clean(ocr.read_plate(i)[0]) for i in imgs]
    for s, g in zip(singles, lab["crops"]):
        if g != "?": crop_rows.append({"track": tk, "gt": g, "pred": s, "ok": s == g})
    if lab["gt"] == "?": continue
    v = clean(ocr.vote(imgs)[0])
    track_rows.append({"track": tk, "gt": lab["gt"], "mixed": lab.get("mixed", False), "n_crops": len(imgs),
                       "single_top1": singles[0], "single_ok": singles[0] == lab["gt"],
                       "vote": v, "vote_ok": v == lab["gt"],
                       "any_crop_ok": any(s == lab["gt"] for s in singles)})
    print(track_rows[-1], flush=True)
n = len(track_rows); nm = [r for r in track_rows if not r["mixed"]]
summary = {"tracks_total": len(L), "tracks_unreadable_gt": sum(1 for l in L.values() if l["gt"] == "?"),
           "tracks_evaluated": n, "tracks_evaluated_not_mixed": len(nm),
           "crops_readable_gt": len(crop_rows), "crop_exact": sum(r["ok"] for r in crop_rows),
           "top1_exact_tracks": sum(r["single_ok"] for r in track_rows), "vote_exact_tracks": sum(r["vote_ok"] for r in track_rows),
           "top1_exact_tracks_not_mixed": sum(r["single_ok"] for r in nm), "vote_exact_tracks_not_mixed": sum(r["vote_ok"] for r in nm),
           "oracle_any_crop_ok_tracks": sum(r["any_crop_ok"] for r in track_rows)}
json.dump({"summary": summary, "tracks": track_rows, "crops": crop_rows}, open(D.parent / "error_analysis/ocr_voting_ablation.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(summary)
