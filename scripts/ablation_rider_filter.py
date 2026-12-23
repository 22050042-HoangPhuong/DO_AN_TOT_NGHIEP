"""Đo bộ lọc người lái (rider_detector.is_violation) trên mẫu có nhãn docs/metrics/ablation_data/rider_labels.json.
So sánh: KHÔNG lọc (nhận mọi đầu trần/mũ lưỡi trai) với CÓ lọc. Mẫu phân tầng -> báo cả số thô và số ước lượng có trọng số."""
import json
from pathlib import Path
root = Path(__file__).resolve().parent.parent
D = root / "docs/metrics/ablation_data"
pop = {True: 0, False: 0}
for n in ["nguyhiem", "rep964", "vidA"]:
    for c in json.load(open(D / f"{n}.json", encoding="utf-8"))["rider_candidates"]: pop[c["accepted"]] += 1
S = json.load(open(D / "rider_labels.json", encoding="utf-8"))["samples"]
n_s = {True: sum(c["accepted"] for c in S), False: sum(not c["accepted"] for c in S)}
w = {k: pop[k] / n_s[k] for k in pop}
raw = {"TP": 0, "FP": 0, "FN": 0, "TN": 0}; est = dict.fromkeys(raw, 0.0)
for c in S:
    if c["label"] == "?": continue
    k = {(True, "R"): "TP", (True, "N"): "FP", (False, "R"): "FN", (False, "N"): "TN"}[(c["accepted"], c["label"])]
    raw[k] += 1; est[k] += w[c["accepted"]]
def m(d):
    tp, fp, fn, tn = d["TP"], d["FP"], d["FN"], d["TN"]
    return {"co_loc": {"precision": tp / (tp + fp), "recall": tp / (tp + fn), "f1": 2 * tp / (2 * tp + fp + fn)},
            "khong_loc": {"precision": (tp + fn) / (tp + fn + fp + tn), "recall": 1.0,
                          "f1": 2 * (tp + fn) / (2 * (tp + fn) + fp + tn)}}
out = {"population_candidates": {"accepted": pop[True], "rejected": pop[False]}, "sample": n_s,
       "unlabelled_unclear_excluded": sum(c["label"] == "?" for c in S),
       "raw_counts": raw, "raw_metrics": m(raw),
       "weighted_estimate_counts": {k: round(v, 1) for k, v in est.items()}, "weighted_metrics": m(est)}
json.dump(out, open(D.parent / "error_analysis/rider_filter_ablation.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(json.dumps(out, ensure_ascii=False, indent=1))
