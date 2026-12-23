import sys
sys.path.insert(0, 'd:/PhanTichVideoNganPhatHienPhatNguoiKhongDoiNon/helmet_app')
import cv2
import config
from core import pipeline, detector
from core.store import store

print("=== RUNNING FULL RE-ID PIPELINE ON NGUY_HIEM_TEST.MP4 ===")
vpath = 'helmet_app/data/videos/nguy_hiem_test.mp4'
aid = 'test_reid_final'

# Delete old test data if exists
store.delete('violations', {'analysis_id': aid})

an = pipeline.Analyzer(aid, mode="both", conf=0.25)
cap = cv2.VideoCapture(vpath)
fps = cap.get(cv2.CAP_PROP_FPS) or 25
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
stride = 2

idx = 0
counts = {"helmet": 0, "no_helmet": 0, "plate": 0, "invalid_helmet": 0}
while True:
    ok, frame = cap.read()
    if not ok: break
    if idx % stride == 0:
        dets = an.process(frame, idx / fps, idx)
        for d in dets:
            counts[d["name"]] = counts.get(d["name"], 0) + 1
    idx += 1
cap.release()

n_vios = an.finish()
print(f"Final Test Result: {n_vios} violations, counts={counts}")

vios = store.find("violations", {"analysis_id": aid})
print(f"Subjects stored: {len(vios)}")
for v in vios:
    print(f"  [{v['subject_name']}] Type: {v['violation_type']}")
    print(f"      Timeline: {v['first_seen_sec']}s -> {v['last_seen_sec']}s (dur: {v['duration_sec']}s), Hits: {v['total_hits']}")
    print(f"      Crop Image: {v.get('crop_image')}")
    print(f"      Full Image: {v['image']}")
    print(f"      Snapshots: {len(v['snapshots'])}")
