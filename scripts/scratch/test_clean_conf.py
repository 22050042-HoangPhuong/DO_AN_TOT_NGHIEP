import sys
sys.path.insert(0, 'd:/PhanTichVideoNganPhatHienPhatNguoiKhongDoiNon/helmet_app')
import cv2
import config
from core import pipeline
from core.store import store

vpath = 'helmet_app/data/videos/nguy_hiem_test.mp4'
aid = 'test_clean_conf'
store.delete('violations', {'analysis_id': aid})

an = pipeline.Analyzer(aid, mode='both', conf=0.35)
cap = cv2.VideoCapture(vpath)
fps = cap.get(cv2.CAP_PROP_FPS) or 25
stride = 2

idx = 0
while True:
    ok, frame = cap.read()
    if not ok: break
    if idx % stride == 0:
        an.process(frame, idx / fps, idx)
    idx += 1
cap.release()

n_vios = an.finish()
vios = store.find('violations', {'analysis_id': aid})
print(f'With conf=0.35: {len(vios)} subjects')
for v in vios:
    print(' ', v['subject_name'], v['violation_type'], f"{v['first_seen_sec']}s -> {v['last_seen_sec']}s", 'hits:', v['total_hits'])
