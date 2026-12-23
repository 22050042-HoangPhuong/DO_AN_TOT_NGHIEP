"""scripts/test_pipeline_cap_analysis.py
Kiểm tra pipeline.py phân tích video a7c1af55f8db.mp4:
- Đảm bảo các khung hình có nón lưỡi trai được tính vào vi phạm
- Đảm bảo violations được ghi nhận và không bị kết luận sai là "không vi phạm"
"""
import sys
import os

sys.path.append(r"d:\PhanTichVideoNganPhatHienPhatNguoiKhongDoiNon\helmet_app")
from core.store import store, now, new_id
from core import pipeline
import config

# Kiểm tra video tồn tại
v_id = new_id()
video_data = {
    "_id": v_id,
    "filename": "a7c1af55f8db.mp4",
    "original_name": "video_test_luoi_trai.mp4",
    "size_mb": 15.0,
    "created_at": now()
}
store.insert("videos", video_data)

aid = new_id()
analysis_data = {
    "_id": aid,
    "video_id": v_id,
    "source": "upload",
    "model": "best_cap",
    "conf": 0.25,
    "stride": 5,
    "status": "queued",
    "progress": 0,
    "violations": 0,
    "created_at": now()
}
store.insert("analyses", analysis_data)

print(f"Bắt đầu chạy analyze_video cho analysis_id: {aid}...")
pipeline.analyze_video(aid)

res = store.get("analyses", aid)
vios = store.find("violations", {"analysis_id": aid})

print("=" * 60)
print(f"KẾT QUẢ PHÂN TÍCH VIDEO:")
print(f"Trạng thái: {res.get('status')}")
print(f"Số trường hợp vi phạm ghi nhận: {res.get('violations')} (Danh sách: {len(vios)} vios)")
print(f"Detections counts: {res.get('detections')}")
for idx, v in enumerate(vios, 1):
    print(f"  Vi phạm #{idx}: {v.get('violation_type')} tại {v.get('time_sec')}s | Biển số: {v.get('plate') or 'Không đọc được'}")
print("=" * 60)
