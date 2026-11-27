import sys
import shutil
from pathlib import Path

sys.path.append('helmet_app')
import config
from core.store import store, now, new_id
from core import pipeline

# Check if video is registered or register it
video_path = Path(r'C:\Users\PC\Downloads\Tình trạng không đội mũ bảo hiểm khi tham gia giao thông còn phổ biến.mp4')
dest_video_name = "test_tinh_trang_fixed.mp4"
dest_video_path = config.VIDEO_DIR / dest_video_name

if not dest_video_path.exists():
    shutil.copy(str(video_path), str(dest_video_path))
    print("Copied video to data/videos")

vid_doc = store.insert("videos", {
    "original_name": video_path.name,
    "filename": dest_video_name,
    "source": "upload",
    "created_at": now()
})

aid = new_id()
store.insert("analyses", {
    "_id": aid,
    "video_id": vid_doc["_id"],
    "model": "both",
    "conf": 0.8,
    "stride": 4, # test with stride 4 for speed
    "status": "pending",
    "progress": 0,
    "violations": 0,
    "created_at": now()
})

print(f"Created analysis {aid}. Running analyze_video...")
pipeline.analyze_video(aid)

res = store.get("analyses", aid)
print(f"\nAnalysis completed! Status: {res.get('status')}, Violations: {res.get('violations')}")
violations = [v for v in store.find("violations", {"analysis_id": aid})]
print(f"Total violation subjects recorded: {len(violations)}")
for v in violations:
    print(f"  - {v.get('subject_name')}: {v.get('first_seen_sec')}s -> {v.get('last_seen_sec')}s | hits={v.get('total_hits')} | snaps={len(v.get('snapshots', []))} | plate={v.get('plate') or 'None'} | detail={v.get('violation_detail')}")
