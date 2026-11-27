import sys
from pathlib import Path

sys.path.append('helmet_app')
import config
from core.store import store, now, new_id
from core import pipeline

# Register test analysis
vid_doc = store.find("videos", {"filename": "test_tinh_trang_fixed.mp4"})[0]

aid = new_id()
store.insert("analyses", {
    "_id": aid,
    "video_id": vid_doc["_id"],
    "model": "both",
    "conf": 0.8,
    "stride": 4,
    "status": "pending",
    "progress": 0,
    "violations": 0,
    "created_at": now()
})

print(f"Running pipeline on analysis {aid}...")
pipeline.analyze_video(aid)

res = store.get("analyses", aid)
print(f"\nStatus: {res.get('status')}, Violations: {res.get('violations')}")
violations = store.find("violations", {"analysis_id": aid})
violations.sort(key=lambda x: x.get("first_seen_sec", 0))
print(f"Recorded {len(violations)} distinct violator subjects:")
for v in violations:
    print(f"  #{v.get('index')} ({v.get('subject_name')}): {v.get('first_seen_sec')}s - {v.get('last_seen_sec')}s | duration={v.get('duration_sec')}s | hits={v.get('total_hits')} | snaps={len(v.get('snapshots', []))}")
