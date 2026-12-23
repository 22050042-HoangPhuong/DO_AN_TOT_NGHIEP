import sys
from pathlib import Path
sys.path.insert(0, str(Path("helmet_app").resolve()))
from core import pipeline, store

aid = "fed1e0ad7736"
print(f"Reprocessing analysis {aid}...", flush=True)
pipeline.analyze_video(aid)
print("Done reprocessing fed1e0ad7736!", flush=True)

# Print results from DB
a = store.get("analyses", aid)
vios = store.find("violations", {"analysis_id": aid})
print(f"Analysis status: {a.get('status')}, violations count: {len(vios)} (a['violations']={a.get('violations')})")
for v in vios:
    print(f"Subject #{v.get('index')}: {v.get('violation_type')} | t={v.get('first_seen_sec')}s - {v.get('last_seen_sec')}s | snaps={len(v.get('snapshots', []))} | crop_img={v.get('crop_image')}")
