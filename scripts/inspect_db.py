import json
from pathlib import Path

db = json.loads(Path('helmet_app/data/db.json').read_text('utf-8'))
print("=== ANALYSES ===")
for aid, a in db.get('analyses', {}).items():
    vid = a.get('video_id')
    vinfo = db.get('videos', {}).get(vid, {})
    viols = [v for v in db.get('violations', {}).values() if v.get('analysis_id') == aid]
    print(f"AID: {aid} | Video: {vinfo.get('filename')} ({vinfo.get('original_name')}) | Violations: {len(viols)} | Model: {a.get('model')}")
    for viol in viols:
        print(f"   - {viol.get('subject_name', viol.get('_id'))} (index {viol.get('index')}): {viol.get('violation_type')} at {viol.get('time_sec')}s, snaps={len(viol.get('snapshots', []))}, hits={viol.get('total_hits')}")

print("\n=== VIDEOS ===")
for vid, v in db.get('videos', {}).items():
    print(f"VID: {vid} | File: {v.get('filename')} | Name: {v.get('original_name')}")
