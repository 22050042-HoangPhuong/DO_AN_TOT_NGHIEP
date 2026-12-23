import json

with open('helmet_app/data/db.json', 'r', encoding='utf-8') as f:
    db = json.load(f)

a = db.get('analyses', {}).get('c17662daca85', {})
print("c17662daca85 video_id:", a.get('video_id'))
v_id = a.get('video_id')
if v_id:
    print("Video:", db.get('videos', {}).get(v_id))
violations = [v for v in db.get('violations', {}).values() if v.get('analysis_id') == 'c17662daca85']
print(f"Violations count: {len(violations)}")
for v in violations:
    print(f"  {v.get('subject_name')}: {v.get('first_seen_sec')}s - {v.get('last_seen_sec')}s, snaps={len(v.get('snapshots', []))}, detail={v.get('violation_detail')}")
