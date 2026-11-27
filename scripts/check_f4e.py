import json

with open('helmet_app/data/db.json', 'r', encoding='utf-8') as f:
    db = json.load(f)

a = db.get('analyses', {}).get('f4e9016b767d')
print("f4e9016b767d:", a)
v_for_a = [v for v in db.get('violations', {}).values() if v.get('analysis_id') == 'f4e9016b767d']
print(f"Violations count: {len(v_for_a)}")
for v in v_for_a:
    print(f"   Violation #{v.get('index')} ({v.get('subject_name')}): {v.get('first_seen_sec')}s - {v.get('last_seen_sec')}s, snaps={len(v.get('snapshots', []))}, plate={v.get('plate')}")
