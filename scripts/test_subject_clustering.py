import sys
import math
sys.path.insert(0, 'd:/PhanTichVideoNganPhatHienPhatNguoiKhongDoiNon/helmet_app')
import json

# Load existing violations from 04b5943d3bc4 to test clustering
db = json.load(open('helmet_app/data/db.json', encoding='utf-8'))
vios = [v for v in db.get('violations', {}).values() if v.get('analysis_id') == '04b5943d3bc4']
vios.sort(key=lambda x: x.get('time_sec', 0))

print(f"Loaded {len(vios)} raw violation tracks.")
for i, v in enumerate(vios):
    print(f"Track {i+1}: time={v['time_sec']}s, frame={v['frame']}, hits={v['hits']}, conf={v['conf']}")

# Simulate clustering:
# Criteria: consecutive tracks with time gap <= 8.0s (or 10.0s) and no concurrent overlap
subjects = []
for v in vios:
    t = v['time_sec']
    merged = False
    for sub in subjects:
        # Check gap between sub's last seen and this track's time
        gap = t - sub['last_seen_sec']
        if 0 <= gap <= 10.0:
            # Merge into this subject
            sub['tracks'].append(v)
            sub['last_seen_sec'] = max(sub['last_seen_sec'], t)
            sub['total_hits'] += v['hits']
            if v['conf'] > sub['best_conf']:
                sub['best_conf'] = v['conf']
                sub['best_v'] = v
            merged = True
            break
    if not merged:
        subjects.append({
            'subject_id': len(subjects) + 1,
            'first_seen_sec': t,
            'last_seen_sec': t,
            'total_hits': v['hits'],
            'best_conf': v['conf'],
            'best_v': v,
            'tracks': [v]
        })

print(f"\n================ CLUSTERED INTO {len(subjects)} SUBJECT(S) ================")
for s in subjects:
    print(f"Subject #{s['subject_id']}:")
    print(f" - Visible: {s['first_seen_sec']:.1f}s -> {s['last_seen_sec']:.1f}s (Duration: {s['last_seen_sec'] - s['first_seen_sec']:.1f}s)")
    print(f" - Total hits: {s['total_hits']} frames across {len(s['tracks'])} track segments")
    print(f" - Best conf: {s['best_conf']}")
    print(f" - Key snapshot timestamps: {[round(x['time_sec'], 1) for x in s['tracks']]}")
