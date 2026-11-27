import json
from pathlib import Path

db = json.loads(Path('helmet_app/data/db.json').read_text('utf-8'))
for aid in ['3b8776e6240e', 'ade7882eb810', 'fed1e0ad7736']:
    print(f"=== AID: {aid} ===")
    viols = [v for v in db.get('violations', {}).values() if v.get('analysis_id') == aid]
    for v in viols:
        print(f"Sub #{v.get('index')} ({v.get('_id')}): t={v.get('first_seen_sec')}s -> {v.get('last_seen_sec')}s, best_t={v.get('time_sec')}s, hits={v.get('total_hits')}, img={v.get('image')}, crop={v.get('crop_image')}")
