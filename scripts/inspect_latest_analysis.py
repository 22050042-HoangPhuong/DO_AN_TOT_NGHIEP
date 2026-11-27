import json
from pathlib import Path

db = json.loads(Path('helmet_app/data/db.json').read_text('utf-8'))
for aid in ['53b7ba1ff7f2', '7a6d9034c63d']:
    a = db.get('analyses', {}).get(aid, {})
    v = db.get('videos', {}).get(a.get('video_id'), {})
    viols = [viol for viol in db.get('violations', {}).values() if viol.get('analysis_id') == aid]
    print(f"AID: {aid} | Video: {v.get('filename')} ({v.get('original_name')}) | Conf: {a.get('conf')} | Status: {a.get('status')} | Dets: {a.get('detections')} | Viols: {len(viols)}")
