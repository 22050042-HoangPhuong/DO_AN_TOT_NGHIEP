import sys
sys.path.append('helmet_app')
from core.store import store
vios = store.find('violations', {'analysis_id': '9b73c451934c'})
vios.sort(key=lambda x: x.get('first_seen_sec', 0))
for v in vios:
    print(f"#{v.get('index')} ({v.get('subject_name')}): t={v.get('first_seen_sec')}s - {v.get('last_seen_sec')}s, dur={v.get('duration_sec')}s, hits={v.get('total_hits')}")
