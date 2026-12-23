import sys
sys.path.insert(0, 'd:/PhanTichVideoNganPhatHienPhatNguoiKhongDoiNon/helmet_app')
import json

db = json.load(open('helmet_app/data/db.json', encoding='utf-8'))
vios = [v for v in db.get('violations', {}).values() if v.get('analysis_id') == '04b5943d3bc4']
print(f"Current violations in DB for 04b5943d3bc4: {len(vios)}")
for v in vios:
    print(f"Subject #{v['index']}: seen {v.get('first_seen_sec')}s -> {v.get('last_seen_sec')}s, hits={v.get('total_hits')}")
