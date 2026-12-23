import json

with open('helmet_app/data/db.json', 'r', encoding='utf-8') as f:
    db = json.load(f)

for v in db.get('violations', {}).values():
    if v.get('analysis_id') == 'b2f27dedccfe' and v.get('index') == 3:
        print("Violation #3:", v)
        for s in v.get('snapshots', []):
            print(f"  snap: {s}")
