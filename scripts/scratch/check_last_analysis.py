import json

with open('helmet_app/data/db.json', 'r', encoding='utf-8') as f:
    db = json.load(f)

for aid, a in list(db.get('analyses', {}).items())[-3:]:
    print(f"Analysis {aid}: status={a.get('status')}, progress={a.get('progress')}%, violations={a.get('violations')}")
