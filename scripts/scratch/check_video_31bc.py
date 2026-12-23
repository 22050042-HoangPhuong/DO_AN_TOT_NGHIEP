import json

with open('helmet_app/data/db.json', 'r', encoding='utf-8') as f:
    db = json.load(f)

print("Video:", db.get('videos', {}).get('31bc43abd209'))
