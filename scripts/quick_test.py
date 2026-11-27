import json
import math

with open('helmet_app/data/db.json', 'r', encoding='utf-8') as f:
    db = json.load(f)

print("Testing clustering logic with gap <= 8s for ReID...")
