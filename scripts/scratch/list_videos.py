import cv2, sys
sys.path.append('helmet_app')
from core.store import store

# Find video
vids = store.find("videos")
for v in vids:
    print(v["_id"], v["original_name"], v["filename"])
