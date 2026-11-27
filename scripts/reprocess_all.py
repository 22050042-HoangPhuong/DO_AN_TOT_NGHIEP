import sys
from pathlib import Path
sys.path.insert(0, str(Path("helmet_app").resolve()))
from core import pipeline
from core.store import store

# Reprocess ade7882eb810 with model="both", conf=0.35, stride=2
store.update("analyses", "ade7882eb810", {"model": "both", "conf": 0.35, "stride": 2})
print("Reprocessing ade7882eb810...", flush=True)
pipeline.analyze_video("ade7882eb810")
print("Done ade7882eb810!", flush=True)

# Reprocess 3b8776e6240e (dashcam baseball cap) with model="both", conf=0.25, stride=3
store.update("analyses", "3b8776e6240e", {"model": "both", "conf": 0.25, "stride": 3})
print("Reprocessing 3b8776e6240e (cap video)...", flush=True)
pipeline.analyze_video("3b8776e6240e")
print("Done 3b8776e6240e!", flush=True)
