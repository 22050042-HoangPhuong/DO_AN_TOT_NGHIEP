import sys
sys.path.insert(0, 'd:/PhanTichVideoNganPhatHienPhatNguoiKhongDoiNon/helmet_app')
from core import pipeline, report
from core.store import store

aid = "04b5943d3bc4"

# Clear old violations for this analysis
store.delete("violations", {"analysis_id": aid})

print(f"Re-analyzing video for analysis {aid} with Subject Clustering...")
# Run analyzer
pipeline.analyze_video(aid)

# Inspect violations created
vios = store.find("violations", {"analysis_id": aid}, sort=("index", 1))
print(f"\n================ RESULT: {len(vios)} VIOLATOR SUBJECT(S) DETECTED ================")
for v in vios:
    print(f"Subject #{v['index']} - {v['violation_type']}")
    print(f" - Duration: {v.get('first_seen_sec')}s -> {v.get('last_seen_sec')}s ({v.get('duration_sec')}s)")
    print(f" - Total hits: {v.get('total_hits')} frames, Conf: {v.get('conf')}")
    print(f" - Best image: {v.get('image')}")
    print(f" - Multi-angle snapshots count: {len(v.get('snapshots', []))}")
    for s in v.get('snapshots', []):
        print(f"     * Frame {s.get('frame')} ({s.get('time_sec')}s): {s.get('label')} -> {s.get('image')}")

# Generate PDF to verify no crashes
pdf_path = report.analysis_report(aid)
print(f"\nGenerated PDF: {pdf_path}")
print("Test completed successfully!")
