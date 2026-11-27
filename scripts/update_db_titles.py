import sys
from pathlib import Path
sys.path.insert(0, str(Path("helmet_app").resolve()))
from core.store import store

viols = store.find("violations", {})
print(f"Total violations in DB: {len(viols)}")
for v in viols:
    is_cap = v.get("is_cap_violation", False) or ("lưỡi trai" in v.get("violation_type", "").lower())
    new_title = "Không đội nón bảo hiểm (NĐ 100 & 123)"
    new_detail = "Phát hiện đội mũ lưỡi trai / nón vải không đạt chuẩn" if is_cap else "Phát hiện đầu trần không đội mũ bảo hiểm"
    store.update("violations", v["_id"], {
        "violation_type": new_title,
        "violation_detail": new_detail,
        "is_cap_violation": is_cap
    })
    print(f"Updated {v['_id']} ({v.get('subject_name')}): {new_title} - {new_detail}")
