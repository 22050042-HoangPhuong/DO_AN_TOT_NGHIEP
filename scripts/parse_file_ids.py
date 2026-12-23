import re
from pathlib import Path

legacy_dir = Path(__file__).resolve().parents[1] / "docs" / "legacy-html"

for fname in ["folder1.html", "folder2.html"]:
    path = legacy_dir / fname
    print(f"\n==================== FILES IN {fname} ====================")
    with path.open("r", encoding="utf-8") as f:
        html = f.read()

    # Pattern: aria-label="FILENAME ... " ... ssk='5:[^:]*:([a-zA-Z0-9_-]{28,40})-
    # Or find all ssk='5:...:ID-0-...
    items = re.findall(r'aria-label="([^"]+)"[^>]*ssk=[\'"]5:[^:]*:([a-zA-Z0-9_-]{25,40})-', html)
    for label, file_id in items:
        # Clean label (remove "Compressed archive Shared", etc.)
        clean_name = label.split()[0] if "Shared" in label else label
        print(f"File: {clean_name:45} | ID: {file_id} | Label: {label}")
