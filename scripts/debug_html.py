from pathlib import Path

html_path = Path(__file__).resolve().parents[1] / "docs" / "legacy-html" / "folder1.html"
with html_path.open("r", encoding="utf-8") as f:
    html = f.read()

target = "best_helmet_plate_yolov8s.pt"
pos = html.find(target)
print("Position:", pos)
print(html[pos - 150:pos + 300])
