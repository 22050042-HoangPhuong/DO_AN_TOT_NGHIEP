import urllib.request
import re
import json
from pathlib import Path

legacy_dir = Path(__file__).resolve().parents[1] / "docs" / "legacy-html"
legacy_dir.mkdir(parents=True, exist_ok=True)

urls = [
    ("Folder 1: DO_AN_TOT_NGHIEP", "https://drive.google.com/drive/folders/1VZpYLPPXAsB6ychn5K3xLyyyawgv77rq"),
    ("Folder 2: Colab Notebooks", "https://drive.google.com/drive/folders/1FG3CPij4fCbNRkBp0CJ-XtFP6ghpgdNg")
]

for name, url in urls:
    print(f"\n=================== {name} ===================")
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})
    try:
        html = urllib.request.urlopen(req, timeout=15).read().decode('utf-8', errors='ignore')
        print(f"HTML size: {len(html)} chars")
        
        # Save raw HTML to analyze
        fname = "folder1.html" if "1VZ" in url else "folder2.html"
        with (legacy_dir / fname).open("w", encoding="utf-8") as f:
            f.write(html)
            
        # Extract title
        m_title = re.search(r'<title>(.*?)</title>', html)
        if m_title:
            print("Title:", m_title.group(1))

        # Look for JSON state in HTML (Google Drive stores files inside _DRIVE_ivd or similar JSON blobs)
        # Search for file extensions
        exts = r'\b[\w\-\.\s\(\)]+\.(?:ipynb|pt|pth|zip|rar|py|docx|pdf|txt|csv|yaml|yml|json|mp4|avi|tar|gz|h5|onnx|weights)\b'
        matches = re.findall(exts, html, re.IGNORECASE)
        clean_matches = sorted(list(set([m.strip() for m in matches if len(m.strip()) > 3])))
        print("Detected files:", clean_matches)

        # Also search for google drive item IDs and names
        # Pattern: [\"id\", [\"name\", ...]]
        id_name = re.findall(r'\[\"([a-zA-Z0-9_-]{25,})\",\s*\[\"([^\"]+)\"', html)
        if id_name:
            print("Items (ID, Name):")
            for item_id, item_name in set(id_name):
                print(f" - {item_name} (ID: {item_id})")

    except Exception as e:
        print("Error:", e)
