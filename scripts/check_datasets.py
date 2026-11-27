import urllib.request
import json
import os

datasets_dir = r"d:\PhanTichVideoNganPhatHienPhatNguoiKhongDoiNon\datasets_raw"
os.makedirs(datasets_dir, exist_ok=True)

# 1. Zenodo 8312397
print("=== 1. Checking Zenodo: 8312397 ===")
try:
    req = urllib.request.Request("https://zenodo.org/api/records/8312397", headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as resp:
        data = json.loads(resp.read().decode())
        print("Zenodo Title:", data.get("metadata", {}).get("title"))
        files = data.get("files", [])
        print(f"Zenodo Files count: {len(files)}")
        for f in files:
            size_mb = (f.get("size", 0) or 0) / (1024 * 1024)
            print(f"  - {f.get('key')} ({size_mb:.2f} MB): {f.get('links', {}).get('self')}")
except Exception as e:
    print("Zenodo error:", e)

# 2. OSF 4pwj8
print("\n=== 2. Checking OSF: 4pwj8 ===")
try:
    req = urllib.request.Request("https://api.osf.io/v2/nodes/4pwj8/files/osfstorage/", headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as resp:
        data = json.loads(resp.read().decode())
        items = data.get("data", [])
        print(f"OSF Root Files/Folders count: {len(items)}")
        for item in items:
            attr = item.get("attributes", {})
            size_mb = (attr.get("size", 0) or 0) / (1024 * 1024)
            print(f"  - [{attr.get('kind')}] {attr.get('name')} ({size_mb:.2f} MB)")
            download_url = item.get("links", {}).get("download")
            if download_url:
                print(f"    Download URL: {download_url}")
except Exception as e:
    print("OSF error:", e)

# 3. Check Roboflow Universe pages
print("\n=== 3. Checking Roboflow Universe Datasets ===")
rf_urls = [
    "https://universe.roboflow.com/mapua-university/motorcycle-helmet-detection-dataset",
    "https://universe.roboflow.com/fpt-university-9oa0t/helmet-hgafq",
    "https://universe.roboflow.com/yobytech/helmet-vnnb9",
    "https://universe.roboflow.com/imageprocessingworkspace/helmet-violation-detetction-ihuwu",
    "https://universe.roboflow.com/msuiit-esuvy/helmet-dataset-jahk2",
]

for url in rf_urls:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
        with urllib.request.urlopen(req) as resp:
            html = resp.read().decode("utf-8", errors="ignore")
            # find dataset info in html (like classes, images count)
            name = url.split("/")[-1]
            owner = url.split("/")[-2]
            print(f"Roboflow [{owner}/{name}]: HTTP 200 OK (page size {len(html)} bytes)")
    except Exception as e:
        print(f"Roboflow [{url}]: {e}")
