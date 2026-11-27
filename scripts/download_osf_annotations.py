import urllib.request
import zipfile
import os

target_dir = r"d:\PhanTichVideoNganPhatHienPhatNguoiKhongDoiNon\datasets_raw\HELMET_OSF"
os.makedirs(target_dir, exist_ok=True)

readme_url = "https://osf.io/download/pvecy/"
ann_url = "https://osf.io/download/buh57/"

headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

print("Downloading Readme.txt...")
req = urllib.request.Request(readme_url, headers=headers)
with urllib.request.urlopen(req) as resp, open(os.path.join(target_dir, "Readme.txt"), "wb") as f:
    f.write(resp.read())

with open(os.path.join(target_dir, "Readme.txt"), "r", encoding="utf-8", errors="ignore") as f:
    print("=== Readme.txt ===")
    print(f.read())

print("\nDownloading annotation.zip (2.87 MB)...")
req2 = urllib.request.Request(ann_url, headers=headers)
zip_path = os.path.join(target_dir, "annotation.zip")
with urllib.request.urlopen(req2) as resp, open(zip_path, "wb") as f:
    f.write(resp.read())
print(f"Downloaded annotation.zip: {os.path.getsize(zip_path)} bytes")

with zipfile.ZipFile(zip_path, "r") as z:
    names = z.namelist()
    print(f"Total annotation files: {len(names)}")
    print("Sample annotations:", names[:10])
