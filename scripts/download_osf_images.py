"""scripts/download_osf_images.py
Tải các phần tệp hình ảnh từ OSF HELMET Dataset về thư mục datasets_raw/HELMET_OSF/
"""
import urllib.request
import os
import sys

OSF_PARTS = {
    "7": {"name": "part_7.zip (1.0 GB - Gồm ~130 video clip thử nghiệm tiêu chuẩn)", "url": "https://osf.io/download/6h5ka/"},
    "1": {"name": "part_1.zip (4.4 GB)", "url": "https://osf.io/download/452nq/"},
    "2": {"name": "part_2.zip (4.5 GB)", "url": "https://osf.io/download/muzgb/"},
    "3": {"name": "part_3.zip (4.2 GB)", "url": "https://osf.io/download/9dmw3/"},
    "4": {"name": "part_4.zip (4.5 GB)", "url": "https://osf.io/download/39ynb/"},
    "5": {"name": "part_5.zip (4.5 GB)", "url": "https://osf.io/download/v3rch/"},
    "6": {"name": "part_6.zip (4.1 GB)", "url": "https://osf.io/download/jyg9s/"},
}


def download_osf_part(part_num):
    target = OSF_PARTS.get(str(part_num))
    if not target:
        print("Mã part không hợp lệ.")
        return

    out_dir = r"d:\PhanTichVideoNganPhatHienPhatNguoiKhongDoiNon\datasets_raw\HELMET_OSF"
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, f"part_{part_num}.zip")

    print(f"Đang tải {target['name']} từ OSF...")
    print(f"Lưu vào: {out_file}")
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    req = urllib.request.Request(target["url"], headers=headers)
    with urllib.request.urlopen(req) as resp, open(out_file, "wb") as f:
        total_len = resp.headers.get("content-length")
        if total_len:
            total_len = int(total_len)
            dl = 0
            while True:
                chunk = resp.read(1024 * 1024) # 1MB
                if not chunk:
                    break
                dl += len(chunk)
                f.write(chunk)
                done = int(50 * dl / total_len)
                sys.stdout.write(f"\r[{'=' * done}{' ' * (50-done)}] {dl/(1024*1024):.1f}/{total_len/(1024*1024):.1f} MB")
                sys.stdout.flush()
        else:
            f.write(resp.read())
    print(f"\nTải xong: {out_file}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        download_osf_part(sys.argv[1])
    else:
        print("=== DANH SÁCH CÁC PART TRÊN OSF ===")
        for k, v in OSF_PARTS.items():
            print(f"[{k}] {v['name']}")
        print("\nCách dùng: python scripts/download_osf_images.py <part_number>")
