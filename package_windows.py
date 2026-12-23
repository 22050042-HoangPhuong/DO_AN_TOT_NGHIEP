"""Build a Windows portable release without shipping readable Python sources."""
import os
import importlib.util
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RELEASE_DIR = ROOT / "release" / "HelmetTraffic"
ARCHIVE_PATH = ROOT / "release" / "HelmetTraffic_Windows.zip"
DATA_SUFFIXES = {
    ".avi", ".bmp", ".cache", ".csv", ".docx", ".gif", ".jpeg", ".jpg",
    ".json", ".m4v", ".mkv", ".mov", ".mp4", ".pdf", ".png", ".pt",
    ".tif", ".tiff", ".txt", ".webm", ".webp", ".wdp", ".xlsx", ".yaml",
    ".yml", ".zip",
}
SKIP_DIRS = {
    ".git", ".pytest_cache", ".venv", "__pycache__", "build", "dist",
    "release", "venv",
}
SKIP_SUFFIXES = {".bat", ".cmd", ".html", ".htm", ".ipynb", ".py", ".pyc", ".pyo"}
PYINSTALLER_COLLECTIONS = (
    "ultralytics", "cv2", "rapidocr_onnxruntime",
)


def build_executable(work_dir: Path) -> Path:
    dist_dir = work_dir / "dist"
    work_path = work_dir / "work"
    command = [
        sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean",
        "--onedir", "--name", "HelmetTraffic", "--paths", str(ROOT),
        "--paths", str(ROOT / "helmet_app"),
        "--distpath", str(dist_dir), "--workpath", str(work_path),
        "--specpath", str(work_dir),
    ]
    for package in PYINSTALLER_COLLECTIONS:
        command.extend(["--collect-all", package])
    for source, target in (
        ("helmet_app/templates", "helmet_app/templates"),
        ("helmet_app/static", "helmet_app/static"),
        ("helmet_app/fonts", "helmet_app/fonts"),
        ("helmet_app/models", "helmet_app/models"),
    ):
        command.extend(["--add-data", f"{ROOT / source}{os.pathsep}{target}"])
    torchvision_path = Path(importlib.util.find_spec("torchvision").origin).parent
    for binary in torchvision_path.glob("*.pyd"):
        command.extend(["--add-binary", f"{binary}{os.pathsep}torchvision"])
    command.extend([
        "--add-data",
        f"{ROOT / 'helmet_app' / 'traffic_sources.json'}{os.pathsep}helmet_app",
        str(ROOT / "package_entry.py"),
    ])
    subprocess.run(command, cwd=ROOT, check=True)
    return dist_dir / "HelmetTraffic"


def copy_research_data(destination: Path) -> int:
    count = 0
    data_root = destination / "ResearchData"
    for current, dirs, files in os.walk(ROOT):
        relative_dir = Path(current).relative_to(ROOT)
        dirs[:] = [
            name for name in dirs
            if name not in SKIP_DIRS
            and not (relative_dir == Path("helmet_app") and name == "data")
        ]
        if relative_dir == Path("helmet_app") / "data":
            dirs[:] = []
            continue
        for filename in files:
            source = Path(current) / filename
            if source.suffix.lower() not in DATA_SUFFIXES:
                continue
            relative_file = source.relative_to(ROOT)
            if any(part in SKIP_DIRS for part in relative_file.parts):
                continue
            target = data_root / relative_file
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            count += 1
    return count


def write_customer_readme(destination: Path) -> None:
    (destination / "README_KhachHang.txt").write_text(
        "HE THONG PHAN TICH VIDEO GIAO THONG - BAN WINDOWS PORTABLE\n"
        "\n"
        "1. Giai nen/toan bo thu muc HelmetTraffic vao mot thu muc co quyen ghi.\n"
        "2. Mo HelmetTraffic.exe; trinh duyet se mo tai http://127.0.0.1:5000.\n"
        "3. De dong ung dung, dong cua so HelmetTraffic.exe.\n"
        "\n"
        "Du lieu demo cua ung dung nam trong helmet_app\\data. Du lieu nghien cuu\n"
        "khac nam trong ResearchData. Khong xoa _internal hoac doi ten thu muc\n"
        "helmet_app. Ung dung chi lang nghe tren may local (127.0.0.1).\n"
        "\n"
        "Ma nguon ung dung duoc dong goi trong executable; mot so thu vien\n"
        "ben thu ba co the kem tep nguon rieng de dam bao chay dung.\n"
        "Dong goi khong the ngan chan hoan toan viec phan tich nguoc executable.\n"
        "Day la prototype nghien cuu; ket qua AI can duoc nguoi dung xem xet,\n"
        "khong phai ket luan vi pham hay quyet dinh xu phat.\n",
        encoding="utf-8",
    )


def create_archive(source_dir: Path, archive_path: Path) -> None:
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(
            archive_path, "w", compression=zipfile.ZIP_DEFLATED,
            compresslevel=1, allowZip64=True,
        ) as archive:
            for path in source_dir.rglob("*"):
                if path.is_file():
                    archive.write(path, path.relative_to(source_dir.parent))
    except Exception:
        archive_path.unlink(missing_ok=True)
        raise


def main() -> None:
    if getattr(sys, "platform", "") != "win32":
        raise SystemExit("Build the portable executable on Windows.")
    if RELEASE_DIR.exists() or ARCHIVE_PATH.exists():
        raise SystemExit(
            "Release output already exists; move it aside before building again."
        )

    RELEASE_DIR.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="helmet-traffic-build-") as temp:
        built_app = build_executable(Path(temp))
        shutil.copytree(built_app, RELEASE_DIR)

    data_dir = RELEASE_DIR / "helmet_app" / "data"
    shutil.copytree(ROOT / "helmet_app" / "data", data_dir)
    copied = copy_research_data(RELEASE_DIR)
    write_customer_readme(RELEASE_DIR)
    create_archive(RELEASE_DIR, ARCHIVE_PATH)
    print(f"Packaged research files: {copied}")
    print(f"Portable app: {RELEASE_DIR}")
    print(f"Customer archive: {ARCHIVE_PATH}")


if __name__ == "__main__":
    main()
