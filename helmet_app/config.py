"""Cấu hình toàn hệ thống. Có thể ghi đè bằng biến môi trường hoặc file .env."""
import os
import sys
from pathlib import Path

_FROZEN = getattr(sys, "frozen", False)
_RUNTIME_DIR = Path(sys.executable).resolve().parent if _FROZEN else Path(__file__).resolve().parent
BASE_DIR = (
    Path(getattr(sys, "_MEIPASS", _RUNTIME_DIR)) / "helmet_app"
    if _FROZEN else _RUNTIME_DIR
)
TRAFFIC_SOURCES_PATH = BASE_DIR / "traffic_sources.json"

# Đọc .env đơn giản (không cần thêm thư viện)
_env = (_RUNTIME_DIR / "helmet_app" if _FROZEN else BASE_DIR) / ".env"
if _env.exists():
    for line in _env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def env(name, default=""):
    return os.environ.get(name, default)


# ---- Đường dẫn ----
DATA_DIR = Path(env("HELMET_DATA_DIR", _RUNTIME_DIR / "helmet_app" / "data"))
if not _FROZEN:
    DATA_DIR = Path(env("HELMET_DATA_DIR", BASE_DIR / "data"))
VIDEO_DIR = DATA_DIR / "videos"
EVIDENCE_DIR = DATA_DIR / "evidence"
ANNOTATED_DIR = DATA_DIR / "annotated"
REPORT_DIR = DATA_DIR / "reports"
CITIZEN_REPORT_DIR = DATA_DIR / "citizen_reports"
for d in (VIDEO_DIR, EVIDENCE_DIR, ANNOTATED_DIR, REPORT_DIR, CITIZEN_REPORT_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ---- Model YOLO (Hỗ trợ model chuẩn 4 lớp và các model YOLO11s / YOLOv8s từ Google Drive) ----
MODEL_PATHS = {
    "best": str(Path(env("MODEL_BEST", BASE_DIR / "models" / "best_helmet_plate_yolo11s_DATA_1P2_OK.pt"))),
    "yolo11s": str(Path(env("MODEL_YOLO11S", BASE_DIR / "models" / "best_helmet_plate_yolo11s_DATA_1P2_OK.pt"))),
    "yolov8s": str(Path(env("MODEL_YOLO8S", BASE_DIR / "models" / "best_helmet_plate_yolov8s.pt"))),
    "best_cap": str(Path(env("MODEL_BEST_CAP", BASE_DIR / "models" / "best_cap_plate.pt"))),
    "legacy_3cls": str(Path(env("MODEL_LEGACY", BASE_DIR / "models" / "best.pt"))),
    "last": str(Path(env("MODEL_LAST", BASE_DIR / "models" / "last.pt"))),
}
# Chế độ phát hiện mặc định: "best_cap" (YOLOv8n Cap/Plate, F1 0,695 trên validation); đặt DETECT_MODE=both để dùng ensemble
DETECT_MODE = env("DETECT_MODE", "best_cap")
CLS_HELMET, CLS_NO_HELMET, CLS_PLATE, CLS_INVALID_HELMET = 0, 1, 2, 3
DEVICE = env("DEVICE", "")            # "", "cpu", "0" (GPU)
IMGSZ = int(env("IMGSZ", 640))

# ---- Cấu hình riêng cho video mũ bảo hiểm ----
HELMET_CONFIDENCE_OPTIONS = (0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8)
HELMET_STRIDE_OPTIONS = (1, 2, 4)
HELMET_DEFAULT_CONF = float(env("HELMET_CONF", "0.3"))
HELMET_DEFAULT_STRIDE = int(env("HELMET_STRIDE", "1"))
if HELMET_DEFAULT_CONF not in HELMET_CONFIDENCE_OPTIONS:
    raise ValueError("HELMET_CONF must match one of HELMET_CONFIDENCE_OPTIONS.")
if HELMET_DEFAULT_STRIDE not in HELMET_STRIDE_OPTIONS:
    raise ValueError("HELMET_STRIDE must be one of HELMET_STRIDE_OPTIONS.")

# Compatibility aliases for research scripts that still use the old names.
DEFAULT_CONF = HELMET_DEFAULT_CONF
DEFAULT_STRIDE = HELMET_DEFAULT_STRIDE
TRAFFIC_DEFAULT_CONFIDENCE = 0.3
TRAFFIC_DEFAULT_MOTORCYCLE_CONFIDENCE = 0.15
TRAFFIC_DEFAULT_STRIDE = 2
TRAFFIC_IMAGE_SIZE = 960
TRAFFIC_TRACK_MAX_MISSED = 8
MIN_HITS = int(env("MIN_HITS", 2))                 # số lần thấy tối thiểu để tính là vi phạm
TRACK_MAX_AGE = int(env("TRACK_MAX_AGE", 12))      # số khung (đã lấy mẫu) mất dấu thì kết thúc track

# ---- Email (F09) ----
SMTP_HOST = env("SMTP_HOST", "")
SMTP_PORT = int(env("SMTP_PORT", 587))
SMTP_USER = env("SMTP_USER", "")
SMTP_PASS = env("SMTP_PASS", "")
MAIL_FROM = env("MAIL_FROM", SMTP_USER)
MAIL_TO = [x.strip() for x in env("MAIL_TO", "").split(",") if x.strip()]
AUTO_EMAIL = env("AUTO_EMAIL", "1") == "1"

SECRET_KEY = env("SECRET_KEY", "")
MAX_UPLOAD_MB = int(env("MAX_UPLOAD_MB", 200))
