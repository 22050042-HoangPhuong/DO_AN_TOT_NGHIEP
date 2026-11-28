"""Cấu hình toàn hệ thống. Có thể ghi đè bằng biến môi trường hoặc file .env."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Đọc .env đơn giản (không cần thêm thư viện)
_env = BASE_DIR / ".env"
if _env.exists():
    for line in _env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def env(name, default=""):
    return os.environ.get(name, default)


# ---- Đường dẫn ----
DATA_DIR = Path(env("DATA_DIR", BASE_DIR / "data"))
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
CLS_HELMET, CLS_NO_HELMET, CLS_PLATE, CLS_INVALID_HELMET = 0, 1, 2, 3
DEVICE = env("DEVICE", "")            # "", "cpu", "0" (GPU)
IMGSZ = int(env("IMGSZ", 640))

# ---- Ngưỡng mặc định (Được hiệu chỉnh tối ưu hóa theo F1-score trên tập Validation) ----
DEFAULT_CONF = float(env("DEFAULT_CONF", 0.3))
DEFAULT_STRIDE = int(env("DEFAULT_STRIDE", 4))     # phân tích mỗi N khung hình (4: cân bằng tốc độ và độ chính xác)
MIN_HITS = int(env("MIN_HITS", 2))                 # số lần thấy tối thiểu để tính là vi phạm
TRACK_MAX_AGE = int(env("TRACK_MAX_AGE", 12))      # số khung (đã lấy mẫu) mất dấu thì kết thúc track

# ---- MongoDB (F07). Không kết nối được -> tự dùng file JSON dự phòng ----
MONGO_URI = env("MONGO_URI", "mongodb://localhost:27017")
MONGO_DB = env("MONGO_DB", "helmet_plate")

# ---- Email (F09) ----
SMTP_HOST = env("SMTP_HOST", "")
SMTP_PORT = int(env("SMTP_PORT", 587))
SMTP_USER = env("SMTP_USER", "")
SMTP_PASS = env("SMTP_PASS", "")
MAIL_FROM = env("MAIL_FROM", SMTP_USER)
MAIL_TO = [x.strip() for x in env("MAIL_TO", "").split(",") if x.strip()]
AUTO_EMAIL = env("AUTO_EMAIL", "1") == "1"

SECRET_KEY = env("SECRET_KEY", "doi-khoa-bi-mat-nay")
MAX_UPLOAD_MB = int(env("MAX_UPLOAD_MB", 1024))
