"""scripts/test_cap_citizen_report.py
Kiểm thử toàn diện quy trình xác minh tin báo công dân với người đội mũ lưỡi trai:
- Tin báo: Anh A phản ánh anh B điều khiển xe Wave có hành vi không đội mũ bảo hiểm (đội nón lưỡi trai).
- Chạy qua pipeline thẩm định 2 bước tự động.
- Kiểm tra kết quả thẩm định, nhận diện vi phạm mũ lưỡi trai và xuất file PDF xác nhận.
"""
import sys
import os

sys.path.append(r"d:\PhanTichVideoNganPhatHienPhatNguoiKhongDoiNon\helmet_app")
from core.store import store, now, new_id
from core import citizen_pipeline, report
import config

# Tạo tin báo mới
rep_id = new_id()
report_data = {
    "_id": rep_id,
    "reporter_name": "Anh Nguyễn Văn A",
    "reporter_phone": "0901234567",
    "reporter_id_card": "001099012345",
    "suspect_name": "Anh B (Trần Văn B)",
    "reported_vehicle": "xe Wave alpha màu đỏ",
    "reported_plate": "29-B1 678.90",
    "incident_location": "Ngã tư đường Giải Phóng - Trường Chinh, Hà Nội",
    "incident_time": "14:30 27/11/2026",
    "video_filename": "a7c1af55f8db.mp4",
    "original_video_name": "clip_anh_B_doi_mu_luoi_trai_di_xe_wave.mp4",
    "model": "best_cap",
    "conf": 0.30,
    "stride": 5, # Lấy mẫu mỗi 5 khung hình để xử lý nhanh
    "status": "pending",
    "progress": 0,
    "created_at": now()
}

store.insert("citizen_reports", report_data)
print(f"1. Đã tạo tin báo kiểm thử ID: {rep_id}")

print("2. Đang thực thi thẩm định 2 bước bằng verify_citizen_report()...")
citizen_pipeline.verify_citizen_report(rep_id)

rep = store.get("citizen_reports", rep_id)
print("\n" + "=" * 60)
print(f"KẾT QUẢ THẨM ĐỊNH TIN BÁO [{rep_id}]:")
print(f"Trạng thái: {rep.get('status')}")
ai = rep.get("ai_verification", {})
print(f"Bước 1 - Phát hiện vi phạm: {ai.get('step1_has_violation')}")
print(f"Loại vi phạm: {ai.get('violation_type')}")
print(f"Là mũ lưỡi trai/vải: {ai.get('is_cap_violation')}")
print(f"Thời điểm vi phạm: {ai.get('violation_time_sec')}s (Khung hình: {ai.get('frame_index')})")
print(f"Độ tin cậy: {ai.get('confidence_no_helmet')}")
print(f"Bước 2 - Phát hiện biển số: {ai.get('step2_plate_detected')}")
print(f"Trạng thái biển số: {ai.get('plate_status')}")
print(f"Biển số AI nhận diện: {ai.get('plate_detected')}")
print(f"Biển số người dân báo: {ai.get('plate_reported')}")
print(f"Chi tiết biển số: {ai.get('plate_details')}")
print(f"\nThông điệp xác nhận chính thức:\n{ai.get('confirmation_message')}")

# Xuất PDF xác nhận
pdf_path = report.citizen_report_pdf(rep_id)
print(f"\nĐã xuất phiếu xác nhận PDF: {pdf_path}")
print("=" * 60)
