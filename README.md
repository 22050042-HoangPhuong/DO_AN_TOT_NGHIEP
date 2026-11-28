---
title: He Thong Giam Sat Vi Pham Mu Bao Hiem
emoji: 🛡️
colorFrom: blue
colorTo: cyan
sdk: docker
app_port: 7860
pinned: false
---

# Hệ Thống Giám Sát & Lập Hồ Sơ Xử Phạt Vi Phạm Mũ Bảo Hiểm Qua Video Giao Thông

Hệ thống ứng dụng Thị giác Máy tính (AI Computer Vision), học sâu YOLOv8/YOLO11, mô hình Re-Identification (MobileNetV3) và nhận diện ký tự quang học (RapidOCR) nhằm thử nghiệm nghiên cứu giải pháp hỗ trợ ra quyết định (Decision Support System), phát hiện và trích xuất tài liệu bằng chứng số phục vụ thẩm định xử phạt vi phạm giao thông theo quy định tại **Luật Trật tự, an toàn giao thông đường bộ 2024 (Luật số 36/2024/QH15)**, **Nghị định 168/2024/NĐ-CP** (có hiệu lực từ ngày **01/01/2025**, thay thế NĐ 100/2019/NĐ-CP và NĐ 123/2021/NĐ-CP) và **QCVN 2:2021/BKHCN**.

> [!NOTE]
> **Định vị Đồ án Tốt nghiệp:** Hệ thống được phát triển dưới dạng **Nguyên mẫu Nghiên cứu & Hỗ trợ Ra Quyết định (Research Prototype & Decision Support System)**. Mô hình AI đóng vai trò sàng lọc ứng viên ban đầu và tự động gom cụm bằng chứng; lực lượng chức năng/cán bộ thẩm định giữ vai trò kiểm tra và ra quyết định cuối cùng (**Human-in-the-Loop**).

---

## 1. Tính Năng Nổi Bật

- **Kiến trúc Ensemble Đa Mô Hình (YOLO11s + YOLOv8 Cap/Plate):**
  - Chế độ `both`/`ensemble` chạy song song 2 mô hình tối ưu:
    - **YOLO11s (3 lớp):** Tối ưu hóa định vị biển số xe máy và phát hiện mũ đạt chuẩn / không mũ.
    - **YOLOv8 Cap/Plate (4 lớp):** Hỗ trợ nhận diện bổ sung hành vi đội mũ lưỡi trai, mũ vải, mũ thể thao không đạt quy chuẩn (`invalid_helmet`).
  - Hợp nhất dự đoán thông qua **Batched NMS** và **Cross-Class Head NMS** (IoU 0.40) nhằm phân định nhãn trên cùng một vùng đầu người lái xe.
- **Bộ lọc Hình học Người lái xe vs Người đi bộ (Rider Geometry Filter):**
  - Áp dụng thuật toán kiểm tra không gian hình học 3 mảnh ghép: **Đầu người $\rightarrow$ Thân người $\rightarrow$ Xe máy / Biển số**.
  - Sàng lọc người đi bộ ở tiền cảnh che khuất xe máy ở hậu cảnh dựa trên tỷ lệ kích thước (`Scale ratio`), độ thẳng hàng (`Axis alignment`) và quỹ đạo chuyển động.
- **Nhận diện Biển số xe Tự động (RapidOCR + Heuristic Biển số Việt Nam):**
  - Tự động cắt và tiền xử lý vùng biển kiểm soát nằm đồng trục dưới người lái vi phạm.
  - Áp dụng mô hình **RapidOCR (ONNX Runtime)** kết hợp bộ quy tắc định dạng biển số xe máy Việt Nam (1 hoặc 2 dòng, regex biển 5 số / 4 số) và cơ chế bỏ phiếu đa khung hình (`sharpness voting`).
- **Cổng Tiếp Nhận Thông Tin Phản Ánh Từ Nhân Dân (Citizen Report Portal):**
  - Tiếp nhận thông tin phản ánh và video ngắn bằng chứng vi phạm từ người dân theo quy định tại Điều 33 Luật số 36/2024/QH15.
  - Giao diện thân thiện, tinh gọn cho công dân: lược bỏ các tham số kỹ thuật phức tạp (conf, model, stride) và tự động áp dụng chế độ tối ưu nhất.
  - **Quy trình thẩm định nghiệp vụ 2 bước:**
    - *Bước 1:* Thẩm định hành vi mũ bảo hiểm (Đầu trần / Mũ lưỡi trai / Đội mũ chuẩn).
    - *Bước 2:* Bóc tách biển số xe và tự động đối soát với thông tin người dân cung cấp.
  - **Trang chi tiết hồ sơ thẩm định nghiệp vụ:** Dành riêng cho lực lượng chức năng hoặc hội đồng đánh giá: trực quan hóa video phân tích, ảnh bằng chứng vi phạm cận cảnh, chuỗi khung hình theo thời gian và bảng đối soát thông tin.
- **Bảng Điều Khiển Tổng Quan (Dashboard Thống Kê):**
  - Tích hợp 4 thẻ chỉ số thời gian thực: Tổng video đã phân tích, Tổng số vụ vi phạm phát hiện, Tổng tin báo tiếp nhận từ nhân dân và Tin báo đã xác minh vi phạm.
- **Xuất Biên Bản Xử Phạt Chuẩn PDF:**
  - Tự động lập và xuất biên bản xác minh vi phạm hành chính định dạng PDF chuẩn thể thức, tích hợp ảnh bằng chứng hiện trường, ảnh biển số bóc tách và căn cứ pháp lý hiện hành.

---

## 2. Kiến Trúc Cơ Sở Dữ Liệu Lai (Hybrid Storage Architecture)

Hệ thống được thiết kế theo mô hình lưu trữ phân tán lai nhằm đáp ứng cả nhu cầu triển khai thực tế quy mô lớn và khả năng tự phục hồi độc lập:
1. **Tầng Máy chủ Trung tâm (MongoDB NoSQL):**
   - Phục vụ môi trường vận hành Smart City, trung tâm điều hành giao thông đô thị.
   - Hỗ trợ đánh chỉ mục (Index) trên `analysis_id`, `created_at`, lưu trữ phi cấu trúc các bản ghi phân tích và tin báo.
2. **Tầng Thiết bị Biên / Ngoại tuyến (Local JSON Document Store):**
   - Đảm bảo tính khả dụng cao (High Availability / Fault-Tolerance). Khi mất kết nối cơ sở dữ liệu trung tâm hoặc trong môi trường kiểm thử đồ án độc lập không cài đặt MongoDB daemon, hệ thống tự động chuyển sang engine lưu trữ JSON cục bộ với cơ chế khóa luồng `RLock` và ghi đè an toàn (`atomic swap`), duy trì hoạt động liên tục mà không gây gián đoạn.

---

## 3. Căn Cứ Pháp Lý Áp Dụng (2025 – 2026)

Hệ thống áp dụng đầy đủ các văn bản quy phạm pháp luật đang có hiệu lực thi hành:
- **Luật Trật tự, an toàn giao thông đường bộ 2024 (Luật số 36/2024/QH15)**, có hiệu lực từ ngày **01/01/2025**:
  - *Khoản 2 Điều 10:* Quy định người lái xe mô tô hai bánh, xe mô tô ba bánh, xe gắn máy, xe đạp điện phải đội mũ bảo hiểm cho người đi mô tô, xe máy và cài quai đúng quy cách; người được chở cũng phải đội mũ bảo hiểm và cài quai đúng quy cách.
  - *Điều 33 & Điều 34:* Cơ sở pháp lý cho việc tiếp nhận, sử dụng dữ liệu ghi thu được từ phương tiện, thiết bị kỹ thuật do cá nhân, tổ chức cung cấp để phát hiện và xử lý vi phạm hành chính (phạt nguội từ tin báo nhân dân).
- **Quy chuẩn kỹ thuật quốc gia QCVN 2:2021/BKHCN** về Mũ bảo hiểm cho người đi mô tô, xe máy:
  - Quy định bắt buộc về kết cấu, tem hợp quy CR. Các loại mũ bảo hộ, mũ lưỡi trai, mũ vải không đáp ứng quy chuẩn đều không được coi là mũ bảo hiểm hợp lệ.
- **Nghị định 168/2024/NĐ-CP** (có hiệu lực từ ngày **01/01/2025**, thay thế Nghị định 100/2019/NĐ-CP và Nghị định 123/2021/NĐ-CP):
  - *Điểm h, Điểm i Khoản 2 Điều 7:* Phạt tiền từ **400.000 đến 600.000 đồng** đối với hành vi không đội mũ bảo hiểm, đội mũ không cài quai đúng quy cách hoặc chở người ngồi sau không đội mũ bảo hiểm cho người đi mô tô, xe máy.
  - *Điểm b Khoản 5 Điều 12:* Phạt tiền từ **400.000 đến 600.000 đồng** đối với người được chở trên xe mô tô, xe gắn máy không đội mũ bảo hiểm hoặc không cài quai đúng quy cách.

---

## 4. Cấu Trúc Dự Án

```
├── helmet_app/
│   ├── app.py                     # Ứng dụng Flask Web Server và API Endpoints
│   ├── config.py                  # Cấu hình toàn hệ thống, đường dẫn mô hình, ngưỡng tin cậy
│   ├── core/
│   │   ├── detector.py            # Khởi tạo mô hình và Ensemble (YOLO11s + YOLOv8)
│   │   ├── rider_detector.py      # Bộ lọc hình học 3 mảnh ghép (Rider vs Pedestrian)
│   │   ├── cap_classifier.py      # Phân tích đặc trưng mũ lưỡi trai / nón vải vi phạm
│   │   ├── pipeline.py            # Pipeline phân tích video và theo dõi đối tượng
│   │   ├── citizen_pipeline.py    # Pipeline thẩm định tin báo phản ánh nhân dân 2 bước
│   │   ├── ocr.py                 # Nhận diện ký tự biển kiểm soát (RapidOCR)
│   │   ├── reid.py                # MobileNetV3 Re-ID trích xuất đặc trưng ngoại hình
│   │   ├── report.py              # Xuất biên bản xử phạt hành chính định dạng PDF
│   │   └── store.py               # Quản trị CSDL Lai (MongoDB NoSQL + Local JSON Engine)
│   ├── models/                    # Trọng số mô hình đã huấn luyện (YOLO11s, YOLOv8 Cap)
│   ├── static/                    # CSS giao diện chuyên nghiệp
│   └── templates/                 # Giao diện Jinja2 (Dashboard, Phân tích, Tiếp nhận tin báo)
├── datasets/                      # Tập dữ liệu kiểm thử độc lập (unified_helmet_cap_plate)
├── scripts/
│   └── benchmark_models_and_ocr.py # Kịch bản đo lường định lượng độc lập mô hình và OCR
├── run_app.bat                    # Script khởi động một chạm trên Windows
├── requirements.txt               # Danh mục thư viện phụ thuộc
└── README.md                      # Tài liệu tổng quan dự án
```

---

## 5. Hướng Dẫn Cài Đặt & Khởi Chạy

### Cách 1: Khởi chạy nhanh bằng file Batch (Windows)
Chỉ cần nhấp đúp chuột vào tệp:
```cmd
run_app.bat
```
*(Tệp script sẽ tự động kiểm tra môi trường Python, kích hoạt venv nếu có, mở trình duyệt tại `http://127.0.0.1:5000` và khởi chạy hệ thống)*.

### Cách 2: Khởi chạy thủ công từ Terminal / PowerShell
```bash
# 1. Cài đặt các thư viện phụ thuộc
pip install -r requirements.txt

# 2. Khởi chạy ứng dụng
python helmet_app/app.py
```
Truy cập giao diện tại: `http://127.0.0.1:5000`
