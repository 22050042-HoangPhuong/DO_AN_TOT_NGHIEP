---
title: He Thong Giam Sat Vi Pham Mu Bao Hiem
emoji: 🛡️
colorFrom: blue
colorTo: cyan
sdk: docker
app_port: 7860
pinned: false
---

# Hệ Thống Giám Sát Vi Phạm Mũ Bảo Hiểm & Biển Số Xe Giao Thông

Hệ thống ứng dụng Thị giác Máy tính (AI Computer Vision), học sâu YOLOv8/YOLO11, mô hình Re-Identification (MobileNetV3) và nhận diện ký tự quang học (OCR) để tự động phát hiện, phân tích và lập hồ sơ xử phạt vi phạm giao thông theo quy định tại Nghị định 100/2019/NĐ-CP và Nghị định 123/2021/NĐ-CP.

---

## 1. Tính Năng Nổi Bật

- **Phát hiện đa lớp hành vi vi phạm mũ bảo hiểm:**
  - Nhận diện người điều khiển xe máy để đầu trần (không đội mũ bảo hiểm).
  - Phân loại và phát hiện mũ lưỡi trai, mũ vải, mũ thời trang không đạt chuẩn kỹ thuật (theo quy định đều bị xử phạt như hành vi không đội mũ bảo hiểm).
  - Nhận diện người đội mũ bảo hiểm đạt chuẩn kỹ thuật.
- **Phân định triệt để Người lái xe vs Người đi bộ (Pedestrian Filtering):**
  - Áp dụng thuật toán ghép 3 mảnh ghép: **Đầu trần $\rightarrow$ Thân người $\rightarrow$ Xe máy / Biển số**.
  - Kiểm tra hình học tiền cảnh/hậu cảnh: Loại bỏ hoàn toàn người đi bộ tiền cảnh che xe máy ở xa dựa trên tỷ lệ kích thước (`Scale ratio`) và độ lệch trục ngang (`Axis alignment`).
  - Phân biệt bằng chuyển động (Object Tracking): Người đi bộ lướt ngang qua xe đang đỗ sẽ bị loại bỏ theo quỹ đạo chuyển động.
- **Nhận diện biển số xe tự động (License Plate Recognition & OCR):**
  - Tự động khoanh vùng biển số xe máy nằm đồng trục dưới người lái.
  - Sử dụng thuật toán OCR đa tầng (RapidOCR / EasyOCR) kết hợp cơ chế bỏ phiếu (`Voting`) qua nhiều khung hình chất lượng cao để xuất biển số chính xác.
- **Cổng tiếp nhận tin báo phản ánh từ người dân (Citizen Report Portal):**
  - Tiếp nhận thông tin phản ánh và video ngắn bằng chứng từ nhân dân.
  - Cơ chế đối soát 2 bước: Bước 1 xác minh có vi phạm hay không $\rightarrow$ Bước 2 đối chiếu biển số xe AI đọc được với biển số người dân khai báo.
  - **Cơ chế 2 góc nhìn:**
    - *Góc nhìn Người báo tin:* Xem video, bảng đối chiếu và gửi ý kiến xác nhận (Đồng ý/Không đồng ý + Ghi chú) về kết quả AI.
    - *Góc nhìn Giám sát Giao thông:* Giao diện chuyên nghiệp phục vụ báo cáo Hội đồng / Lãnh đạo, tích hợp ảnh cận cảnh, ảnh toàn cảnh hiện trường, công cụ xác minh biển số và chuỗi snapshot theo thời gian.
- **Phân tích Video & Giám sát Camera trực tiếp (Live Stream):**
  - Hỗ trợ tải video giao thông lên phân tích theo lô với thanh tiến trình thời gian thực.
  - Kết nối Camera trực tiếp (Webcam hoặc RTSP IP Camera).
- **Xuất biên bản xử phạt chuẩn PDF:**
  - Tự động xuất biên bản xác minh / biên bản xử phạt vi phạm hành chính định dạng PDF kèm ảnh chứng cứ sắc nét.

---

## 2. Yêu Cầu Hệ Thống

- Hệ điều hành: Windows 10/11, Linux, macOS.
- Python: Phiên bản 3.9 trở lên (Khuyên dùng Python 3.10 hoặc 3.11).
- GPU (Tuỳ chọn): NVIDIA GPU hỗ trợ CUDA (hệ thống tự động chuyển sang CPU nếu không có GPU).

---

## 3. Cài Đặt & Khởi Chạy

### Cách 1: Khởi chạy nhanh bằng file Batch (Windows)
Chỉ cần nhấp đúp vào tệp:
```cmd
run_app.bat
```
*(Tệp bat sẽ tự động kiểm tra Python, kích hoạt môi trường ảo nếu có, mở trình duyệt tại `http://127.0.0.1:5000` và khởi chạy máy chủ)*.

### Cách 2: Khởi chạy thủ công từ dòng lệnh

1. **Cài đặt các thư viện cần thiết:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Cấu hình môi trường (Tuỳ chọn):**
   ```bash
   cp .env.example .env
   ```

3. **Chạy ứng dụng:**
   ```bash
   python helmet_app/app.py
   ```

4. **Truy cập giao diện Web:**
   Mở trình duyệt web tại địa chỉ: `http://127.0.0.1:5000`

---

## 4. Cấu Trúc Dự Án

```
├── helmet_app/
│   ├── app.py                     # Máy chủ Flask chính và định tuyến API
│   ├── config.py                  # Cấu hình đường dẫn, model, ngưỡng tin cậy
│   ├── core/
│   │   ├── detector.py            # Nhận diện mũ bảo hiểm và biển số (YOLO)
│   │   ├── rider_detector.py      # Phân định người lái xe vs người đi bộ (3 mảnh ghép)
│   │   ├── cap_classifier.py      # Phân loại mũ lưỡi trai / nón vải vi phạm
│   │   ├── pipeline.py            # Luồng theo dõi đối tượng và gom cụm bằng chứng
│   │   ├── citizen_pipeline.py    # Luồng thẩm định tin báo phản ánh nhân dân
│   │   ├── ocr.py                 # Nhận diện ký tự biển số xe (RapidOCR/EasyOCR)
│   │   ├── reid.py                # MobileNetV3 Re-ID trích xuất đặc trưng ngoại hình
│   │   ├── report.py              # Tạo biên bản xử phạt PDF
│   │   └── store.py               # Quản lý CSDL (MongoDB / JSON dự phòng)
│   ├── models/                    # Trọng số mô hình đã huấn luyện (YOLO11, YOLOv8)
│   ├── static/                    # Tệp CSS giao diện hiện đại tông xanh nước nhạt
│   └── templates/                 # Các trang HTML giao diện người dùng
├── scripts/                       # Các công cụ kiểm thử, chuẩn hóa dữ liệu
├── run_app.bat                    # Script chạy nhanh ứng dụng một cú nhấp chuột
├── requirements.txt               # Danh sách thư viện Python phụ thuộc
└── README.md                      # Tài liệu hướng dẫn dự án
```

---

## 5. Căn Cứ Pháp Lý Áp Dụng

Hệ thống áp dụng các quy chuẩn kỹ thuật và điều khoản xử phạt theo pháp luật Việt Nam:
- **Quy chuẩn kỹ thuật quốc gia QCVN 2:2008/BKHCN** về Mũ bảo hiểm cho người đi mô tô, xe máy.
- **Nghị định 100/2019/NĐ-CP** và **Nghị định 123/2021/NĐ-CP**:
  - *Điểm b Khoản 2 Điều 6:* Phạt tiền từ 400.000 – 600.000 VNĐ đối với người điều khiển xe mô tô, xe gắn máy không đội "mũ bảo hiểm cho người đi mô tô, xe máy".
  - *Điểm n Khoản 2 Điều 6:* Phạt tiền từ 400.000 – 600.000 VNĐ đối với người điều khiển xe mô tô, xe gắn máy đội "mũ bảo hiểm cho người đi mô tô, xe máy" không cài quai đúng quy cách.
  - Các loại mũ lưỡi trai, mũ vải, mũ thể thao, mũ thời trang không đáp ứng quy chuẩn kỹ thuật đều bị xử lý theo khung hình phạt không đội mũ bảo hiểm.
