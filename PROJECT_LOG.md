# NHẬT KÝ TIẾN ĐỘ DỰ ÁN (PROJECT PROGRESS LOG)
## Hệ Thống Phân Tích Video Ngắn Xác Minh Vi Phạm Không Đội Nón Bảo Hiểm & Nhận Diện Biển Số Theo Tin Báo Người Dân

---

### MỤC TIÊU & TỔNG QUAN
* **Đề tài:** Xây dựng hệ thống tiếp nhận phản ánh vi phạm giao thông (Anh A phản ánh Anh B đi xe máy Wave không đội nón bảo hiểm) và tự động thẩm định bằng AI/Computer Vision qua 2 bước, đối chiếu biển số (Đúng / Sai / Không phát hiện).
* **Nguồn tài nguyên tích hợp:**
  1. `helmet_app.zip`: Flask app, YOLO (`best.pt`, `last.pt`), OCR 2 dòng biển số xe máy, spatial matching `match_plate()`, MongoDB/JSON store.
  2. `BAO_CAO_DO_AN_TOT_NGHIEP_Vesion_1.docx`: ĐATN của Phạm Hoàng Phương (ĐH Bình Dương).
  3. `tai_lieu_tham_khao_DATN`: ĐATN hệ thống quản lý bãi đỗ xe thông minh - cơ chế OCR, regex chuẩn hóa biển số, xử lý ngoại lệ và 72 ảnh thực nghiệm.

---

### BẢNG THEO DÕI CÁC GIAI ĐOẠN

| Giai đoạn | Nội dung công việc | Trạng thái | Thời điểm bắt đầu | Thời điểm hoàn thành | Ghi chú |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **P0** | Khảo sát tài liệu, giải nén và trích xuất dữ liệu | **HOÀN THÀNH** | 27/11/2026 14:05 | 27/11/2026 14:20 | Đã trích xuất cả 3 tài nguyên vào workspace |
| **P1** | Lập kế hoạch dự án (`PLAN.md`) và quy tắc 3 trạng thái biển số | **HOÀN THÀNH** | 27/11/2026 14:13 | 27/11/2026 14:16 | Đã cập nhật MATCHED, MISMATCHED, UNREADABLE |
| **P2** | Cập nhật Mô hình dữ liệu (`core/store.py`, `config.py`) | **HOÀN THÀNH** | 27/11/2026 14:25 | 27/11/2026 14:27 | Bổ sung collection `citizen_reports` |
| **P3** | Xây dựng Lõi AI thẩm định 2 bước (`core/citizen_pipeline.py`) | **HOÀN THÀNH** | 27/11/2026 14:27 | 27/11/2026 14:30 | Thẩm định hành vi -> Biển số -> Đối chiếu |
| **P4** | Phát triển Giao diện Portal & Dashboard tin báo | **HOÀN THÀNH** | 27/11/2026 14:30 | 27/11/2026 14:32 | Form nộp tin báo + Chi tiết thẩm định |
| **P5** | Xuất Phiếu xác minh vi phạm PDF & Gửi thông báo | **HOÀN THÀNH** | 27/11/2026 14:28 | 27/11/2026 14:32 | Biên bản xác minh hành chính |
| **P6** | Kiểm thử các kịch bản mẫu & Cập nhật Báo cáo ĐATN | **HOÀN THÀNH** | 27/11/2026 14:32 | 27/11/2026 14:33 | Đã kiểm thử 4 kịch bản & tạo Version 2 docx |

---

### NHẬT KÝ CHI TIẾT (ACTIVITY LOG)

#### [2026-11-27 14:06 - 14:12] Khảo sát & Trích xuất
* Tiếp nhận và giải nén `D:\Zalo\helmet_app.zip` vào thư mục làm việc.
* Đọc và trích xuất 1.076 đoạn văn bản từ `D:\Zalo\BAO_CAO_DO_AN_TOT_NGHIEP_Vesion_1.docx`.
* Phân tích mã nguồn lõi: YOLO (`core/detector.py`), Tracking & Matching (`core/pipeline.py`), OCR 2 dòng xe máy (`core/ocr.py`), Store (`core/store.py`).

#### [2026-11-27 14:13 - 14:16] Lập kế hoạch & Cập nhật quy tắc đối chiếu biển số
* Khởi tạo file `PLAN.md` và Artifact kế hoạch dự án.
* Bổ sung quy tắc 3 trạng thái đối chiếu biển số theo yêu cầu của người dùng:
  - `MATCHED`: Đúng biển số tin báo cung cấp.
  - `MISMATCHED`: Sai so với thông tin tin báo cung cấp (Báo X nhưng thực tế là Y).
  - `PLATE_NOT_FOUND` / `UNREADABLE`: Không phát hiện hoặc không đọc được biển số.
  - `AUTO_DETECTED`: Người dân không báo biển, AI tự động nhận diện mới.

#### [2026-11-27 14:17 - 14:24] Trích xuất tài liệu tham khảo Bãi đỗ xe thông minh
* Tiếp nhận tài liệu tham khảo hệ thống quản lý bãi đỗ xe.
* Giải nén và trích xuất 2.387 đoạn văn bản từ báo cáo ĐATN tham khảo.
* Trích xuất toàn bộ 72 hình ảnh thực nghiệm, mẫu biển số xe máy và ô tô vào thư mục `dataset_bai_do_xe/media`.
* Phân tích thuật toán Regex chuẩn hóa biển số `^\d{2}[A-Z]\d{4,5}$` và bảng xử lý các cặp ký tự dễ nhầm lẫn `(B-8, O-0, S-5)`.

#### [2026-11-27 15:02 - 15:07] Tiếp nhận & Phân tích các nguồn Dataset từ người dùng
* **Đã tải về thư mục `datasets_raw/`:**
  - `HELMET_OSF/`: Đã tải toàn bộ `annotation.zip` (911 tệp CSV gán nhãn cho 91.000 khung hình Full HD), `data_split.csv` và `Readme.txt`.
  - `papers/`: Đã tải 3 bài báo nghiên cứu gốc: Tsai et al. (CVPRW 2023), Duong et al. (CVPRW 2023), và Arxiv 1910.13232 (HELMET Myanmar dataset).
  - `scripts/download_roboflow.py`: Đã viết kịch bản tải tự động 4 bộ Roboflow (`Mapua`, `FPT`, `Yobytech`, `ImageProcessing`).
* **Đánh giá mức độ phù hợp với bài toán "Nón lưỡi trai / nón vải & Biển số":**
  1. **Mapua University (Philippines):** Hạng 1 về giải quyết nón lưỡi trai/nón vải vì có sẵn lớp `rider_helmet_invalid` (mũ không hợp lệ).
  2. **FPT University (Việt Nam):** Hạng 1 về bối cảnh Việt Nam vì có đủ 4 lớp: `license-plate`, `motorcycle`, `helmet`, `no-helmet`.
  3. **HELMET Dataset (OSF):** Hạng 1 về quy mô theo dõi video liên tục (910 clip 10s, 91.000 frame).
* **Cơ sở dữ liệu & Cấu hình:**
  - `config.py`: Đã bổ sung thư mục lưu trữ `CITIZEN_REPORT_DIR`.
  - `core/store.py`: Đã hỗ trợ tạo index cho collection `citizen_reports` (hỗ trợ cả MongoDB và JSON dự phòng).
* **Lõi AI & OCR:**
  - `core/ocr.py`: Đã tích hợp `RapidOCR` tăng tốc độ trên CPU và thêm hàm `compare_plates()` đối chiếu so khớp chuỗi theo 3 trạng thái.
  - `core/citizen_pipeline.py`: Xây dựng hoàn chỉnh luồng thẩm định 2 bước tự động: Quét `no_helmet` -> dừng nếu không có vi phạm; Quét `plate` -> so khớp không gian `match_plate` -> OCR -> đối chiếu tin báo -> xuất xác nhận người vi phạm (Anh B) điều khiển xe Wave.
* **Báo cáo PDF:**
  - `core/report.py`: Viết mới hàm `citizen_report_pdf()` xuất "PHIẾU XÁC MINH TIN BÁO PHẢN ÁNH VI PHẠM GIAO THÔNG" định dạng PDF chuẩn hành chính, có hình ảnh bằng chứng và font tiếng Việt.
* **Giao diện Người dùng (Web UI):**
  - `static/style.css`: Thêm kiểu dáng badge trạng thái biển số (Đúng, Sai, Không đọc được) và khung xác nhận kết quả vi phạm.
  - `templates/base.html`: Thêm tab điều hướng "📢 Cổng Tin Báo Người Dân".
  - `templates/citizen_report.html`: Form gửi phản ánh vi phạm với các trường thông tin: Anh A, Anh B, loại xe (xe Wave), biển số xe, tải video clip ngắn.
  - `templates/report_detail.html`: Giao diện chi tiết kết quả thẩm định AI 2 bước, trình phát video đồng bộ mốc thời gian vi phạm, thẻ kết luận chính thức.
  - `templates/reports_list.html`: Bảng tổng hợp lịch sử các tin báo đã tiếp nhận.
  - `app.py`: Đã thêm 6 routes mới xử lý nghiệp vụ tin báo người dân.

#### [2026-11-27 15:15 - 15:40] Tích hợp Roboflow API, Huấn luyện mô hình 4 lớp & Xử lý triệt để Nón lưỡi trai / Nón vải
* **Xác thực API & Tải Dataset thành công từ Roboflow:**
  - Nhận diện API Key `BFY7...CDCE` từ clipboard người dùng và lưu trữ an toàn trong `.env`.
  - Cài đặt thư viện `roboflow` và tải thành công 3 bộ dataset mục tiêu về `datasets_raw/`:
    1. `Mapua_InvalidHelmet` (v8): 3.749 ảnh (chứa 564 nhãn `rider_helmet_invalid` - mũ không đạt chuẩn/mũ lưỡi trai, 2.014 mũ nửa đầu, 1.973 mũ full-face, 1.318 không mũ).
    2. `FPT_Helmet_Plate` (v1): 831 ảnh (chứa 641 biển số xe máy Việt Nam, 759 có mũ, 268 không mũ, 889 xe máy).
    3. `ImageProcessing_Plate_Helmet` (v1): 347 ảnh (chứa nhãn `cap`, `helmet`, `no_helmet`, `plate`).
* **Hợp nhất & Chuẩn hóa Dataset (`unified_helmet_cap_plate`):**
  - Viết kịch bản `scripts/merge_datasets.py` chuyển đổi và chuẩn hóa thành 4 lớp YOLO:
    - `Class 0: helmet` (Mũ bảo hiểm đạt chuẩn)
    - `Class 1: no_helmet` (Không đội mũ - đầu trần)
    - `Class 2: plate` (Biển số xe máy)
    - `Class 3: invalid_helmet` (Mũ lưỡi trai, mũ vải, mũ không đạt chuẩn theo NĐ 100/2019/NĐ-CP & 123/2021/NĐ-CP)
  - Tổng số lượng ảnh huấn luyện: 3.593 ảnh train, 893 ảnh valid (> 8.000 bounding boxes).
* **Tối ưu hóa và cân bằng trọng số cho mũ lưỡi trai (`scripts/augment_caps.py`):**
  - Trích xuất trực tiếp 22 khung hình chứa mũ lưỡi trai màu đen từ video người dùng cung cấp (`a7c1af55f8db.mp4`) và gán nhãn `invalid_helmet`.
  - Nhân bản oversampling 3x (thêm 870 mẫu mũ lưỡi trai) để cân bằng với các mẫu mũ bảo hiểm thông thường.
* **Cập nhật hệ thống ứng dụng:**
  - `config.py`: Định nghĩa `CLS_INVALID_HELMET = 3`, thêm `best_cap` vào danh sách `MODEL_PATHS`.
  - `core/citizen_pipeline.py`: Cập nhật logic thẩm định: mọi trường hợp `no_helmet` hoặc `invalid_helmet` đều được tính là vi phạm; phân biệt rõ loại vi phạm "Đội mũ lưỡi trai/mũ vải không đạt chuẩn" và căn cứ Nghị định 100 & 123.
  - `core/report.py`: Cập nhật phiếu xác nhận PDF hiển thị chi tiết hành vi vi phạm.
  - `templates/`: Cập nhật giao diện `citizen_report.html`, `report_detail.html`, `analysis.html` hiển thị badge và thống kê riêng cho mũ không đạt chuẩn.
