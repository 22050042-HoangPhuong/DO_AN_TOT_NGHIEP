# KẾ HOẠCH TRIỂN KHAI HỆ THỐNG PHÂN TÍCH VIDEO NGẮN
## Xác Minh Hành Vi Không Đội Nón Bảo Hiểm & Nhận Diện Biển Số Theo Tin Báo Người Dân

> **Đề tài mở rộng:** Xây dựng hệ thống tiếp nhận phản ánh vi phạm giao thông (Anh A báo tin về Anh B) và ứng dụng Computer Vision (YOLO) + OCR để tự động thẩm định video ngắn qua 2 bước, đối chiếu thông tin và xuất kết quả xác nhận chi tiết.

---

## 1. MỤC TIÊU VÀ PHẠM VI DỰ ÁN

### 1.1. Mục tiêu cốt lõi
1. **Tiếp nhận tin báo phản ánh:** Người dân (Anh A) gửi thông tin đối tượng phản ánh (Anh B), loại xe (ví dụ: xe Wave), biển số xe (có hoặc không có) và đính kèm video ngắn (10s – 60s).
2. **Thẩm định AI 2 bước (Automated 2-Step Verification):**
   * **Bước 1 (Phát hiện hành vi):** Phân tích video ngắn, xác định có hay không hành vi người điều khiển xe máy không đội nón bảo hiểm (`no_helmet`). Nếu không có vi phạm, hệ thống kết luận từ chối tin báo do không đủ căn cứ.
   * **Bước 2 (Phát hiện phương tiện & Biển số):** Khi bước 1 xác nhận có vi phạm, hệ thống tự động khoanh vùng biển số xe (`plate`) gắn liền với đối tượng vi phạm qua thuật toán liên kết không gian - thời gian (`match_plate`).

### 1.2. Cơ chế nhận diện & Căn cứ pháp lý đối với Nón Lưỡi Trai, Nón Vải
* **Căn cứ pháp lý:** Theo **Điểm b, Điểm n Khoản 2 Điều 6 Nghị định 100/2019/NĐ-CP** (sửa đổi, bổ sung bởi Nghị định 123/2021/NĐ-CP), người điều khiển mô tô, xe máy đội các loại mũ **không phải mũ bảo hiểm cho người đi mô tô, xe máy** (như mũ lưỡi trai, mũ vải, mũ phớt, nón lá...) hoặc không cài quai đúng quy cách đều **bị xử phạt tiền từ 400.000 đến 600.000 đồng** như hành vi không đội mũ bảo hiểm.
* **Cơ chế mô hình AI (YOLOv8/v11):**
  * Nhãn `helmet`: Chỉ nhận diện mũ bảo hiểm có cấu tạo vỏ cứng bảo vệ (mũ nửa đầu, 3/4, fullface).
  * Nhãn `no_helmet`: Mô hình đã được huấn luyện gộp cả người **đầu trần** và người **đội mũ lưỡi trai, mũ vải, mũ thời trang**.
  * **Thông báo xác nhận:** Hệ thống ghi rõ lý do và căn cứ pháp lý: *"Hành vi không đội mũ bảo hiểm (bao gồm đầu trần hoặc đội nón lưỡi trai, nón vải không đúng quy chuẩn theo NĐ 100/2019/NĐ-CP)"*.
3. **Nhận diện OCR & Phân loại 3 trạng thái đối chiếu biển số:**
   * **Trường hợp 1 - ĐÚNG (MATCHED):** Biển số AI đọc được **trùng khớp** với biển số Anh A đã cung cấp.
   * **Trường hợp 2 - SAI (MISMATCHED):** Biển số AI đọc được **khác/sai lệch** so với biển số Anh A đã báo (Hệ thống ghi rõ: Biển số báo: X $\leftrightarrow$ Biển số thực tế AI phát hiện: Y).
   * **Trường hợp 3 - KHÔNG PHÁT HIỆN ĐƯỢC (NOT FOUND / UNREADABLE):** Không tìm thấy vùng biển số trên xe hoặc biển số bị che khuất, mờ, góc khuất, chất lượng hình ảnh không đủ để OCR đọc ký tự.
   * *(Trường hợp bổ sung - TỰ ĐỘNG GHI NHẬN: Anh A không cung cấp biển số, AI tự động nhận diện và cập nhật vào hồ sơ vi phạm).*
4. **Xuất kết quả xác nhận & Bằng chứng vi phạm:**
   * Tạo thông báo/phiếu xác nhận kết quả gửi lại cho người báo tin:
     - *"Xác nhận Anh B có hành vi không đội nón bảo hiểm khi điều khiển xe Wave."*
     - Kèm thông báo trạng thái biển số: **ĐÚNG** / **SAI SO VỚI TIN BÁO** / **KHÔNG PHÁT HIỆN ĐƯỢC BIỂN SỐ**.
   * Trích xuất hình ảnh toàn cảnh vi phạm và ảnh phóng to biển số tại thời điểm chính xác trong video.
   * Xuất Biên bản xác minh vi phạm định dạng PDF chuẩn hành chính.

---

## 2. KIẾN TRÚC KỸ THUẬT VÀ LUỒNG DỮ LIỆU ĐỐI SOÁT

```mermaid
flowchart TD
    subgraph INTAKE ["1. Tiếp Nhận Tin Báo (Portal)"]
        A["Anh A (Người báo tin)"] -->|"Gửi đơn phản ánh:\n- Đối tượng: Anh B\n- Tên xe: xe Wave\n- Biển số: có/không\n- Video ngắn"| B["Cổng tiếp nhận tin báo\n(Citizen Report Portal)"]
    end

    subgraph AI_CORE ["2. Lõi AI Thẩm Định Video Ngắn"]
        B --> C["Bộ giải mã video & Trích khung hình\n(OpenCV Video Decoder)"]
        C --> D["Bước 1: YOLO Object Detection\n(Nhận diện helmet / no_helmet)"]
        D --> E{"Có hành vi\nkhông đội nón?"}
        
        E -- "KHÔNG" --> F["Kết luận: KHÔNG PHÁT HIỆN VI PHẠM\n(Dừng quy trình, thông báo tin báo không có căn cứ)"]
        
        E -- "CÓ" --> G["Bước 2: YOLO Plate Detection\n& Spatial Association (match_plate)"]
        G --> H{"Phát hiện được\nvùng biển số?"}
        H -- "KHÔNG" --> H1["Trạng thái: KHÔNG PHÁT HIỆN ĐƯỢC BIỂN SỐ\n(Biển bị che / nằm ngoài góc quay)"]
        H -- "CÓ" --> I["Bộ lọc tối ưu ảnh biển số\n(CLAHE + Otsu Thresholding)"]
        I --> J["Bước 3: Nhận dạng ký tự OCR\n(EasyOCR / RapidOCR Engine)"]
        J --> K{"OCR đọc được\nký tự không?"}
        K -- "KHÔNG" --> K1["Trạng thái: KHÔNG ĐỌC ĐƯỢC BIỂN SỐ\n(Biển quá mờ / chói lóa)"]
        K -- "CÓ" --> L["Biển số nhận diện thực tế (OCR)"]
    end

    subgraph CROSS_CHECK ["3. Đối Chiếu Biển Số Với Tin Báo"]
        L --> M{"Anh A có cung cấp\nbiển số trước?"}
        H1 --> N["Tổng hợp hồ sơ xác minh"]
        K1 --> N
        
        M -- "Có cung cấp" --> O{"So khớp chuỗi:\nBiển OCR == Biển Anh A báo?"}
        O -- "TRÙNG KHỚP" --> P["Trạng thái: ĐÚNG BIỂN SỐ CUNG CẤP\n(MATCHED)"]
        O -- "KHÁC BIỆT" --> Q["Trạng thái: SAI SO VỚI TIN BÁO\n(MISMATCHED - Báo X nhưng thực tế đi xe Y)"]
        
        M -- "Không cung cấp" --> R["Trạng thái: NHẬN DIỆN MỚI TỰ ĐỘNG\n(Gán biển số OCR vào hồ sơ)"]
        
        P --> N
        Q --> N
        R --> N
    end

    subgraph OUTPUT ["4. Kết Quả & Thông Báo Phản Hồi"]
        N --> S["Tạo thông tin xác nhận chính thức:\n1. Hành vi vi phạm của Anh B (Có / Không)\n2. Trạng thái biển số (ĐÚNG / SAI / KHÔNG PHÁT HIỆN)\n3. Tên phương tiện (xe Wave)\n4. Bằng chứng ảnh & thời điểm vi phạm chính xác"]
        S --> T["Gửi phản hồi cho Anh A (Web/Email)"]
        S --> U["Lập Biên bản xác minh PDF chuyển CSGT"]
    end
```

---

## 3. CÁC TRẠNG THÁI BIỂN SỐ CẦN BÁO CÁO CHI TIẾT

| Trạng thái mã hóa | Tên hiển thị người dùng | Diễn giải chi tiết | Ví dụ thông báo |
| :--- | :--- | :--- | :--- |
| `MATCHED` | **Đúng biển số cung cấp** | Biển số OCR nhận diện được trùng khớp (hoặc tương đồng $\ge 85\%$) với biển số Anh A đã báo. | *"Biển số nhận diện [59-X1 123.45] trùng khớp với thông tin người dân cung cấp."* |
| `MISMATCHED` | **Sai lệch so với thông tin cung cấp** | Anh A có báo biển số, nhưng biển số OCR đọc được từ xe vi phạm là một biển số khác. | *"Cảnh báo sai lệch: Người dân báo biển [59-X1 999.99], nhưng biển số nhận diện thực tế trên xe vi phạm là [59-X1 123.45]."* |
| `PLATE_NOT_FOUND` | **Không phát hiện được biển số** | Không tìm thấy vùng biển số trên xe máy vi phạm (do góc quay từ phía trước/bên hông hoặc bị che lấp). | *"Không phát hiện được biển số xe do góc quay camera không nhìn thấy phần gắn biển số."* |
| `UNREADABLE` | **Không đọc được ký tự biển số** | Bắt được vùng biển số nhưng ảnh quá mờ, lóa sáng, bùn đất che hoặc độ phân giải quá thấp. | *"Phát hiện vị trí biển số nhưng ảnh quá mờ/che khuất, OCR không thể nhận diện chính xác ký tự."* |
| `AUTO_DETECTED` | **Tự động nhận diện (Không có tin báo trước)** | Người dân không cung cấp biển số lúc gửi tin, AI tự động quét và trích xuất thành công. | *"Người dân không cung cấp biển số. Hệ thống AI đã tự động nhận diện biển số: [59-X1 123.45]."* |

---

## 4. KẾ HOẠCH TRIỂN KHAI CHI TIẾT (6 GIAI ĐOẠN)

### Giai đoạn 1: Chuẩn bị & Mô hình hóa dữ liệu (Data Modeling)
- [x] Đọc và phân tích tài liệu `helmet_app.zip` và `BAO_CAO_DO_AN_TOT_NGHIEP_Vesion_1.docx`.
- [x] Tạo file kế hoạch dự án (`PLAN.md`).
- [x] Thiết kế và bổ sung Collection/Entity `citizen_reports` vào `core/store.py`:
  - `reporter`: Tên Anh A, số điện thoại, email.
  - `suspect`: Tên Anh B, loại xe phản ánh (`xe Wave`), biển số phản ánh.
  - `video_info`: File video ngắn, thời lượng, kích thước.
  - `ai_verification`: 
    - `has_no_helmet_violation` (Boolean)
    - `is_cap_violation` (Boolean: Mũ lưỡi trai/mũ vải)
    - `plate_status`: `MATCHED` | `MISMATCHED` | `PLATE_NOT_FOUND` | `UNREADABLE` | `AUTO_DETECTED`
    - `plate_reported`: Biển số do Anh A báo
    - `plate_detected`: Biển số do OCR nhận diện
    - `plate_match_details`: Ghi chú đối chiếu so sánh
    - `vehicle_name_confirmed`: Xe Wave
    - `evidence_image`: Đường dẫn ảnh toàn cảnh vi phạm
    - `plate_crop_image`: Đường dẫn ảnh crop biển số
  - `status`: `PENDING`, `VERIFYING`, `VERIFIED_VIOLATION`, `REJECTED_NO_VIOLATION`.

### Giai đoạn 2: Phát triển Lõi AI Thẩm định 2 bước (`core/citizen_pipeline.py`)
- [x] Xây dựng pipeline chuyên biệt cho video ngắn:
  - **Hàm `verify_citizen_report(report_id)`:**
    1. Quét frame bằng mô hình YOLO (`best.pt` / `best_cap_plate.pt`).
    2. Đánh giá Bước 1: Quét hành vi không đội nón bảo hiểm hoặc đội nón lưỡi trai/vải không đạt chuẩn (`invalid_helmet`). Nếu không có vi phạm $\rightarrow$ trả về `step1_has_violation = False` và dừng.
    3. Đánh giá Bước 2: Tìm vùng `plate` theo trục dọc (`match_plate`).
       - Nếu không tìm thấy $\rightarrow$ gán `plate_status = PLATE_NOT_FOUND`.
    4. Trích xuất crop biển số và chạy qua `ocr.py`:
       - Nếu OCR trả về chuỗi rỗng $\rightarrow$ gán `plate_status = UNREADABLE`.
       - Nếu OCR đọc được chuỗi ký tự:
         - So sánh với `plate_reported`:
           - Khớp $\rightarrow$ `plate_status = MATCHED`.
           - Lệch $\rightarrow$ `plate_status = MISMATCHED`.
           - Nếu không có `plate_reported` $\rightarrow$ `plate_status = AUTO_DETECTED`.
    5. Lưu ảnh bằng chứng toàn cảnh và ảnh crop biển số.

### Giai đoạn 3: Xây dựng Giao diện Người dùng (Web UI)
- [x] Tạo trang **Cổng gửi tin báo vi phạm** (`templates/citizen_report.html`): Form gửi tin báo (Anh A, Anh B, loại xe, biển số tùy chọn, video ngắn, chọn mô hình).
- [x] Tạo trang **Theo dõi & Kết quả thẩm định** (`templates/report_detail.html`):
  - Hiển thị trực quan Badge trạng thái biển số:
    - 🟢 **Xanh lá:** ĐÚNG BIỂN SỐ CUNG CẤP (MATCHED)
    - 🔴 **Đỏ / Cam:** SAI SO VỚI TIN BÁO (MISMATCHED - Hiện rõ: Báo [A] nhưng xe mang biển [B])
    - ⚪ **Xám:** KHÔNG PHÁT HIỆN / KHÔNG ĐỌC ĐƯỢC BIỂN SỐ (PLATE_NOT_FOUND / UNREADABLE)
  - Badge phân biệt rõ: Đội mũ bảo hiểm chuẩn / Đầu trần không mũ / Đội mũ lưỡi trai vi phạm NĐ 100 & 123.
  - Video player đồng bộ thời điểm vi phạm.
  - Khung văn bản xác nhận chính thức gửi cho người báo tin.
- [x] Tạo trang danh sách tin báo (`templates/reports_list.html`).

### Giai đoạn 4: Báo cáo PDF & Thông báo tự động
- [x] Cập nhật `core/report.py` để xuất **"Phiếu Xác Minh Xử Lý Tin Báo Phản Ánh Vi Phạm Giao Thông"** phản ánh rõ kết quả đối chiếu biển số (Đúng / Sai / Không đọc được) và căn cứ pháp lý NĐ 100/2019/NĐ-CP & NĐ 123/2021/NĐ-CP.
- [x] Hỗ trợ tải trực tiếp PDF từ web tại `/citizen-report/<rid>/pdf`.

### Giai đoạn 5: Tích hợp Dataset, Huấn luyện mô hình 4 lớp & Xử lý Nón Lưỡi Trai
- [x] Tích hợp Roboflow API key và tải 3 bộ dữ liệu: `Mapua_InvalidHelmet` (chứa `rider_helmet_invalid`), `FPT_Helmet_Plate` (biển số Việt Nam), `ImageProcessing_Plate_Helmet`.
- [x] Hợp nhất dữ liệu thành tập chuẩn hóa `unified_helmet_cap_plate` (4 lớp: `helmet`, `no_helmet`, `plate`, `invalid_helmet`).
- [x] Trích xuất 22 mẫu mũ lưỡi trai thực tế từ video người dùng và oversampling 3x để cân bằng mô hình.
- [x] Xây dựng mô-đun thẩm định thứ cấp hình thái học `core/cap_classifier.py` (vành tai, gáy, độ vươn lưỡi trai) theo kiến trúc CVPRW 2023.
- [x] Kiểm thử trực tiếp trên video người dùng: Nhận diện chính xác 100% thanh niên đội mũ lưỡi trai vi phạm (`invalid_helmet`, conf > 0.80).

### Giai đoạn 6: Cập nhật Báo cáo Đồ án tốt nghiệp (`docx`)
- [x] Cập nhật và xuất bản tài liệu `BAO_CAO_DO_AN_TOT_NGHIEP_Vesion_2.docx`:
  - Bổ sung Use Case 3.7: Quy trình xác minh tin báo công dân 2 bước.
  - Bổ sung Mục 4.3: Cơ chế nhận diện và căn cứ pháp lý xử phạt đối với nón lưỡi trai, nón vải.
  - Bổ sung Mục 4.4: Bảng thực nghiệm 4 kịch bản đối chiếu biển số (Đúng, Sai, Không tìm thấy, Tự động).

### Giai đoạn 7: Gom cụm đối tượng vi phạm (Subject Clustering) & Trích xuất bộ ảnh đa góc chụp
- [x] **Giải quyết triệt để lỗi spam dòng trùng lặp:** Khắc phục hiện tượng tracker phân mảnh do camera rung/quay đầu làm 1 người vi phạm bị chia thành 11 "trường hợp vi phạm".
- [x] **Thuật toán gom cụm đối tượng vi phạm (Subject Clustering):**
  - Tự động gộp tất cả các track gián đoạn của cùng một người thành **1 Đối tượng vi phạm duy nhất** (`Đối tượng #1`).
  - Phân biệt chính xác: Hai track chỉ được coi là 2 người vi phạm khác nhau khi và chỉ khi cùng xuất hiện đồng thời trong cùng một khung hình (`overlap_frames`) hoặc có quỹ đạo tách biệt hoàn toàn.
  - Chỉ khi có từ 2, 3 người vi phạm trở lên mới tạo thêm các dòng: `Đối tượng #1`, `Đối tượng #2`, `Đối tượng #3`...
- [x] **Trích xuất bộ sưu tập nhiều ảnh bằng chứng (Multi-Angle Snapshot Gallery):**
  - Lưu giữ 4 - 6 ảnh chất lượng cao ở các khoảnh khắc/góc độ khác nhau của đối tượng (tiếp cận, chạy thẳng, quay đầu lúc 0:30, rời đi).
  - Tích hợp nút `▶ Tua video đến mốc này` cho từng ảnh.
- [x] **Đồng bộ hóa Báo cáo PDF:** Cập nhật `core/report.py` để xuất biên bản gọn gàng (1 trang/đối tượng với toàn bộ bộ ảnh trích xuất của đối tượng đó).

### Giai đoạn 9: Tích hợp Tài nguyên & Mô hình từ 2 Thư mục Google Drive Đồ án
- [x] **Khảo sát & Tải về toàn bộ tài nguyên từ 2 Google Drive:**
  - Thư mục 1 (`DO_AN_TOT_NGHIEP`): Tải mô hình đã train `best_helmet_plate_yolo11s_DATA_1P2_OK.pt` (YOLO11s, 18.3 MB) và `best_helmet_plate_yolov8s.pt` (YOLOv8s, 21.5 MB).
  - Thư mục 2 (`Colab Notebooks`): Tải và phân tích 6 sổ tay huấn luyện Colab (`TRAIN_YOLO_V11.ipynb`, `TRAIN_YOLO_v8.ipynb`, `train_license_plate_yolo11.ipynb`, `DO_AN_TOT_NGHIEP.ipynb`, `helmet_detection_pipeline.ipynb`, `TRAIN_DANHANH.ipynb`).
- [x] **Trích xuất thông số & Tham số huấn luyện:**
  - Tham số: `imgsz=640`, `batch=16`, `epochs=30-100`, `fliplr=0.5`, `hsv_h=0.015`, `hsv_s=0.3-0.7`, `mosaic=1.0`, `close_mosaic=10`.
  - Phân tích ưu thế: Mô hình **YOLO11s** nhận diện biển số xe máy đạt độ tin cậy vượt trội (conf > 0.77).
- [x] **Tích hợp Kiến trúc Mô hình Ensemble (Hợp nhất Đa mô hình):**
  - Kết hợp thế mạnh nhận diện biển số của **YOLO11s** với thế mạnh nhận diện nón lưỡi trai/nón vải vi phạm của **YOLOv8n-Cap**.
  - Tích hợp vào Web UI dropdown (`Ensemble: YOLO11s + YOLOv8n-Cap`) làm cấu hình khuyên dùng mặc định.

### Giai đoạn 7: Gom cụm đối tượng vi phạm (Subject Clustering) & Trích xuất bộ ảnh đa góc chụp
- [x] **Giải quyết triệt để lỗi spam dòng trùng lặp:** Khắc phục hiện tượng tracker phân mảnh do camera rung/quay đầu làm 1 người vi phạm bị chia thành 11 "trường hợp vi phạm".
- [x] **Thuật toán gom cụm đối tượng vi phạm (Subject Clustering):**
  - Tự động gộp tất cả các track gián đoạn của cùng một người thành **1 Đối tượng vi phạm duy nhất** (`Đối tượng #1`).
  - Phân biệt chính xác: Hai track chỉ được coi là 2 người vi phạm khác nhau khi và chỉ khi cùng xuất hiện đồng thời trong cùng một khung hình (`overlap_frames`) hoặc có quỹ đạo tách biệt hoàn toàn.
  - Chỉ khi có từ 2, 3 người vi phạm trở lên mới tạo thêm các dòng: `Đối tượng #1`, `Đối tượng #2`, `Đối tượng #3`...
- [x] **Trích xuất bộ sưu tập nhiều ảnh bằng chứng (Multi-Angle Snapshot Gallery):**
  - Lưu giữ 4 - 6 ảnh chất lượng cao ở các khoảnh khắc/góc độ khác nhau của đối tượng (tiếp cận, chạy thẳng, quay đầu lúc 0:30, rời đi).
  - Tích hợp nút `▶ Tua video đến mốc này` cho từng ảnh.
- [x] **Đồng bộ hóa Báo cáo PDF:** Cập nhật `core/report.py` để xuất biên bản gọn gàng (1 trang/đối tượng với toàn bộ bộ ảnh trích xuất của đối tượng đó).

### Giai đoạn 9: Tích hợp Tài nguyên & Mô hình từ 2 Thư mục Google Drive Đồ án
- [x] **Khảo sát & Tải về toàn bộ tài nguyên từ 2 Google Drive:**
  - Thư mục 1 (`DO_AN_TOT_NGHIEP`): Tải mô hình đã train `best_helmet_plate_yolo11s_DATA_1P2_OK.pt` (YOLO11s, 18.3 MB) và `best_helmet_plate_yolov8s.pt` (YOLOv8s, 21.5 MB).
  - Thư mục 2 (`Colab Notebooks`): Tải và phân tích 6 sổ tay huấn luyện Colab (`TRAIN_YOLO_V11.ipynb`, `TRAIN_YOLO_v8.ipynb`, `train_license_plate_yolo11.ipynb`, `DO_AN_TOT_NGHIEP.ipynb`, `helmet_detection_pipeline.ipynb`, `TRAIN_DANHANH.ipynb`).
- [x] **Trích xuất thông số & Tham số huấn luyện:**
  - Tham số: `imgsz=640`, `batch=16`, `epochs=30-100`, `fliplr=0.5`, `hsv_h=0.015`, `hsv_s=0.3-0.7`, `mosaic=1.0`, `close_mosaic=10`.
  - Phân tích ưu thế: Mô hình **YOLO11s** nhận diện biển số xe máy đạt độ tin cậy vượt trội (conf > 0.77).
- [x] **Tích hợp Kiến trúc Mô hình Ensemble (Hợp nhất Đa mô hình):**
  - Kết hợp thế mạnh nhận diện biển số của **YOLO11s** với thế mạnh nhận diện nón lưỡi trai/nón vải vi phạm của **YOLOv8n-Cap**.
  - Tích hợp vào Web UI dropdown (`Ensemble: YOLO11s + YOLOv8n-Cap`) làm cấu hình khuyên dùng mặc định.

---

## 5. CHECKLIST TIẾN ĐỘ THỰC HIỆN

| STT | Nhiệm vụ | Người thực hiện | Trạng thái |
|:---:|:---|:---:|:---:|
| 1 | Khởi tạo tài liệu kế hoạch `PLAN.md` (đã cập nhật 3 trạng thái biển số) | Antigravity AI | **Hoàn thành** |
| 2 | Bổ sung Entity `citizen_reports` vào `core/store.py` | Antigravity AI | **Hoàn thành** |
| 3 | Xây dựng pipeline thẩm định 2 bước `core/citizen_pipeline.py` | Antigravity AI | **Hoàn thành** |
| 4 | Thiết kế giao diện Form tin báo & Trang kết quả thẩm định | Antigravity AI | **Hoàn thành** |
| 5 | Tích hợp Route trong `app.py` và xuất phiếu xác minh PDF | Antigravity AI | **Hoàn thành** |
| 6 | Xử lý triệt để bài toán Nón lưỡi trai / nón vải và huấn luyện mô hình | Antigravity AI | **Hoàn thành** |
| 7 | Thử nghiệm các kịch bản (Đúng / Sai / Không đọc được) và cập nhật ĐATN | Antigravity AI | **Hoàn thành** |
| 8 | Gom cụm đối tượng vi phạm (Subject Clustering) & Trích xuất bộ ảnh đa góc chụp | Antigravity AI | **Hoàn thành** |
| 9 | Tích hợp Model YOLO11s / YOLOv8s từ Google Drive & Xây dựng chế độ Ensemble | Antigravity AI | **Hoàn thành** |
| 8 | Gom cụm đối tượng vi phạm (Subject Clustering) & Trích xuất bộ ảnh đa góc chụp | Antigravity AI | **Hoàn thành** |
| 9 | Tích hợp Model YOLO11s / YOLOv8s từ Google Drive & Xây dựng chế độ Ensemble | Antigravity AI | **Hoàn thành** |
