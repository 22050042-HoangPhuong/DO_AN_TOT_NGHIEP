# Giám sát xe máy không đội mũ bảo hiểm + nhận diện biển số

Web Flask chạy 2 model YOLO đã huấn luyện (`models/best.pt`, `models/last.pt`; 3 lớp: `helmet`, `no_helmet`, `plate`).

## Cài đặt & chạy

```bash
pip install -r requirements.txt
python app.py            # mở http://localhost:5000
```

- **MongoDB (F07):** mặc định `mongodb://localhost:27017`. Không kết nối được thì tự dùng file `data/db.json` để vẫn demo được (góc trên bên phải hiển thị đang dùng CSDL nào).
- **GPU:** đặt `DEVICE=0` trong `.env`. **ffmpeg** nên được cài sẵn để video đã nhận diện phát được trên trình duyệt.
- **Email (F09):** sao chép `.env.example` thành `.env`, điền `SMTP_*`, `MAIL_TO`. Gmail cần "Mật khẩu ứng dụng".
- Lần đầu chạy OCR, EasyOCR tự tải model (~100 MB), cần Internet.

## Cách dùng 2 model

Ở form tải video và trang camera, chọn:
- `best.pt` hoặc `last.pt`: chạy một model;
- **Cả hai (gộp kết quả):** chạy cả hai rồi gộp bằng NMS (IoU 0.5) theo từng lớp. Chính xác hơn nhưng chậm gần gấp đôi.

## Luồng xử lý

| Mã | Chức năng | File |
|---|---|---|
| F01 | Tải video | `app.py` (`/upload`) |
| F02 | YOLO: xe máy / người không mũ / biển số | `core/detector.py` |
| F03 | OCR biển số (biển 2 dòng, sửa nhầm O/0, I/1…) | `core/ocr.py` |
| F04, F05 | Theo dõi từng người không mũ, ghép với biển số bên dưới, lưu ảnh bằng chứng + thời điểm | `core/pipeline.py` |
| F06 | Xem video đã nhận diện, danh sách, ảnh bằng chứng, bấm thời điểm để tua | `templates/analysis.html` |
| F07 | MongoDB (`videos`, `analyses`, `violations`, `notifications`) | `core/store.py` |
| F08 | Biên bản PDF toàn bộ / từng trường hợp (font tiếng Việt) | `core/report.py` |
| F09 | Thông báo trong app + email PDF (tự động hoặc bấm gửi) | `core/notify.py` |
| F10 | Webcam (`0`) hoặc camera IP (`rtsp://…`) | `core/live.py` |

## Lưu ý

- Kết quả chỉ là trường hợp **nghi ngờ**, cần cán bộ xác minh; có thể sửa biển số tay nếu OCR sai.
- Webcam ở trang "Camera trực tiếp" là webcam của **máy chạy server**.
- "Lấy mẫu 1/N khung": N lớn chạy nhanh hơn nhưng dễ sót xe chạy nhanh. Trên CPU nên dùng N = 2–5.
- Metadata trong `best.pt`/`last.pt` ghi `epochs=1`; nên kiểm tra mAP của model trên tập test trước khi dùng thật.
