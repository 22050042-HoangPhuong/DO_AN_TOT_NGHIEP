FROM python:3.10-slim

# Cài đặt các thư viện hệ thống cần thiết cho OpenCV và xử lý video ffmpeg
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Thiết lập thư mục làm việc
WORKDIR /app

# Biến môi trường
ENV PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=7860

# Cài đặt các thư viện Python
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Sao chép mã nguồn và mô hình
COPY . .

# Tạo các thư mục lưu trữ dữ liệu cần thiết
RUN mkdir -p helmet_app/data/annotated helmet_app/data/videos helmet_app/data/evidence helmet_app/data/reports

# Mở cổng 7860 cho Hugging Face Spaces
EXPOSE 7860

# Khởi chạy ứng dụng
CMD ["python", "helmet_app/app.py"]
