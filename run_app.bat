@echo off
chcp 65001 >nul
title HỆ THỐNG GIÁM SÁT MŨ BẢO HIỂM & BIỂN SỐ XE GIAO THÔNG

echo ================================================================================
echo   HỆ THỐNG GIÁM SÁT MŨ BẢO HIỂM VÀ BIỂN SỐ XE GIAO THÔNG (AI COMPUTER VISION)
echo ================================================================================
echo.

:: 1. Kiểm tra Python
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [LỖI] Không tìm thấy Python trong hệ thống!
    echo Vui lòng cài đặt Python (>= 3.9) và tích chọn "Add Python to PATH".
    echo.
    pause
    exit /b
)

:: 2. Kích hoạt môi trường ảo (nếu có)
if exist "venv\Scripts\activate.bat" (
    echo [*] Kích hoạt môi trường ảo: venv
    call venv\Scripts\activate.bat
) else if exist ".venv\Scripts\activate.bat" (
    echo [*] Kích hoạt môi trường ảo: .venv
    call .venv\Scripts\activate.bat
)

:: 3. Đặt biến môi trường UTF-8
set PYTHONIOENCODING=utf-8

:: 4. Tự động mở trình duyệt sau 2 giây
start "" cmd /c "timeout /t 2 /nobreak >nul && start http://127.0.0.1:5000"

echo [*] Đang khởi động máy chủ Flask tại: http://127.0.0.1:5000
echo [*] Trình duyệt web sẽ tự động mở trong giây lát...
echo.
echo [LƯU Ý] Để dừng hệ thống, nhấn Ctrl + C trong cửa sổ này.
echo ================================================================================
echo.

:: 5. Chạy ứng dụng web
python helmet_app/app.py

if %errorlevel% neq 0 (
    echo.
    echo [LỖI] Ứng dụng đã dừng với mã lỗi %errorlevel%.
    pause
)
