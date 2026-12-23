run_app = """@echo off
chcp 65001 >nul
cd /d "%~dp0"
title HE THONG GIAM SAT MU BAO HIEM VA BIEN SO XE GIAO THONG

echo ================================================================================
echo   HE THONG GIAM SAT MU BAO HIEM VA BIEN SO XE GIAO THONG (AI COMPUTER VISION)
echo ================================================================================
echo.

:: 1. Kiem tra Python
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [LOI] Khong tim thay Python trong he thong!
    echo Vui long cai dat Python va tich chon Add Python to PATH.
    echo.
    pause
    exit /b
)

:: 2. Kich hoat moi truong ao neu co
if exist "venv\\Scripts\\activate.bat" (
    echo [*] Kich hoat moi truong ao: venv
    call "venv\\Scripts\\activate.bat"
) else if exist ".venv\\Scripts\\activate.bat" (
    echo [*] Kich hoat moi truong ao: .venv
    call ".venv\\Scripts\\activate.bat"
)

:: 3. Dat bien moi truong UTF-8
set PYTHONIOENCODING=utf-8

:: 4. Tu dong mo trinh duyet sau 2 giay
start "" cmd /c "timeout /t 2 /nobreak >nul & start http://127.0.0.1:5000"

echo [*] Dang khoi dong may chu Flask tai: http://127.0.0.1:5000
echo [*] Trinh duyet web se tu dong mo trong giay lat...
echo.
echo [LUU Y] De dung he thong, nhan Ctrl + C trong cua so nay.
echo ================================================================================
echo.

:: 5. Chay ung dung web
python app.py

if %errorlevel% neq 0 (
    echo.
    echo [LOI] Ung dung da dung voi ma loi %errorlevel%.
    pause
)
"""

chay_he_thong = """@echo off
cd /d "%~dp0"
call "%~dp0run_app.bat"
"""

start_bat = """@echo off
cd /d "%~dp0"
call "%~dp0run_app.bat"
"""

def write_crlf(filename, content):
    lines = content.strip().splitlines()
    data = "\r\n".join(lines) + "\r\n"
    with open(filename, "wb") as f:
        f.write(data.encode("utf-8"))

write_crlf("run_app.bat", run_app)
write_crlf("chay_he_thong.bat", chay_he_thong)
write_crlf("start.bat", start_bat)
with open(".gitattributes", "wb") as f:
    f.write(b"*.bat text eol=crlf\r\n*.cmd text eol=crlf\r\n")

print("Fixed batch files written successfully with CRLF!")
