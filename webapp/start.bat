@echo off
title He Thong Phan Loai Email Rac - ID3
echo ============================================================
echo   HE THONG PHAN LOAI EMAIL RAC - CAY QUYET DINH ID3
echo ============================================================
echo.
echo Dang dong tien trinh cu (neu co) tren cong 5000...
powershell -NoProfile -Command "Get-NetTCPConnection -LocalPort 5000 -State Listen -ErrorAction SilentlyContinue | Select-Object -ExpandProperty OwningProcess -Unique | ForEach-Object { Stop-Process -Id $_ -Force -ErrorAction SilentlyContinue }"
echo Dang khoi dong phien ban moi nhat...
echo Mo trinh duyet tai: http://127.0.0.1:5000
echo.
cd /d "%~dp0"
start "" http://127.0.0.1:5000
python app.py
pause
