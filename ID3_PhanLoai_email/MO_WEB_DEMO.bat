@echo off
chcp 65001 >nul
title DEMO WEB - ID3 PHAN LOAI EMAIL RAC
cd /d "%~dp0"

echo ========================================================
echo   DANG KHOI DONG WEB DEMO ID3 (NHOM 07 - HaUI)
echo   Khong dong cua so nay trong khi dang su dung Web!
echo ========================================================
echo.

where python >nul 2>nul
if %errorlevel%==0 (
    set PYCMD=python
) else (
    where py >nul 2>nul
    if %errorlevel%==0 (
        set PYCMD=py
    ) else (
        echo [LOI] May chua cai Python! Vui long cai Python truoc.
        pause
        exit /b 1
    )
)

start "" cmd /c "timeout /t 2 /nobreak >nul && start http://127.0.0.1:5000"
%PYCMD% webapp\app.py
pause
