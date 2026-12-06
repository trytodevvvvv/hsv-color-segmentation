@echo off
chcp 65001 >nul
cd /d "%~dp0"

where python >nul 2>&1
if %errorlevel%==0 (
    set "PY_CMD=python"
) else (
    where py >nul 2>&1
    if %errorlevel%==0 (
        set "PY_CMD=py -3"
    ) else (
        echo [LOI] Khong tim thay Python tren may. Vui long cai dat Python 3 truoc khi chay.
        pause
        exit /b 1
    )
)

echo Dang khoi dong ung dung HSV Color Segmentation...
%PY_CMD% main.py
if %errorlevel% neq 0 (
    echo.
    echo [LOI] Ung dung gap su co khi khoi dong. Thu cai dat thu vien bang lenh:
    echo     %PY_CMD% -m pip install -r requirements.txt
    pause
)
