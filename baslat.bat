@echo off
rem Hand FX baslatici: dogru klasorde, paketleri kurulu bir Python ile calistirir.
rem Ek argumanlar main.py dosyasina aktarilir, ornek: baslat.bat --mode 6
setlocal
cd /d "%~dp0"

set "PY="
where py >nul 2>nul && set "PY=py"
if not defined PY (
    where python >nul 2>nul && set "PY=python"
)
if not defined PY (
    echo [HATA] Python bulunamadi. https://www.python.org adresinden kurun.
    pause
    exit /b 1
)

%PY% -c "import cv2, mediapipe, numpy, sounddevice, pyautogui" >nul 2>nul
if errorlevel 1 (
    echo Gerekli paketler kuruluyor...
    %PY% -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [HATA] Paketler kurulamadi.
        pause
        exit /b 1
    )
)

%PY% main.py %*
if errorlevel 1 pause
