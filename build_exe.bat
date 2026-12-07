@echo off
rem HandFX.exe derler (PyInstaller). Cikti: dist\HandFX\HandFX.exe
rem Python kurulu olmayan bilgisayarlarda calismasi icin dist\HandFX klasorunun tamamini kopyalayin.
setlocal
cd /d "%~dp0"
set "PY=py"
where py >nul 2>nul || set "PY=python"

echo [1/3] Paketler kuruluyor...
%PY% -m pip install -r requirements.txt -r requirements-dev.txt || goto :error

echo [2/3] Model hazirlaniyor...
%PY% -c "import hand_common; hand_common.ensure_model()" || goto :error

echo [3/3] Derleniyor...
%PY% -m PyInstaller --noconfirm --clean --onedir --name HandFX ^
    --collect-all mediapipe --collect-all sounddevice ^
    --hidden-import pyautogui ^
    --add-data "hand_landmarker.task;." ^
    main.py || goto :error

echo.
echo Hazir: dist\HandFX\HandFX.exe
exit /b 0

:error
echo [HATA] Derleme basarisiz.
pause
exit /b 1
