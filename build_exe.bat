@echo off
chcp 65001 >nul
cd /d "%~dp0"
python -m pip install -r requirements.txt pyinstaller || goto :err
python make_assets.py
python -m PyInstaller --noconfirm --windowed --name MemeFace --collect-all mediapipe --collect-all imageio_ffmpeg app.py || goto :err
xcopy /E /I /Y memes dist\MemeFace\memes >nul
echo.
echo Готово! Програма: dist\MemeFace\MemeFace.exe
pause
exit /b 0
:err
echo Сталася помилка збірки.
pause
