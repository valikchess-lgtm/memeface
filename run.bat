@echo off
chcp 65001 >nul
cd /d "%~dp0"
where python >nul 2>nul || (echo Python не знайдено. Встановіть Python 3.11 або 3.12 з python.org і поставте галочку "Add Python to PATH". & pause & exit /b 1)
if not exist ".deps_ok" (
    echo Перший запуск: встановлюю бібліотеки, це кілька хвилин...
    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt || (echo Не вдалося встановити бібліотеки. Перевірте інтернет. & pause & exit /b 1)
    echo ok> .deps_ok
)
python app.py
if errorlevel 1 pause
