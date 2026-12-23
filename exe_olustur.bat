@echo off
cd /d "%~dp0"
echo PyInstaller kuruluyor / kontrol ediliyor...
python -m pip install -q pyinstaller
echo.
echo Masaustu uygulamasi tek dosya (.exe) olarak derleniyor...
python -m PyInstaller --noconfirm --onefile --windowed --name "TurkceDersNotuAsistani" --add-data "ornek_ders_notu.pdf;." desktop_app.py
echo.
echo Bitti! EXE dosyasi: dist\TurkceDersNotuAsistani.exe
pause
