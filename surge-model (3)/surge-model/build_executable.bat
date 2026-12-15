@echo off
rem Builds positive_negative_surge_model.exe (Windows). Needs Python 3.10+ from python.org, once.
python -m pip install --upgrade pip
python -m pip install numpy scipy pandas matplotlib pyinstaller
python -m PyInstaller --onefile --name positive_negative_surge_model positive_negative_surge_model.py
echo.
echo Done. The program is dist\positive_negative_surge_model.exe  (double-click it, or copy it to any Windows computer).
pause
