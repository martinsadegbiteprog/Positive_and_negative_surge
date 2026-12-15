#!/bin/sh
# Builds a single-file executable for the computer you run this on (macOS or Linux).
python3 -m pip install --upgrade pip
python3 -m pip install numpy scipy pandas matplotlib pyinstaller
python3 -m PyInstaller --onefile --name positive_negative_surge_model positive_negative_surge_model.py
echo "Done. The program is dist/positive_negative_surge_model"
