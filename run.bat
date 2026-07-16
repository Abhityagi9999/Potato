@echo off
echo ===================================================
echo Starting Potato Disease AI Web Server
echo ===================================================

echo [1/3] Checking Virtual Environment...
if not exist venv (
    python -m venv venv
)

echo [2/3] Activating Environment and Installing Dependencies...
call venv\Scripts\activate.bat
pip install --upgrade pip
pip install -r requirements.txt --upgrade

echo [3/3] Starting Web Server...
python app.py
