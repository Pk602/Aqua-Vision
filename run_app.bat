@echo off
echo Starting AquaVision Application...
cd /d "%~dp0"
call .venv\Scripts\activate.bat
streamlit run app\streamlit_app.py
pause
