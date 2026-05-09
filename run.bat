@echo off
cd /d "%~dp0"
start /min python -m streamlit run app.py --server.port 8501
timeout /t 3 /nobreak >nul
start http://localhost:8501
