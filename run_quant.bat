@echo off
cd /d "%~dp0"
start /min cmd /c "python -m streamlit run quant_app.py --server.port 8502 --server.headless true"
timeout /t 4 /nobreak >nul
start "" http://localhost:8502
