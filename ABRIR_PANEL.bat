@echo off
rem Doble clic para abrir el panel. Requiere Python 3.13 instalado.
cd /d "%~dp0"
python --version >nul 2>&1 || (echo No se encuentra Python. Instalalo desde python.org marcando "Add to PATH". & pause & exit /b 1)
python -c "import streamlit, plotly, lightgbm, matplotlib, joblib, pandas" >nul 2>&1
if errorlevel 1 (
  echo Instalando las librerias del panel, solo la primera vez...
  python -m pip install -r requirements_panel.txt || (echo Fallo la instalacion. & pause & exit /b 1)
)
echo Abriendo el panel. Deja esta ventana abierta; para cerrarlo pulsa Ctrl+C.
python -m streamlit run panel.py --server.address localhost --server.showEmailPrompt false --browser.gatherUsageStats false
pause
