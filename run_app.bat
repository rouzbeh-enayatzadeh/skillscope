@echo off
REM Skillscope: start the app ALWAYS with the project Python (.venv), which has catboost, streamlit...
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo No .venv folder found in %cd%. Tell Claude what "dir" shows.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -c "import catboost" 2>nul || (
  echo catboost is missing in .venv - installing it once...
  ".venv\Scripts\python.exe" -m pip install catboost
)
".venv\Scripts\python.exe" -m streamlit run app\app.py
pause
