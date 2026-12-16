@echo off
REM Skillscope: collect new postings, let the job agent pick the best ones for your CV and email you.
REM Double-click it, or schedule it in Windows Task Scheduler (Action: start this file).
cd /d "%~dp0"
".venv\Scripts\python.exe" scripts\daily_agent.py --download
