@echo off
REM Abre o site do projeto localmente, sem depender da internet.
cd /d "%~dp0site"
start "" "http://localhost:8000/viewer/"
if exist "..\.venv\Scripts\python.exe" (
  "..\.venv\Scripts\python.exe" -m http.server 8000
) else (
  py -m http.server 8000
)
