@echo off
setlocal
set "SCRIPT_DIR=%~dp0"
if not defined OLLAMA_MODELS if exist "D:\OllamaModels" set "OLLAMA_MODELS=D:\OllamaModels"
set "PYTHONPATH=%SCRIPT_DIR%src"
cd /d "%SCRIPT_DIR%"
python "%SCRIPT_DIR%launch_vifinsql.py" %*
if errorlevel 1 pause
