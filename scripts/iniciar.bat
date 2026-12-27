@echo off
rem ============================================================
rem  LUSITANA - iniciar chat no Windows (duplo clique)
rem ============================================================
cd /d "%~dp0\.."
where python >nul 2>nul || (echo Python nao encontrado. Instale python.org & pause & exit /b 1)
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
python app\interface.py
pause
