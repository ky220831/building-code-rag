@echo off
chcp 65001 >nul
powershell -ExecutionPolicy Bypass -File "%~dp0start_cloud_dify_demo.ps1"
pause
