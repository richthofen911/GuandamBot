@echo off
powershell.exe -NoProfile -STA -File "%~dp0BotControl.ps1"
if errorlevel 1 pause
