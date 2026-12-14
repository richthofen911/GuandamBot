@echo off
setlocal
if not defined GUANDAM_BIND_HOST set GUANDAM_BIND_HOST=0.0.0.0
if not defined PORT set PORT=8788
"%~dp0guandan-server.exe" --weights-dir "%~dp0weights"
