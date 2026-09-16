@echo off
REM Double-click this file to start the app.
REM All the real work is in scripts\run_me.ps1; this wrapper exists so the
REM script can be launched by double-click, and so the window stays open long
REM enough to read an error message instead of vanishing.
title Multi-Stage Image Retrieval
powershell -ExecutionPolicy Bypass -NoProfile -File "%~dp0scripts\run_me.ps1" %*
echo.
echo The server has stopped. Press any key to close this window.
pause >nul
