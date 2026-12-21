@echo off
title Generate Clean Shareable Public Link
echo ================================================================
echo    LOAN ELIGIBILITY PREDICTION - PUBLIC LINK GENERATOR
echo ================================================================
echo.
echo [!] Make sure "python app.py" is running in your other window!
echo.
echo Creating clean, direct public link (No passwords, No warnings)...
echo Please wait 5 seconds...
echo.
echo Look for the link ending in .trycloudflare.com below:
echo ================================================================
echo.
cloudflared.exe tunnel --url http://127.0.0.1:5000
pause
