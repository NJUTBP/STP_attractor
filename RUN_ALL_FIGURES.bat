@echo off
setlocal
cd /d "%~dp0"
echo [STP_attractor] Rendering all Main Figures (1-5) and Supplementary Figures (S1-S12)...
python make_figures\render_all_figures.py --output outputs\figures
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Figure rendering failed with exit code %ERRORLEVEL%.
    exit /b %ERRORLEVEL%
)
echo [SUCCESS] All 17 PDF and 17 PNG figures generated in outputs\figures\
endlocal
