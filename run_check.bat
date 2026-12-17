@echo off
rem Proverka proekta na komp'yutere v auditorii (Windows). Dvoinoi klik ili zapusk iz cmd.
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
where py >nul 2>nul && (py -3 classroom_check.py %* & goto :end)
where python >nul 2>nul && (python classroom_check.py %* & goto :end)
echo Python not found. Install Python 3.8+ from python.org ("Install for me only", no admin rights needed).
:end
echo.
pause
