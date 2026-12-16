@echo off
title YOLOv5 Self-Driving Perception - VT Project Launcher
color 0B

:MENU
cls
echo ============================================================
echo   YOLOv5-Powered Self-Driving Cars: Perception System
echo   Vocational Training (AI & ML) - Quick Launcher
echo ============================================================
echo.
echo   [1] Install Python Dependencies (requirements.txt)
echo   [2] Run Live Webcam Self-Driving Perception (YOLOv5s)
echo   [3] Run Detection on a Static Image
echo   [4] Run Detection on a Driving Video (.mp4)
echo   [5] Validate Custom Dataset (config/custom.yaml)
echo   [6] Benchmark YOLOv5s vs YOLOv5m Speed on this PC
echo   [7] Exit
echo.
set /p choice=Select an option [1-7]: 

if "%choice%"=="1" goto INSTALL
if "%choice%"=="2" goto WEBCAM
if "%choice%"=="3" goto IMAGE
if "%choice%"=="4" goto VIDEO
if "%choice%"=="5" goto VALIDATE
if "%choice%"=="6" goto BENCHMARK
if "%choice%"=="7" exit /b
goto MENU

:INSTALL
pip install -r requirements.txt
pause
goto MENU

:WEBCAM
python src/realtime_perception.py --source 0 --weights yolov5s.pt --conf 0.25
pause
goto MENU

:IMAGE
set /p imgpath=Enter image path (e.g., bus.jpg): 
python src/realtime_perception.py --source "%imgpath%" --weights yolov5s.pt --conf 0.25
pause
goto MENU

:VIDEO
set /p vidpath=Enter video path (e.g., traffic.mp4): 
python src/realtime_perception.py --source "%vidpath%" --weights yolov5s.pt --conf 0.25
pause
goto MENU

:VALIDATE
python src/dataset_validator.py --data config/custom.yaml
pause
goto MENU

:BENCHMARK
python src/benchmark_models.py
pause
goto MENU
