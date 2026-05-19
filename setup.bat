@echo off
echo ============================================================
echo  MediScan AI - Medical Image Diagnosis System
echo  Setup Script (per Deployment Document)
echo ============================================================
echo.

REM Check Python
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python not found. Please install Python 3.8+ from https://python.org
    pause
    exit /b 1
)
echo [OK] Python found.

REM Install dependencies
echo.
echo [1/3] Installing Python dependencies...
pip install tensorflow flask flask-cors pillow numpy opencv-python matplotlib scikit-learn werkzeug --quiet

if %errorlevel% neq 0 (
    echo [WARN] Some packages may have failed. Trying with --user flag...
    pip install tensorflow flask flask-cors pillow numpy opencv-python matplotlib scikit-learn werkzeug --user --quiet
)
echo [OK] Dependencies installed.

REM Create required directories
echo.
echo [2/3] Creating project directories...
if not exist "saved_model" mkdir saved_model
if not exist "results" mkdir results
if not exist "data\train\Normal" mkdir data\train\Normal
if not exist "data\train\Pneumonia" mkdir data\train\Pneumonia
if not exist "data\train\Tumor" mkdir data\train\Tumor
if not exist "data\val\Normal" mkdir data\val\Normal
if not exist "data\val\Pneumonia" mkdir data\val\Pneumonia
if not exist "data\val\Tumor" mkdir data\val\Tumor
echo [OK] Directories created.

echo.
echo [3/3] Setup complete!
echo.
echo ============================================================
echo  NEXT STEPS:
echo.
echo  Option A - Train model (uses synthetic data if no dataset):
echo    python model\train_model.py
echo.
echo  Option B - Start server WITHOUT training (Demo mode):
echo    python backend\app.py
echo.
echo  Then open: http://localhost:5000
echo.
echo  To use a real dataset, place images in:
echo    data\train\Normal\      (normal X-ray images)
echo    data\train\Pneumonia\   (pneumonia X-ray images)
echo    data\train\Tumor\       (tumor images)
echo    data\val\...            (validation images, same structure)
echo ============================================================
echo.
pause
