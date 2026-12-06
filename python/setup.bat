@echo off
REM One-time setup for sbs3d. Needs Python 3.10-3.12 on PATH.
cd /d "%~dp0"
python -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
REM CUDA 12.8 build of PyTorch - required for RTX 50-series (Blackwell) GPUs
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
echo.
echo Setup done. First run downloads the depth model (~100 MB).
pause
