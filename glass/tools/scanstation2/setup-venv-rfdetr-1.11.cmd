@echo off
rem Isolated rfdetr 1.11 line for Run on max (RF-DETR checkpoints whose rfdetr_version is 1.11.x).
rem The original Q:\lfs-ref\nn\venv (rfdetr 1.10.1) is never touched. No system-wide installs.
set "NN=Q:\lfs-ref\nn"
set "VENV=%NN%\venv-rfdetr-1.11"
set "PIP_CACHE_DIR=%NN%\pip-cache"
if not exist "%NN%\tmp" mkdir "%NN%\tmp"
set "TEMP=%NN%\tmp"
set "TMP=%NN%\tmp"
set "PIP_NO_INPUT=1"
if not exist "%VENV%\Scripts\python.exe" python -m venv "%VENV%"
"%VENV%\Scripts\python.exe" -m pip install --disable-pip-version-check --upgrade pip
"%VENV%\Scripts\python.exe" -m pip install --disable-pip-version-check "torch==2.11.0" "torchvision==0.26.0" --index-url https://download.pytorch.org/whl/cu128
"%VENV%\Scripts\python.exe" -m pip install --disable-pip-version-check --extra-index-url https://download.pytorch.org/whl/cu128 "torch==2.11.0+cu128" "torchvision==0.26.0+cu128" "rfdetr==1.11.2" "transformers==5.17.0" "numpy<2.6" pillow rosbags mcap mcap-ros1-support lz4 zstandard
"%VENV%\Scripts\python.exe" -c "import importlib.metadata as m;print('RFDETR',m.version('rfdetr'),'TORCH',m.version('torch'),'TRANSFORMERS',m.version('transformers'))"
echo SETUP_EXIT %ERRORLEVEL%
