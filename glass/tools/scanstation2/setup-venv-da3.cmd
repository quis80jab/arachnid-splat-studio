@echo off
rem Isolated Depth Anything 3 runtime for Run on max (Q:\lfs-ref\nn\venv-da3).
rem Same Python 3.12 user install and torch 2.11.0+cu128 / torchvision 0.26.0+cu128 as venv,
rem plus the pinned DA3 depth-only requirements (tools/depth_anything_requirements.txt, torch line
rem replaced by the cu128 build the RTX 2080 driver supports) and the job's recording readers.
rem venv and venv-rfdetr-1.11 are never touched. No system-wide installs. DA3-READY is written last.
set "NN=Q:\lfs-ref\nn"
set "VENV=%NN%\venv-da3"
set "PIP_CACHE_DIR=%NN%\pip-cache"
if not exist "%NN%\tmp" mkdir "%NN%\tmp"
set "TEMP=%NN%\tmp"
set "TMP=%NN%\tmp"
set "PIP_NO_INPUT=1"
if exist "%VENV%\DA3-READY" del /q "%VENV%\DA3-READY"
if not exist "%VENV%\Scripts\python.exe" python -m venv "%VENV%"
if errorlevel 1 goto fail
"%VENV%\Scripts\python.exe" -m pip install --disable-pip-version-check --upgrade pip
"%VENV%\Scripts\python.exe" -m pip install --disable-pip-version-check --extra-index-url https://download.pytorch.org/whl/cu128 "torch==2.11.0+cu128" "torchvision==0.26.0+cu128" "numpy==1.26.4" "pillow==12.3.0" "opencv-python==4.11.0.86" "huggingface-hub==1.30.0" "safetensors==0.8.0" "einops==0.8.2" "omegaconf==2.3.1" "addict==2.4.0" "e3nn==0.6.0" "imageio==2.37.4" rosbags mcap mcap-ros1-support lz4 zstandard
if errorlevel 1 goto fail
"%VENV%\Scripts\python.exe" -c "import torch,numpy,PIL,cv2,imageio,huggingface_hub,safetensors,einops,omegaconf,addict,e3nn;assert torch.cuda.is_available(),'CUDA unavailable';print('DA3 TORCH',torch.__version__,'CUDA',torch.version.cuda,'GPU',torch.cuda.get_device_name(0),'NUMPY',numpy.__version__)" > "%VENV%\DA3-READY.tmp"
if errorlevel 1 goto fail
type "%VENV%\DA3-READY.tmp"
move /y "%VENV%\DA3-READY.tmp" "%VENV%\DA3-READY" >nul
echo SETUP_EXIT 0
exit /b 0
:fail
echo SETUP_EXIT 1
exit /b 1
