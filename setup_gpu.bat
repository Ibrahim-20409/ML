@echo off
echo ==========================================
echo   Setting up PyTorch with GPU (CUDA)
echo ==========================================

REM Uninstall old CPU-only PyTorch
pip uninstall torch torchvision torchaudio -y

REM Install GPU-enabled PyTorch (CUDA 12.1)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

echo.
echo ==========================================
echo   Testing PyTorch GPU Support
echo ==========================================
python -c "import torch; print('PyTorch version:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No GPU detected')"

pause
