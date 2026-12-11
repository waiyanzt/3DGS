# One-time setup on Windows 11 with an AMD Radeon RX 9000-series GPU (gfx1201).
#   pwsh -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
# Needs: uv (https://docs.astral.sh/uv/), Visual Studio Build Tools (C++ workload),
# a recent AMD Adrenalin driver. For another GPU, change -Arch (e.g. gfx1100 for RX 7900).
param([string]$Arch = "gfx1201")
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $repo

if (-not (Test-Path .venv)) { uv venv --python 3.12 .venv }
$py = ".venv\Scripts\python.exe"
& $py -m ensurepip | Out-Null

# 1. ROCm SDK (runtime + hipcc + hipCUB headers) and ROCm PyTorch, from AMD's stable index.
& $py -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ `
    "rocm[libraries,devel,device-$Arch]" "torch[device-$Arch]" "torchvision[device-$Arch]"
& .venv\Scripts\rocm-sdk.exe init

# 2. Everything else from PyPI.
& $py -m pip install -r requirements.txt

# 3. Build the HIP rasterizer and install its Python package.
& "$repo\rasterizer_hip\build.ps1" -Arch $Arch
& $py -m pip install -e rasterizer_hip

& $py -c "import torch; print('torch', torch.__version__, '| GPUs:', [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])"
Write-Host "If an integrated GPU is listed first, set HIP_VISIBLE_DEVICES to the index of the discrete card (see README)."
