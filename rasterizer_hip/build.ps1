# Build the HIP Gaussian rasterizer into gs_rasterizer\gs_rasterizer.dll.
#
# Usage (from the repo root, venv with the ROCm pip packages installed):
#   .\rasterizer_hip\build.ps1                 # default: gfx1201 (RX 9070 / 9070 XT)
#   .\rasterizer_hip\build.ps1 -Arch gfx1100   # e.g. RX 7900 XTX
#   .\rasterizer_hip\build.ps1 -Debug          # -O0 -g
param(
    [string]$Arch = "gfx1201",
    [switch]$Debug
)
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$repo = Split-Path -Parent $here

# Find hipcc: $env:HIP_PATH, else the ROCm SDK installed by pip in .venv.
$hipcc = $null
if ($env:HIP_PATH -and (Test-Path "$env:HIP_PATH\bin\hipcc.exe")) {
    $hipcc = "$env:HIP_PATH\bin\hipcc.exe"
} else {
    $rocmSdk = Join-Path $repo ".venv\Scripts\rocm-sdk.exe"
    if (-not (Test-Path $rocmSdk)) { $rocmSdk = "rocm-sdk" }
    $bin = (& $rocmSdk path --bin).Trim()
    $hipcc = Join-Path $bin "hipcc.exe"
}
if (-not (Test-Path $hipcc)) { throw "hipcc not found. Install the ROCm SDK (see README) or set HIP_PATH." }

[string[]]$opt = if ($Debug) { @("-O0", "-g") } else { @("-O3") }
$src = @("rasterizer_impl.hip", "forward.hip", "backward.hip", "capi.hip") | ForEach-Object { Join-Path $here "src\$_" }
$out = Join-Path $here "gs_rasterizer\gs_rasterizer.dll"

Write-Host "hipcc: $hipcc"
Write-Host "arch:  $Arch"
& $hipcc @opt -std=c++17 "--offload-arch=$Arch" -shared `
    "-I$here\src" "-I$here\third_party\glm" `
    @src -o $out
if ($LASTEXITCODE -ne 0) { throw "hipcc failed with exit code $LASTEXITCODE" }
Write-Host "Built $out"
