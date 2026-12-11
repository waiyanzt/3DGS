# Short training run: 7,000 iterations instead of 30,000 (the paper's "7K" setting).
#   pwsh -ExecutionPolicy Bypass -File scripts\train_quick.ps1 -Scene data\tandt\train
# Add -Iterations 3000 -Resolution 2 for an even faster test.
param(
    [string]$Scene = "data\tandt\train",
    [int]$Iterations = 7000,
    [int]$Resolution = -1,      # -1: original rule (downscale to <=1.6K width); 2/4/8: fixed downscale
    [string]$Gpu = "1"          # HIP_VISIBLE_DEVICES; "1" skips the Ryzen iGPU on this machine
)
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $repo
$env:HIP_VISIBLE_DEVICES = $Gpu
$name = (Split-Path -Leaf $Scene) + "_" + $Iterations
$out = "output\$name"
$densifyUntil = [Math]::Min(15000, [int]($Iterations / 2))
& .venv\Scripts\python.exe train.py -s $Scene -m $out --eval -r $Resolution `
    --iterations $Iterations --densify_until_iter $densifyUntil `
    --test_iterations $Iterations --save_iterations $Iterations --disable_viewer
if ($LASTEXITCODE -ne 0) { throw "training failed" }
& .venv\Scripts\python.exe render.py -m $out --skip_train
& .venv\Scripts\python.exe metrics.py -m $out
