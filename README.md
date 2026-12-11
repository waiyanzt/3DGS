# 3DGS on AMD: 3D Gaussian Splatting with a HIP rasterizer

CS 450/550 term project (Nolan Flores, Marcus Tin, Jakob Jensen).

This is the original [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting)
training code (Kerbl et al., SIGGRAPH 2023), with its CUDA rasterizer **ported to
HIP** so it trains and renders on AMD GPUs. It was developed and tested on an
**AMD Radeon RX 9070 XT (RDNA 4, gfx1201) under native Windows 11**, using
AMD's ROCm pip packages; no CUDA or NVIDIA GPU is involved.

Upstream source: `graphdeco-inria/gaussian-splatting` commit `54c035f`,
rasterizer `diff-gaussian-rasterization` commit `9c5c202` (dr_aa branch).

## Layout

| Path | What it is |
|---|---|
| `rasterizer_hip/src/` | The ported rasterizer: `forward.hip`, `backward.hip`, `rasterizer_impl.hip`, plus `capi.hip` (C interface) |
| `rasterizer_hip/gs_rasterizer/` | Python package: loads the compiled library with ctypes, autograd wrapper. Same API as `diff_gaussian_rasterization` |
| `rasterizer_hip/tests/reference_rasterizer.py` | Slow, readable pure-PyTorch version of the rasterizer, used as ground truth |
| `rasterizer_hip/tests/test_rasterizer.py` | Compares HIP images and gradients against the reference |
| `rasterizer_hip/tests/bench_rasterizer.py` | Forward/backward timing |
| `train.py`, `render.py`, `metrics.py`, `scene/`, `utils/`, ... | Upstream training code, lightly patched (see below) |
| `report/` | The ACM TOG-format report (`main.tex`) |
| `scripts/` | Windows setup and quick-training scripts |

## Setup (Windows 11, RX 9000 series)

Prerequisites: [uv](https://docs.astral.sh/uv/), Visual Studio Build Tools (C++),
a current AMD Adrenalin driver.

```powershell
pwsh -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
```

That script:
1. creates `.venv` (Python 3.12),
2. installs the ROCm SDK and ROCm PyTorch from AMD's index
   (`https://stable.repo.amd.com/rocm/whl-next/`, `torch[device-gfx1201]`),
3. installs the other requirements from PyPI,
4. builds the rasterizer (`rasterizer_hip\build.ps1`, about 20 s) and installs it.

Other AMD GPUs: pass `-Arch gfx1100` (RX 7900) etc. Linux/WSL: install ROCm and
ROCm PyTorch, then `./rasterizer_hip/build.sh` and `pip install -e rasterizer_hip`.

### Pick the right GPU

On a machine with a Ryzen iGPU, ROCm lists the **iGPU as device 0** and the
discrete card as device 1. The training code always uses device 0, so hide the
iGPU first:

```powershell
$env:HIP_VISIBLE_DEVICES = "1"
```

The scripts in `scripts\` already do this.

## Test the port

```powershell
$env:HIP_VISIBLE_DEVICES = "1"
.venv\Scripts\python rasterizer_hip\tests\test_rasterizer.py
.venv\Scripts\python rasterizer_hip\tests\bench_rasterizer.py
```

## Train

Sample data (Tanks&Temples + Deep Blending, about 650 MB, already COLMAP-processed):
<https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip>,
unzipped into `data\`.

```powershell
# 7K iterations (about 4x shorter than the paper's 30K), then render and score the test views
pwsh -ExecutionPolicy Bypass -File scripts\train_quick.ps1 -Scene data\tandt\train
# faster still
pwsh -ExecutionPolicy Bypass -File scripts\train_quick.ps1 -Scene data\tandt\train -Iterations 3000 -Resolution 2
```

All the upstream `train.py` options still work; see the upstream README.

## What changed relative to the original

**Rasterizer (CUDA to HIP)**
- `cooperative_groups` was only used for thread indices: replaced by `blockIdx`/`threadIdx`.
- CUB (radix sort, prefix sum) became hipCUB; `cuda*` runtime calls became `hip*`.
- `min`/`max` with mixed signed/unsigned arguments made explicit (`clamp_tile`).
- `ndc2Pix` used double literals; now float.
- HIP and hipCUB return codes are always checked (the original ignored them
  unless debug mode was on).
- The original has no warp-level intrinsics, so RDNA's 32-wide waves needed no changes.

**Binding.** The original is a PyTorch C++ extension. Building those against
ROCm PyTorch on Windows is not documented, so the port compiles to a plain
shared library with a C ABI and Python calls it with `ctypes`, passing
`tensor.data_ptr()`. It needs only the HIP runtime, which it shares with PyTorch.

**Bug fix in the original backward pass.** With `--antialiasing`, the gradient
of the opacity-compensation factor sqrt(det(S) / det(S + 0.3 I)) was evaluated
at the covariance *after* the 0.3 px low-pass had already been added. The
scale/rotation gradients were slightly wrong as a result (0.75% relative error
vs. autograd on the reference; 8e-7 after the fix). See `backward.hip`, `computeCov2DCUDA`.

**Training code**
- `gaussian_renderer` imports `gs_rasterizer` instead of `diff_gaussian_rasterization`.
- `simple-knn` (CUDA, used once at initialization) is replaced by a SciPy KD-tree (`utils/knn.py`).
- `fused-ssim` (CUDA) is not built; the code's existing PyTorch SSIM fallback is used.
- The `SparseGaussianAdam` optimizer (from the upstream `3dgs_accel` branch) is not ported.

## Known differences / limitations

- With zero Gaussians the output image is all zeros, not the background color (same as the original).
- In the CUDA and HIP backward passes, gradients do not account for the 0.99 alpha clamp. The tests keep opacities below it.
- The SIBR real-time viewer from upstream is not included.

## License

Gaussian Splatting code (c) Inria / GRAPHDECO, under its non-commercial research
license (`LICENSE.md`). GLM is MIT-licensed (`rasterizer_hip/third_party/glm`).
