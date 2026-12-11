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
| `viewer.py` | Interactive viewer for trained scenes (renders through the same rasterizer) |
| `scripts/` | Windows setup, quick training, multi-scene benchmark, snapshot rendering |
| `original_cuda_rasterizer/` | The authors' original CUDA rasterizer (`diff-gaussian-rasterization`, commit `9c5c202`), unmodified, for NVIDIA GPUs and for comparison |
| `finalproj-report.pdf` | The project report (ACM TOG format); LaTeX source is in the GitHub repo under `report/` |

Code: <https://github.com/waiyanzt/3DGS>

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

## Running on an NVIDIA GPU (original CUDA rasterizer)

The training code can also use the authors' original CUDA rasterizer, included
unmodified in `original_cuda_rasterizer/`. With a CUDA build of PyTorch and the
CUDA toolkit installed:

```bash
pip install -r requirements.txt
pip install ./original_cuda_rasterizer
export GS_RASTERIZER=cuda          # PowerShell: $env:GS_RASTERIZER = "cuda"
python train.py -s data/tandt/train -m output/train_cuda --eval --iterations 7000
```

`GS_RASTERIZER=cuda` makes `gaussian_renderer` import `diff_gaussian_rasterization`
instead of our `gs_rasterizer`; everything else is identical. (We developed on AMD
only, so this path is untested by us; it is the authors' standard setup.)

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

Benchmark the four sample scenes (train, truck, playroom, drjohnson). Each scene is
trained, rendered, scored (PSNR/SSIM/LPIPS on the held-out views) and timed; results go
to `output\benchmarks\results.md`. 7K iterations take about 30-40 minutes for all four;
the paper's full 30K schedule (scored at 7K and 30K) takes a few hours:

```powershell
python scripts\benchmark_scenes.py --iterations 7000
python scripts\benchmark_scenes.py                    # 30K
```

## Look at the included trained scenes (no training needed)

`finalproj-scenes.zip` contains our trained models (7K iterations) of the train and truck
(Tanks&Temples) and playroom (Deep Blending) scenes. Unzip it **inside this folder**, so you
get `output\benchmarks\train_7k\`, `output\benchmarks\truck_7k\` and so on, then:

```powershell
$env:HIP_VISIBLE_DEVICES = "1"     # AMD machine with an iGPU (see above)
# $env:GS_RASTERIZER = "cuda"     # NVIDIA machine with the original rasterizer installed
.venv\Scripts\python viewer.py -m output\benchmarks\truck_7k
.venv\Scripts\python viewer.py -m output\benchmarks\playroom_7k
.venv\Scripts\python viewer.py -m output\benchmarks\train_7k
```

Each model folder holds `point_cloud/iteration_7000/point_cloud.ply` (the Gaussians) and
`cameras.json` (the training camera poses the viewer starts from).

**Without a supported GPU setup:** the `.ply` files are standard 3DGS files, so you can drag one
into a browser-based splat viewer such as SuperSplat (<https://superspl.at/editor>). It runs on
any GPU through WebGL. Expect a few hundred MB per scene.

## Look at a scene you trained

```powershell
python viewer.py -m output\train_7k
```

WASD to move, drag to look, N/P to jump between training cameras, 1/2/3 for color/depth/centers,
H for the full key list. The viewer only renders when something changes, so the GPU idles otherwise.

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

**Bug fix in the original binning step.** A Gaussian whose covariance became NaN/Inf
(with a finite position) still reserved sort slots in `preprocessCUDA`, but
`duplicateWithKeys` skipped it because its radius was stored as 0. Those slots
kept stale data, the radix sort treated them as real keys, and
`identifyTileRanges` could write outside the tile table. Non-finite Gaussians
are now dropped before they reserve anything, and `identifyTileRanges`
bounds-checks tile IDs. Regression test: `test_nan_gaussian_reserves_no_tiles`.

**Training code**
- `gaussian_renderer` imports `gs_rasterizer` (or the original `diff_gaussian_rasterization` with `GS_RASTERIZER=cuda`).
- `simple-knn` (CUDA, used once at initialization) is replaced by a SciPy KD-tree (`utils/knn.py`).
- `fused-ssim` (CUDA) is not built; the code's existing PyTorch SSIM fallback is used.
- The `SparseGaussianAdam` optimizer (from the upstream `3dgs_accel` branch) is not ported.

## Known differences / limitations

- With zero Gaussians the output image is all zeros, not the background color (same as the original).
- In the CUDA and HIP backward passes, gradients do not account for the 0.99 alpha clamp. The tests keep opacities below it.
- The SIBR real-time viewer from upstream is not included.

## Troubleshooting

- **Training runs on the wrong GPU / is very slow from the start:** set `HIP_VISIBLE_DEVICES` (see above).
- **Training slows down a lot partway through:** the GPU is probably out of memory. On Windows the
  driver then moves memory to system RAM instead of failing. Close other GPU-heavy programs
  (browsers, Discord, Steam, games). If the Desktop Window Manager (`dwm`) shows several GB in Task
  Manager > Details > "Dedicated GPU memory", a reboot clears it.
- **Occasional `unspecified launch failure` during long runs:** we saw this intermittently on ROCm
  for Windows, in PyTorch kernels as well as ours, most often when GPU memory was nearly full.
  `scripts\benchmark_scenes.py` saves a checkpoint every 2,500 iterations and resumes automatically;
  for manual runs use `--checkpoint_iterations` and `--start_checkpoint`.

## License

Gaussian Splatting code (c) Inria / GRAPHDECO, under its non-commercial research
license (`LICENSE.md`). GLM is MIT-licensed (`rasterizer_hip/third_party/glm`).
