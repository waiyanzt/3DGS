"""Time the HIP rasterizer's forward and backward passes on synthetic scenes.

    python rasterizer_hip/tests/bench_rasterizer.py                  # default sizes
    python rasterizer_hip/tests/bench_rasterizer.py --P 1000000 --W 1920 --H 1080

Gaussians are placed randomly in front of the camera, with sizes similar to a
mid-training 3DGS scene. Numbers are a rough guide only: real scenes have very
different overlap (tiles per Gaussian), which dominates the cost.
"""

import argparse
import math
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from gs_rasterizer import GaussianRasterizationSettings, GaussianRasterizer  # noqa: E402
from test_rasterizer import make_camera  # noqa: E402


def make_scene(P, sh_degree, device="cuda"):
    g = torch.Generator(device=device).manual_seed(0)
    r = lambda *s: torch.rand(*s, generator=g, device=device)
    means = torch.stack([(r(P) - 0.5) * 8.0, (r(P) - 0.5) * 5.0, 2.0 + 10.0 * r(P)], 1)
    shs = (r(P, (sh_degree + 1) ** 2, 3) - 0.5) * 0.5
    opac = 0.05 + 0.9 * r(P, 1)
    scales = torch.exp(-5.0 + 2.5 * r(P, 3))     # ~0.007 .. 0.08 world units
    rots = torch.nn.functional.normalize(r(P, 4) - 0.5, dim=1)
    return [t.requires_grad_(True) for t in (means, shs, opac, scales, rots)]


def timed(fn, iters):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--P", type=int, nargs="+", default=[100_000, 500_000, 1_000_000])
    ap.add_argument("--W", type=int, default=1600)
    ap.add_argument("--H", type=int, default=1040)
    ap.add_argument("--sh", type=int, default=3)
    ap.add_argument("--iters", type=int, default=20)
    args = ap.parse_args()

    print(f"{torch.cuda.get_device_name(0)} | {args.W}x{args.H} | SH degree {args.sh}")
    print(f"{'P':>10} {'visible':>12} {'fwd ms':>8} {'fwd FPS':>8} {'fwd+bwd ms':>11}")
    cam = make_camera(args.H, args.W, fovx=1.2, yaw=0.0)
    bg = torch.zeros(3, device="cuda")
    rs = GaussianRasterizationSettings(
        image_height=args.H, image_width=args.W, tanfovx=cam["tanfovx"], tanfovy=cam["tanfovy"], bg=bg,
        scale_modifier=1.0, viewmatrix=cam["viewmatrix"], projmatrix=cam["projmatrix"], sh_degree=args.sh,
        campos=cam["campos"], prefiltered=False, debug=False, antialiasing=False)
    raster = GaussianRasterizer(rs)

    for P in args.P:
        means, shs, opac, scales, rots = make_scene(P, args.sh)
        means2D = torch.zeros_like(means, requires_grad=True)

        def fwd():
            with torch.no_grad():
                return raster(means3D=means, means2D=means2D, opacities=opac, shs=shs, scales=scales, rotations=rots)

        def fwd_bwd():
            img, _, _ = raster(means3D=means, means2D=means2D, opacities=opac, shs=shs, scales=scales,
                               rotations=rots)
            img.sum().backward()

        img, radii, _ = fwd()
        visible = int((radii > 0).sum())
        t_f = timed(fwd, args.iters)
        t_fb = timed(fwd_bwd, args.iters)
        print(f"{P:>10,} {visible:>12,} {t_f:>8.2f} {1000 / t_f:>8.1f} {t_fb:>11.2f}")
        del means, shs, opac, scales, rots, means2D
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
