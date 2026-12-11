"""Render still frames of trained models through the viewer's camera code.

    python scripts/snapshots.py output/benchmarks/truck_7k output/benchmarks/playroom_7k --out report/figures

For each model, renders one image from a training camera (the middle one by
default) at --width pixels and saves <scene>_view.jpg in --out.
"""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import viewer  # noqa: E402
from gaussian_renderer import render  # noqa: E402
from scene import GaussianModel  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--out", default="report/figures")
    ap.add_argument("--width", type=int, default=900)
    ap.add_argument("--cam", type=float, default=0.5, help="which training camera, as a fraction of the list")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pipe = SimpleNamespace(debug=False, antialiasing=False, compute_cov3D_python=False, convert_SHs_python=False)
    for m in args.models:
        m = Path(m)
        ply, it = viewer.find_ply(m, None)
        cams = json.load(open(m / "cameras.json"))
        g = GaussianModel(3)
        g.load_ply(str(ply))
        cam = viewer.FlyCamera(cams[int(args.cam * (len(cams) - 1))], args.width)
        with torch.no_grad():
            img = viewer.to_bgr(render(cam.minicam(), g, pipe, torch.zeros(3, device="cuda"))["render"])
        name = m.name.split("_")[0]
        path = out / f"{name}_view.jpg"
        cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(f"{path}  ({g.get_xyz.shape[0]:,} Gaussians, iteration {it})")
        del g
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
